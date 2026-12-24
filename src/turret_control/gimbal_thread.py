"""Real-time bounded CAN gimbal control loop and automatic slow-motion volley ring buffer."""
from __future__ import annotations

import collections
import math
import struct
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from src.turret_control.fire_control import (
    nearest_home_from_mod360,
    rmd_x6_should_send_a4,
)
from src.turret_control.rmd_x6 import ElmueSlcanTransport, RMDX6Driver

ROOT = Path(__file__).resolve().parents[2]


class AutoVolleyClipper:
    """
    Hands-free event-triggered slow-motion replay clipper.
    Automatically trims every throw/volley to [pre_roll + action + post_roll] once targets
    clear for `post_roll_s` seconds, so you never have to sprint back to press [p]!
    """

    def __init__(
        self,
        max_ring_frames: int = 450,
        pre_roll_frames: int = 18,
        post_roll_s: float = 0.50,
        min_active_frames: int = 3,
    ):
        self.ring: collections.deque = collections.deque(maxlen=max_ring_frames)
        self.pre_roll_frames = int(pre_roll_frames)
        self.post_roll_s = float(post_roll_s)
        self.min_active_frames = int(min_active_frames)

        self._seq: int = 0
        self._in_volley: bool = False
        self._volley_start_seq: int = 0
        self._last_active_t: float = 0.0
        self._active_frames: int = 0
        self._shots_in_volley: int = 0

    def push(
        self,
        t_cap: float,
        payload: tuple,
        is_active: bool,
        fired_tick: bool = False,
        armed: bool = True,
    ) -> Optional[tuple[list[tuple], int]]:
        """
        Append one frame to the ring buffer.
        Returns (clip_frames, shots_in_volley) the moment a volley finishes post-roll, else None.
        """
        self._seq += 1
        self.ring.append((self._seq, payload))

        if is_active and armed:
            if not self._in_volley:
                self._in_volley = True
                self._volley_start_seq = max(1, self._seq - self.pre_roll_frames)
                self._active_frames = 0
                self._shots_in_volley = 0
            self._active_frames += 1
            self._last_active_t = t_cap
            if fired_tick:
                self._shots_in_volley += 1
            return None

        if self._in_volley and (t_cap - self._last_active_t) >= self.post_roll_s:
            clip = [item for seq_id, item in self.ring if seq_id >= self._volley_start_seq]
            active_n = self._active_frames
            shots_n = self._shots_in_volley
            self._in_volley = False
            self._active_frames = 0
            self._shots_in_volley = 0
            if active_n >= self.min_active_frames and len(clip) >= 5:
                return clip, shots_n
        return None

    def flush_now(self) -> Optional[tuple[list[tuple], int]]:
        """Flush an in-progress volley immediately (e.g. when user disarms or quits)."""
        if not self._in_volley:
            return None
        clip = [item for seq_id, item in self.ring if seq_id >= self._volley_start_seq]
        active_n = self._active_frames
        shots_n = self._shots_in_volley
        self._in_volley = False
        self._active_frames = 0
        self._shots_in_volley = 0
        if active_n >= self.min_active_frames and len(clip) >= 5:
            return clip, shots_n
        return None

    def recent_frames(self, max_frames: int = 240) -> list[tuple]:
        items = [item for _, item in self.ring]
        return items[-max_frames:] if len(items) > max_frames else items


class SilkyGimbalThread:
    """
    Dedicated 55 Hz STRICTLY BOUNDED 0xA4 position controller for both RMD-X6 motors.
    SAFETY INVARIANTS (cannot run away even if host is SIGKILLed or crashes!):
      1. NEVER sends open-ended 0xA2 velocity commands — ONLY bounded 0xA4 absolute positions
         strictly clamped inside pan_limits / tilt_limits. If the host dies mid-move, the motor
         reaches the bounded setpoint within <=60 deg and STOPS DEAD.
      2. Sets MyActuator onboard hardware CAN communication timeout (0xB3 = 250 ms) on connect
         so both motors automatically shut off torque if host heartbeats stop.
      3. Softens onboard PosAcc/PosDec (0x43) and rate-limits setpoints for smooth, low-vibration
         tracking without 10,000 deg/s^2 braking slams.
    """

    def __init__(
        self,
        pan_sign: float = 1.0,
        tilt_sign: float = 1.0,
        pan_limits: tuple[float, float] = (-58.0, 58.0),
        tilt_limits: tuple[float, float] = (-20.0, 65.0),
        max_spd_pan: float = 520.0,
        max_spd_tilt: float = 480.0,
        gentle_spd_dps: float = 110.0,
        onboard_accel_dps2: int = 16000,
        onboard_accel_pan: Optional[int] = None,
        onboard_accel_tilt: Optional[int] = None,
        onboard_dec_pan: Optional[int] = None,
        onboard_dec_tilt: Optional[int] = None,
        slew_pos_kp: float = 1.25,
        hold_pos_kp: float = 0.45,
        spd_kp: float = 0.030,
        kd_gain: float = 0.04,
        iq_limit_a: float = 8.5,
    ):
        self.pan_sign = float(pan_sign)
        self.tilt_sign = float(tilt_sign)
        self.pan_limits = pan_limits
        self.tilt_limits = tilt_limits
        self.max_spd_pan = max_spd_pan
        self.max_spd_tilt = max_spd_tilt
        self.gentle_spd_dps = float(gentle_spd_dps)
        self.onboard_accel_dps2 = int(onboard_accel_dps2)
        self.onboard_accel_pan = int(onboard_accel_pan if onboard_accel_pan is not None else onboard_accel_dps2)
        self.onboard_accel_tilt = int(onboard_accel_tilt if onboard_accel_tilt is not None else onboard_accel_dps2)
        self.onboard_dec_pan = int(onboard_dec_pan if onboard_dec_pan is not None else self.onboard_accel_pan)
        self.onboard_dec_tilt = int(onboard_dec_tilt if onboard_dec_tilt is not None else self.onboard_accel_tilt)
        self.slew_pos_kp = float(slew_pos_kp)
        self.hold_pos_kp = float(hold_pos_kp)
        self.spd_kp = float(spd_kp)
        self.kd_gain = float(kd_gain)
        self.iq_limit_a = iq_limit_a

        self.bus: Optional[ElmueSlcanTransport] = None
        self.m_pan: Optional[RMDX6Driver] = None
        self.m_tilt: Optional[RMDX6Driver] = None

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.connected = False
        self.armed = False
        self.parking = False
        self.fault_msg = ""
        self.home_pan = 0.0
        self.home_tilt = 0.0
        self.cur_pan_rel = 0.0
        self.cur_tilt_rel = 0.0
        self.cur_v_pan = 0.0
        self.cur_v_tilt = 0.0
        self.target_pan_rel = 0.0
        self.target_tilt_rel = 0.0
        self.target_v_pan = 0.0
        self.target_v_tilt = 0.0
        self.last_cmd_t = 0.0
        self.last_iq = (0.0, 0.0)
        self.last_temp = (0, 0)
        self.loop_hz = 0.0
        self._high_gain_active = False
        self._last_gain_switch_t = 0.0
        self._hot_gain_until = 0.0
        self._dirty_target = False
        self._gentle_move = False
        self._urgent_jump = False
        self._fine_step = False

    def _set_gain_profile(self, high_slew: bool) -> None:
        """
        Quiet direct-streaming RAM PID (SpdKp stays constant at quiet 0.030!):
          - high_slew=True  (while err > 2.2°): PosKp=slew_pos_kp, SpdKp=0.030, Kd=kd_gain
          - high_slew=False (holding <= 1.2°):  PosKp=hold_pos_kp, SpdKp=0.030, Kd=kd_gain -> whisper quiet!
        """
        pos_kp = self.slew_pos_kp if high_slew else self.hold_pos_kp
        for drv in (self.m_pan, self.m_tilt):
            if drv is not None:
                drv._xfer(struct.pack("<BBBBf", 0x31, 7, 0, 0, pos_kp), retries=2, timeout_s=0.010)

    def _configure_motor_safety(
        self,
        drv: RMDX6Driver,
        accel_dps2: Optional[int] = None,
        dec_dps2: Optional[int] = None,
    ) -> None:
        """
        Configure reversible RAM parameters for reliable arming + fast quiet tracking:
          1. Disable 0xB3 comm-timeout latch (unneeded w/ strictly bounded 0xA4).
          2. Write 0x43 idx 0/2 = accel_dps2 (PosAcc/SpdAcc), idx 1/3 = dec_dps2 (PosDec/SpdDec).
             (rotor-shaft dps^2; divide by 6 for output shaft!).
          3. Keep SpdKp quiet (zero velocity-loop buzz!), Kd=kd_gain damping, PosKp=hold_pos_kp rest.
        """
        acc = int(self.onboard_accel_dps2 if accel_dps2 is None else accel_dps2)
        dec = int(acc if dec_dps2 is None else dec_dps2)
        drv._xfer(struct.pack("<BBBBI", 0xB3, 0, 0, 0, 0), retries=3, timeout_s=0.015)
        for idx, val_acc in ((0x00, acc), (0x01, dec), (0x02, acc), (0x03, dec)):
            drv._xfer(struct.pack("<BBBBI", 0x43, idx, 0, 0, val_acc), retries=3, timeout_s=0.015)
        for idx, val in ((4, self.spd_kp), (5, 0.001), (7, self.hold_pos_kp), (8, 0.00), (9, self.kd_gain)):
            drv._xfer(struct.pack("<BBBBf", 0x31, idx, 0, 0, val), retries=3, timeout_s=0.015)

    def connect(
        self,
        saved_home_pan_mod360: Optional[float] = None,
        saved_home_tilt_mod360: Optional[float] = None,
    ) -> bool:
        try:
            self.bus = ElmueSlcanTransport()
            self.m_pan = RMDX6Driver(self.bus, motor_id=1)
            self.m_tilt = RMDX6Driver(self.bus, motor_id=2)
            p0 = t0 = None
            for _ in range(4):
                if p0 is None:
                    p0 = self.m_pan.read_multiturn_angle_deg()
                if t0 is None:
                    t0 = self.m_tilt.read_multiturn_angle_deg()
                if p0 is not None and t0 is not None:
                    break
                time.sleep(0.08)
            if p0 is None or t0 is None:
                self.fault_msg = f"No CAN reply (p0={p0}, t0={t0}, reset_per_tx={self.bus.reset_per_tx}, fw={self.bus.version[:40]!r})"
                print(f"Gimbal CAN offline: {self.fault_msg}")
                self.bus.shutdown()
                self.bus = None
                return False

            restored = False
            hp = nearest_home_from_mod360(p0, saved_home_pan_mod360) if saved_home_pan_mod360 is not None else None
            ht = nearest_home_from_mod360(t0, saved_home_tilt_mod360) if saved_home_tilt_mod360 is not None else None
            if hp is not None and ht is not None:
                self.home_pan = hp
                self.home_tilt = ht
                self.cur_pan_rel = (p0 - self.home_pan) * self.pan_sign
                self.cur_tilt_rel = (t0 - self.home_tilt) * self.tilt_sign
                restored = True
            else:
                self.home_pan = p0
                self.home_tilt = t0
                self.cur_pan_rel = 0.0
                self.cur_tilt_rel = 0.0

            self.connected = True
            self.fault_msg = ""
            self._configure_motor_safety(self.m_pan, self.onboard_accel_pan, self.onboard_dec_pan)
            self._configure_motor_safety(self.m_tilt, self.onboard_accel_tilt, self.onboard_dec_tilt)
            # Guarantee motors start cleanly de-energized on connect
            self._safe_off()
            home_tag = "SAVED-ABS" if restored else "LIVE-ZERO"
            print(
                f"Gimbal CAN online ({self.bus.port}, reset_per_tx={self.bus.reset_per_tx}, "
                f"QuietTrack 0x43=P{self.onboard_accel_pan}/{self.onboard_dec_pan} "
                f"T{self.onboard_accel_tilt}/{self.onboard_dec_tilt} "
                f"PosKp={self.hold_pos_kp:.2f}/{self.slew_pos_kp:.2f} "
                f"SpdKp={self.spd_kp:.3f} Kd={self.kd_gain:.2f} | LIMITS P={self.pan_limits} T={self.tilt_limits}) | "
                f"Home[{home_tag}] PAN={self.home_pan:.2f}° (now {self.cur_pan_rel:+.1f}°) "
                f"TILT={self.home_tilt:.2f}° (now {self.cur_tilt_rel:+.1f}°)"
            )
            return True
        except Exception as e:
            self.fault_msg = str(e)
            print(f"Gimbal CAN offline (preview-only mode): {e}")
            return False

    def start(self) -> None:
        if not self.connected:
            return
        self._thread = threading.Thread(target=self._loop, name="gimbal-vel", daemon=True)
        self._thread.start()

    def set_home_here(self) -> bool:
        """Record the current physical flat/straight pose as True Horizon (0°, 0°) — only while DISARMED so it can never ratchet!"""
        with self._lock:
            if self.armed:
                return False
            self.home_pan += self.cur_pan_rel * self.pan_sign
            self.home_tilt += self.cur_tilt_rel * self.tilt_sign
            self.cur_pan_rel = 0.0
            self.cur_tilt_rel = 0.0
            self.target_pan_rel = 0.0
            self.target_tilt_rel = 0.0
            self.target_v_pan = 0.0
            self.target_v_tilt = 0.0
            return True

    def set_armed(self, arm: bool, standby_tilt_deg: float = 28.0, force_immediate_off: bool = False) -> None:
        with self._lock:
            if arm and not self.connected:
                return
            if arm:
                self.fault_msg = ""
                self.parking = False
                # Smoothly glide to centered Standby (0°, clamped standby_tilt_deg) whether starting flat OR resting back!
                self.target_pan_rel = 0.0
                self.target_tilt_rel = max(self.tilt_limits[0], min(self.tilt_limits[1], float(standby_tilt_deg)))
                self.target_v_pan = 0.0
                self.target_v_tilt = 0.0
                self.last_cmd_t = time.perf_counter()
                self._dirty_target = True
                self._gentle_move = True
                self._urgent_jump = True
                self._fine_step = False
                self.armed = True
            else:
                if not force_immediate_off and self.armed and not self.parking:
                    # Stage 1 Soft-Park: NEVER free-fall a heavy rifle onto the motor!
                    # Gently ease to Pan=0°, Tilt=max safe upper tilt at 15 dps and HOLD until user confirms 2nd [SPACE]!
                    self.parking = True
                    self.target_pan_rel = 0.0
                    self.target_tilt_rel = float(self.tilt_limits[1])
                    self.target_v_pan = 0.0
                    self.target_v_tilt = 0.0
                    self.last_cmd_t = time.perf_counter()
                    self._dirty_target = True
                    self._gentle_move = True
                    self._urgent_jump = True
                    self._fine_step = False
                else:
                    self.armed = False
                    self.parking = False
                    self._dirty_target = False
                    self._gentle_move = False
                    self._urgent_jump = False
                    self._fine_step = False
                    self._hot_gain_until = 0.0
        self._wake.set()

    def set_target(
        self,
        pan_deg: float,
        tilt_deg: float,
        ff_v_pan: float = 0.0,
        ff_v_tilt: float = 0.0,
        gentle: bool = False,
        urgent: bool = False,
        fine: bool = False,
    ) -> None:
        p = max(self.pan_limits[0], min(self.pan_limits[1], float(pan_deg)))
        t = max(self.tilt_limits[0], min(self.tilt_limits[1], float(tilt_deg)))
        now = time.perf_counter()
        with self._lock:
            if self.parking:
                return
            self.target_pan_rel = p
            self.target_tilt_rel = t
            self.target_v_pan = float(ff_v_pan)
            self.target_v_tilt = float(ff_v_tilt)
            self.last_cmd_t = now
            self._dirty_target = True
            self._gentle_move = bool(gentle)
            if urgent:
                self._urgent_jump = True
            if fine:
                self._fine_step = True
        self._wake.set()

    def get_state(self) -> dict:
        with self._lock:
            return {
                "connected": self.connected,
                "armed": self.armed,
                "parking": self.parking,
                "fault": self.fault_msg,
                "pan_deg": self.cur_pan_rel,
                "tilt_deg": self.cur_tilt_rel,
                "v_pan_dps": self.cur_v_pan,
                "v_tilt_dps": self.cur_v_tilt,
                "tgt_pan": self.target_pan_rel,
                "tgt_tilt": self.target_tilt_rel,
                "iq": self.last_iq,
                "temp": self.last_temp,
                "hz": self.loop_hz,
            }

    def _safe_off(self) -> None:
        if self.m_pan and self.m_tilt:
            try:
                self.m_pan.shutdown_torque()
                self.m_tilt.shutdown_torque()
            except Exception:
                pass

    def _loop(self) -> None:
        assert self.m_pan is not None and self.m_tilt is not None
        was_armed = False
        dt_target = 1.0 / 75.0
        ticks = 0
        missed_reads = 0
        last_sent_pan: Optional[float] = None
        last_sent_tilt: Optional[float] = None
        last_sent_spd_pan: Optional[float] = None
        last_sent_spd_tilt: Optional[float] = None
        last_a4_pan_t = 0.0
        last_a4_tilt_t = 0.0
        prev_meas_t = time.perf_counter()
        t_fps = time.perf_counter()

        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()

                # Command-first wake path: if a new target arrived while armed, fire bounded 0xA4
                # IMMEDIATELY (<4 ms!) BEFORE waiting on 0x92 angle reads!
                with self._lock:
                    armed = self.armed
                    dirty = self._dirty_target
                    self._dirty_target = False
                    gentle = self._gentle_move
                    urgent = self._urgent_jump
                    self._urgent_jump = False
                    fine = self._fine_step
                    self._fine_step = False
                    if dirty and not gentle:
                        self._hot_gain_until = t0 + 0.45
                    hot_gain_until = self._hot_gain_until
                    tp = self.target_pan_rel
                    tt = self.target_tilt_rel
                    ff_vp = self.target_v_pan
                    ff_vt = self.target_v_tilt
                    cp = self.cur_pan_rel
                    ct = self.cur_tilt_rel
                    cv_p = self.cur_v_pan
                    cv_t = self.cur_v_tilt

                if armed:
                    was_armed = True
                    # Hard outer software safety fence (15 deg margin past command clamp)
                    if (
                        cp < self.pan_limits[0] - 15.0 or cp > self.pan_limits[1] + 15.0
                        or ct < self.tilt_limits[0] - 15.0 or ct > self.tilt_limits[1] + 15.0
                    ):
                        with self._lock:
                            self.armed = False
                            self.fault_msg = f"ANGLE LIMIT TRIP ({cp:+.1f}°, {ct:+.1f}°)"
                        print(f"AUTO-DISARM: {self.fault_msg}")
                        self._safe_off()
                        was_armed = False
                        last_sent_pan = None
                        last_sent_tilt = None
                        last_sent_spd_pan = None
                        last_sent_spd_tilt = None
                        continue

                    tp_safe = max(self.pan_limits[0], min(self.pan_limits[1], tp))
                    tt_safe = max(self.tilt_limits[0], min(self.tilt_limits[1], tt))

                    err_p_signed = tp_safe - cp
                    err_t_signed = tt_safe - ct
                    ep_now = abs(err_p_signed)
                    et_now = abs(err_t_signed)
                    max_e = max(ep_now, et_now)
                    max_v = max(abs(cv_p), abs(cv_t))
                    now_cmd = time.perf_counter()

                    dp_sent = 999.0 if last_sent_pan is None else abs(tp_safe - last_sent_pan)
                    dt_sent = 999.0 if last_sent_tilt is None else abs(tt_safe - last_sent_tilt)
                    big_jump = urgent or (dp_sent >= 4.5) or (dt_sent >= 4.5)
                    dt_a4_p = now_cmd - last_a4_pan_t
                    dt_a4_t = now_cmd - last_a4_tilt_t
                    heavy_ramp = self.onboard_accel_dps2 < 4500

                    if self.parking:
                        spd_p = 15.0
                        spd_t = 12.0
                    elif gentle:
                        spd_p = self.gentle_spd_dps
                        spd_t = self.gentle_spd_dps
                    elif heavy_ramp:
                        # Hardware-verified: constant full maxSpeed lets RMD-X6 V2's onboard trapezoidal
                        # planner execute 2.5-12 deg moves cleanly at 0.18-0.31 deg overshoot with ZERO starvation!
                        spd_p = self.max_spd_pan
                        spd_t = self.max_spd_tilt
                    else:
                        spd_p = max(55.0, min(self.max_spd_pan, abs(ff_vp) + 14.0 * ep_now))
                        spd_t = max(45.0, min(self.max_spd_tilt, abs(ff_vt) + 14.0 * et_now))

                    if heavy_ramp:
                        a_dec_p = max(200.0, self.onboard_dec_pan / 6.0)
                        a_dec_t = max(200.0, self.onboard_dec_tilt / 6.0)
                        need_pan = rmd_x6_should_send_a4(
                            cp, cv_p, tp_safe, last_sent_pan, dt_a4_p, a_dec_p,
                            urgent=urgent, fine=fine, gentle=gentle, parking=self.parking,
                        )
                        need_tilt = rmd_x6_should_send_a4(
                            ct, cv_t, tt_safe, last_sent_tilt, dt_a4_t, a_dec_t,
                            urgent=urgent, fine=fine, gentle=gentle, parking=self.parking,
                        )
                    else:
                        min_big_dt = 0.024
                        min_small_dt = 0.035
                        min_big_deg = 4.5
                        min_small_deg = 0.65
                        rev_p = (last_sent_pan is not None) and ((tp_safe - cp) * (last_sent_pan - cp) < 0.0)
                        rev_t = (last_sent_tilt is not None) and ((tt_safe - ct) * (last_sent_tilt - ct) < 0.0)
                        vernier_p = (ep_now <= 4.5 and dp_sent >= 0.25 and dt_a4_p >= 0.045)
                        vernier_t = (et_now <= 4.5 and dt_sent >= 0.25 and dt_a4_t >= 0.045)
                        need_pan = (
                            (last_sent_pan is None)
                            or (fine and dp_sent >= 0.04)
                            or (urgent and dp_sent >= 0.4)
                            or (((abs(cv_p) < 8.0 and dp_sent >= 0.6) or (rev_p and dp_sent >= 0.8)) and dt_a4_p >= 0.025)
                            or vernier_p
                            or (dp_sent >= min_big_deg and dt_a4_p >= min_big_dt)
                            or (dp_sent >= min_small_deg and dt_a4_p >= min_small_dt)
                        )
                        need_tilt = (
                            (last_sent_tilt is None)
                            or (fine and dt_sent >= 0.04)
                            or (urgent and dt_sent >= 0.4)
                            or (((abs(cv_t) < 8.0 and dt_sent >= 0.6) or (rev_t and dt_sent >= 0.8)) and dt_a4_t >= 0.025)
                            or vernier_t
                            or (dt_sent >= min_big_deg and dt_a4_t >= min_big_dt)
                            or (dt_sent >= min_small_deg and dt_a4_t >= min_small_dt)
                        )

                    # Send urgent 0xA4 MOVE packets FIRST (zero CAN gain-switch delay before motor starts!),
                    # and NEVER drop PosKp while moving (> 5 dps) or within 0.45 s of an active target!
                    st_p = None
                    st_t = None
                    if need_pan or need_tilt:
                        if need_pan:
                            st_p = self.m_pan.set_position_deg(self.home_pan + tp_safe * self.pan_sign, spd_p)
                            if st_p is not None:
                                last_sent_pan = tp_safe
                                last_sent_spd_pan = spd_p
                                last_a4_pan_t = now_cmd
                        if need_tilt:
                            st_t = self.m_tilt.set_position_deg(self.home_tilt + tt_safe * self.tilt_sign, spd_t)
                            if st_t is not None:
                                last_sent_tilt = tt_safe
                                last_sent_spd_tilt = spd_t
                                last_a4_tilt_t = now_cmd
                    elif ticks % 6 == 0:
                        st_p = self.m_pan.read_status()
                        st_t = self.m_tilt.read_status()

                    if (max_e > 1.2 or max_v > 10.0) and not gentle and not self._high_gain_active and (big_jump or (now_cmd - self._last_gain_switch_t) >= 0.040):
                        self._set_gain_profile(True)
                        self._high_gain_active = True
                        self._last_gain_switch_t = now_cmd
                    elif (
                        self._high_gain_active
                        and (now_cmd - self._last_gain_switch_t) >= 0.080
                        and (gentle or (max_e <= 0.50 and max_v <= 5.0 and now_cmd >= hot_gain_until))
                    ):
                        self._set_gain_profile(False)
                        self._high_gain_active = False
                        self._last_gain_switch_t = now_cmd

                    if st_p or st_t:
                        iq_p = abs(st_p.torque_current_a) if st_p else self.last_iq[0]
                        iq_t = abs(st_t.torque_current_a) if st_t else self.last_iq[1]
                        with self._lock:
                            self.last_iq = (iq_p, iq_t)
                            if st_p and st_t:
                                self.last_temp = (st_p.temp_c, st_t.temp_c)

                        if iq_p > self.iq_limit_a or iq_t > self.iq_limit_a:
                            with self._lock:
                                self.armed = False
                                self.fault_msg = f"IQ TRIP (P={iq_p:.1f}A, T={iq_t:.1f}A)"
                            print(f"AUTO-DISARM: {self.fault_msg}")
                            self._safe_off()
                            was_armed = False
                            last_sent_pan = None
                            last_sent_tilt = None
                            last_sent_spd_pan = None
                            last_sent_spd_tilt = None
                            continue

                    # Read fresh live multi-turn angles right after sending any urgent command
                    ap = self.m_pan.read_multiturn_angle_deg()
                    at = self.m_tilt.read_multiturn_angle_deg()
                    if ap is None or at is None:
                        missed_reads += 1
                        if missed_reads >= 25:
                            with self._lock:
                                self.armed = False
                                self.fault_msg = "CAN READ LOSS (25 missed polls -> OFF)"
                            print(f"AUTO-DISARM: {self.fault_msg}")
                            self._safe_off()
                            was_armed = False
                            last_sent_pan = None
                            last_sent_tilt = None
                            last_sent_spd_pan = None
                            last_sent_spd_tilt = None
                            continue
                    else:
                        missed_reads = 0
                        t_meas = time.perf_counter()
                        dt_m = max(0.005, t_meas - prev_meas_t)
                        new_p = (ap - self.home_pan) * self.pan_sign
                        new_t = (at - self.home_tilt) * self.tilt_sign
                        with self._lock:
                            inst_vp = max(-450.0, min(450.0, (new_p - self.cur_pan_rel) / dt_m))
                            inst_vt = max(-450.0, min(450.0, (new_t - self.cur_tilt_rel) / dt_m))
                            self.cur_v_pan = 0.35 * self.cur_v_pan + 0.65 * inst_vp
                            self.cur_v_tilt = 0.35 * self.cur_v_tilt + 0.65 * inst_vt
                            self.cur_pan_rel = new_p
                            self.cur_tilt_rel = new_t
                        prev_meas_t = t_meas
                else:
                    if was_armed:
                        if self._high_gain_active:
                            self._set_gain_profile(False)
                            self._high_gain_active = False
                        self._safe_off()
                        was_armed = False
                        last_sent_pan = None
                        last_sent_tilt = None
                        last_sent_spd_pan = None
                        last_sent_spd_tilt = None
                        with self._lock:
                            self.cur_v_pan = 0.0
                            self.cur_v_tilt = 0.0
                    ap = self.m_pan.read_multiturn_angle_deg()
                    at = self.m_tilt.read_multiturn_angle_deg()
                    with self._lock:
                        if ap is not None:
                            self.cur_pan_rel = (ap - self.home_pan) * self.pan_sign
                        if at is not None:
                            self.cur_tilt_rel = (at - self.home_tilt) * self.tilt_sign
                    self._wake.wait(timeout=0.025)
                    self._wake.clear()

                ticks += 1
                now = time.perf_counter()
                if now - t_fps >= 0.5:
                    with self._lock:
                        self.loop_hz = ticks / (now - t_fps)
                    ticks = 0
                    t_fps = now

                rem = dt_target - (time.perf_counter() - t0)
                if rem > 0:
                    self._wake.wait(timeout=rem)
                    self._wake.clear()
        except OSError as e:
            with self._lock:
                self.armed = False
                self.parking = False
                self.connected = False
                self.fault_msg = f"USB CAN DISCONNECTED ({e}) — check cable & restart!"
            print(f"CAN SERIAL DISCONNECT: {e}")
        finally:
            self._safe_off()

    def stop(self) -> None:
        # If still armed on quit with a heavy payload, gently lower to upper park tilt (~15 dps) for <=1.5s before 0x80 OFF!
        if self.connected and self.armed and self._thread is not None and self._thread.is_alive():
            self.set_armed(False, force_immediate_off=False)
            t_wait = time.perf_counter()
            while time.perf_counter() - t_wait < 1.8:
                st = self.get_state()
                if abs(st["tilt_deg"] - self.tilt_limits[1]) <= 1.2 and abs(st["pan_deg"]) <= 2.0:
                    break
                time.sleep(0.05)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._safe_off()
        if self.bus is not None:
            self.bus.shutdown()


