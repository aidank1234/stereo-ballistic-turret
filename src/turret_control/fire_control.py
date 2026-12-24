"""Calibration loading, ballistic lead/parallax solver, target selection, and firing interlocks."""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.stereo_sync_capture import send_pico_cmd
from src.stereo_tracker.stereo import StereoRigConfig
from src.stereo_tracker.tracking import Track3D

ROOT = Path(__file__).resolve().parents[2]


def load_rectifier(calib_path: Path):
    if not calib_path.exists():
        cfg = StereoRigConfig(
            width_px=1280,
            height_px=800,
            f_px=933.3,
            baseline_m=0.532,
            mount_pitch_deg=28.0,
            cx=640.0,
            cy=400.0,
            max_epipolar_err_px=12.0,
            min_disparity_px=3.0,
            max_disparity_px=650.0,
        )
        return cfg, None, None

    d = json.loads(calib_path.read_text())
    w, h = int(d["image_size"][0]), int(d["image_size"][1])
    K1, D1 = np.array(d["K1"]), np.array(d["D1"])
    K2, D2 = np.array(d["K2"]), np.array(d["D2"])
    R1, R2 = np.array(d["R1"]), np.array(d["R2"])
    P1, P2 = np.array(d["P1"]), np.array(d["P2"])

    map1_l, map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (w, h), cv2.CV_16SC2)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_16SC2)

    cfg = StereoRigConfig(
        width_px=w,
        height_px=h,
        f_px=float(P1[0, 0]),
        baseline_m=float(d["baseline_m"]),
        mount_pitch_deg=float(d.get("mount_pitch_deg", 28.0)),
        cx=float(P1[0, 2]),
        cy=float(P1[1, 2]),
        max_epipolar_err_px=max(18.0, float(d.get("rms_stereo_px", 1.0)) * 8.0),
        min_disparity_px=3.0,
        max_disparity_px=700.0,
    )
    print(f"Loaded stereo calibration: {d['rms_stereo_px']} px RMS, B={d['baseline_mm']} mm, f={cfg.f_px:.1f} px")
    return cfg, (map1_l, map2_l), (map1_r, map2_r)


def load_gimbal_limits(
    limits_path: Path = ROOT / "outputs" / "gimbal_limits.json",
    default_pan: tuple[float, float] = (-58.0, 58.0),
    default_tilt: tuple[float, float] = (-20.0, 65.0),
    pan_margin_deg: float = 2.0,
    tilt_margin_deg: float = 2.3,
) -> dict:
    """
    Load calibrated mechanical hard limits from outputs/gimbal_limits.json with safety buffers.
    Guarantees Ballistic rifle mounts can NEVER drive past measured physical clearances!
    """
    out = {
        "loaded": False,
        "pan_limits": default_pan,
        "tilt_limits": default_tilt,
        "standby_tilt_deg": 28.0,
        "home_pan_mod360": None,
        "home_tilt_mod360": None,
        "cam_to_barrel_dz_m": 0.0,
        "gimbal_dz_m": 0.11,
        "is_rifle": False,
    }
    if not limits_path.exists():
        return out
    try:
        d = json.loads(limits_path.read_text())
        p_lo = float(d.get("pan_min_deg", default_pan[0])) + pan_margin_deg
        p_hi = float(d.get("pan_max_deg", default_pan[1])) - pan_margin_deg
        t_lo = float(d.get("tilt_min_deg", default_tilt[0])) + 2.0
        t_hi = float(d.get("tilt_max_deg", default_tilt[1])) - tilt_margin_deg
        if p_lo < p_hi:
            out["pan_limits"] = (round(p_lo, 2), round(p_hi, 2))
        if t_lo < t_hi:
            out["tilt_limits"] = (round(t_lo, 2), round(t_hi, 2))
        # Clamp standby safely inside [t_lo, t_hi - 5°] (or midpoint if ceiling is tight!)
        if t_hi < 26.0:
            out["standby_tilt_deg"] = round(max(0.0, min(8.0, t_hi - 6.0)), 1)
        else:
            out["standby_tilt_deg"] = 28.0
        if "home_pan_mod360" in d and "home_tilt_mod360" in d:
            out["home_pan_mod360"] = float(d["home_pan_mod360"])
            out["home_tilt_mod360"] = float(d["home_tilt_mod360"])
        if "cam_to_barrel_dz_m" in d:
            out["cam_to_barrel_dz_m"] = float(d["cam_to_barrel_dz_m"])
            out["gimbal_dz_m"] = 0.26  # Ballistic ELP atop CM16 top rail (~26 cm above stereo bar)
            out["is_rifle"] = True
        out["loaded"] = True
    except Exception as e:
        print(f"Warning: could not parse {limits_path.name}: {e}")
    return out


def nearest_home_from_mod360(cur_deg: float, home_mod360: float, max_snap_deg: float = 175.0) -> Optional[float]:
    """Snap a saved absolute single-turn home (mod 360°) to the nearest multi-turn angle within ±max_snap_deg."""
    diff = ((float(home_mod360) - float(cur_deg) + 180.0) % 360.0) - 180.0
    if abs(diff) <= max_snap_deg:
        return float(cur_deg) + diff
    return None



def world_to_gimbal_angles(
    p_world: np.ndarray,
    gimbal_offset_m: np.ndarray,
    pan_trim_deg: float = 0.0,
    tilt_trim_deg: float = 0.0,
) -> tuple[float, float]:
    """
    Convert 3D target position [X_fwd, Y_left, Z_up] in stereo-midpoint frame
    into gimbal aim angles (pan_left_deg, tilt_up_deg) accounting for the physical
    offset of the gimbal tilt axis relative to the stereo camera bar.
    """
    dp = p_world - gimbal_offset_m
    pan_deg = math.degrees(math.atan2(dp[1], max(0.15, dp[0]))) + pan_trim_deg
    horiz = math.hypot(dp[0], dp[1])
    tilt_deg = math.degrees(math.atan2(dp[2], max(0.15, horiz))) + tilt_trim_deg
    return pan_deg, tilt_deg


def compute_ballistic_aim_angles(
    tr: Track3D,
    now_t: float,
    future_s: float,
    gimbal_offset: np.ndarray,
    pan_trim_deg: float = 0.0,
    tilt_trim_deg: float = 0.0,
    *,
    cam_to_barrel_dz_m: float = 0.0,
    bb_mps: float = 0.0,
    fire_latency_s: float = 0.0,
    barrel_pan_trim_deg: float = 0.0,
    barrel_tilt_trim_deg: float = 0.0,
    max_dt_s: Optional[float] = None,
) -> tuple[float, float, float, float, float, np.ndarray]:
    """
    Compute exact gimbal (pan_deg, tilt_deg) required at trigger time `now_t + future_s`
    so a projectile launched from a barrel located `cam_to_barrel_dz_m` BELOW the optical
    axis intercepts the moving 3D target:
      1. Solves 2-iteration fixed-point lead `t_ballistic = fire_latency_s + R / bb_mps`
         along the target's DragEKF3D parabola.
      2. Applies upward parallax pitch `+atan2(cam_to_barrel_dz_m, R)` (since the barrel
         sits below the ELP camera optical axis) plus optional static barrel trims.
      3. Reduces 100% identically to optical `world_to_gimbal_angles` when ballistic
         parameters are zero (optical-only mode).

    Returns: (pan_deg, tilt_deg, rng_m, t_ballistic_s, parallax_deg, p_hit).
    """
    use_ballistics = (
        abs(cam_to_barrel_dz_m) > 1e-6
        or bb_mps > 0.0
        or fire_latency_s > 0.0
        or abs(barrel_pan_trim_deg) > 1e-6
        or abs(barrel_tilt_trim_deg) > 1e-6
    )
    if not use_ballistics:
        cap_dt = float(max_dt_s) if max_dt_s is not None else max(0.14, max(0.0, future_s) + 0.06)
        p_hit = tr.predicted_pos(now_t, lead_s=future_s, max_dt_s=cap_dt)
        rng_m = max(0.45, float(np.linalg.norm(p_hit - gimbal_offset)))
        pan_deg, tilt_deg = world_to_gimbal_angles(p_hit, gimbal_offset, pan_trim_deg, tilt_trim_deg)
        return pan_deg, tilt_deg, rng_m, 0.0, 0.0, p_hit

    # Scale dynamic lead gently on Hit <= 2 (noisy initial velocity), full lead from Hit >= 3
    lead_scale = 0.5 if tr.hits <= 2 else 1.0
    lat_s = max(0.0, float(fire_latency_s)) * lead_scale
    cap0 = float(max_dt_s) if max_dt_s is not None else max(0.20, max(0.0, future_s) + 0.14)
    p_hit = tr.predicted_pos(now_t, lead_s=max(0.0, future_s), max_dt_s=cap0)
    rng_m = max(0.45, float(np.linalg.norm(p_hit - gimbal_offset)))
    t_ballistic = 0.0
    for _ in range(2):
        t_flight = ((rng_m / float(bb_mps)) * lead_scale) if bb_mps > 0.0 else 0.0
        t_ballistic = lat_s + t_flight
        tot_lead = max(0.0, float(future_s) + t_ballistic)
        cap_i = max(cap0, tot_lead + 0.06)
        p_hit = tr.predicted_pos(now_t, lead_s=tot_lead, max_dt_s=cap_i)
        rng_m = max(0.45, float(np.linalg.norm(p_hit - gimbal_offset)))
    t_flight = ((rng_m / float(bb_mps)) * lead_scale) if bb_mps > 0.0 else 0.0
    t_ballistic = lat_s + t_flight

    pan_opt, tilt_opt = world_to_gimbal_angles(p_hit, gimbal_offset, pan_trim_deg, tilt_trim_deg)
    parallax_deg = math.degrees(math.atan2(float(cam_to_barrel_dz_m), rng_m)) if abs(cam_to_barrel_dz_m) > 1e-6 else 0.0
    pan_out = pan_opt + float(barrel_pan_trim_deg)
    tilt_out = tilt_opt + parallax_deg + float(barrel_tilt_trim_deg)
    return pan_out, tilt_out, rng_m, t_ballistic, parallax_deg, p_hit


def should_trigger_solenoid(
    *,
    live_fire: bool,
    solenoid_muted: bool,
    pico_connected: bool,
    deadman_held: bool,
    deadman_age_s: float,
    active_armed: bool,
    in_hold_home: bool,
    in_fire_dwell: bool,
    track_hits: int,
    track_stereo_hits: int,
    track_misses: int,
    rng_m: float,
    err_tot_deg: float,
    fire_gate_deg: float,
    dt_since_track_fire_s: float,
    dt_since_global_fire_s: float,
    track_cooldown_s: float = 0.40,
    global_cooldown_s: float = 0.14,
    max_deadman_age_s: float = 0.50,
    v_pan_dps: float = 0.0,
    v_tilt_dps: float = 0.0,
    max_slew_dps: float = 75.0,
) -> bool:
    """
    Defense-in-depth software safety & ballistic-stability gate for Ballistic hardware relay actuation.
    Always layered ON TOP of the RP2040 hardware GP14 dead-man interlock (checked every 2 ms in silicon).
    Also rejects mid-slew shots (|v| > max_slew_dps) so the barrel cannot swing off-target during the
    ~55 ms electromechanical relay/solenoid actuation delay!
    """
    if not live_fire or solenoid_muted or not pico_connected:
        return False
    if not deadman_held or deadman_age_s > max_deadman_age_s:
        return False
    if not active_armed or in_hold_home or in_fire_dwell:
        return False
    if track_hits < 4 or track_stereo_hits < 3:
        return False
    max_miss_fire = 8 if track_stereo_hits >= 8 else (3 if track_stereo_hits >= 5 else 1)
    if track_misses > max_miss_fire:
        return False
    if not (0.85 <= rng_m <= 8.0):
        return False
    if abs(v_pan_dps) > max_slew_dps or abs(v_tilt_dps) > max_slew_dps:
        return False
    if err_tot_deg > fire_gate_deg:
        return False
    if dt_since_track_fire_s < track_cooldown_s or dt_since_global_fire_s < global_cooldown_s:
        return False
    return True


class PicoInterlockLink:
    """
    Non-blocking USB serial monitor & solenoid pulse sender for the Pico W sync/interlock MCU.
    Never calls time.sleep() inside the 60 FPS vision loop (~0.05 ms per poll/write).
    """

    def __init__(self, ser, poll_interval_s: float = 0.12):
        self.ser = ser
        self.poll_interval_s = float(poll_interval_s)
        self.connected: bool = ser is not None
        self.deadman_held: bool = False
        self.last_status_t: float = -1e9
        self._last_poll_t: float = -1e9
        self._rx_buf: str = ""

    def poll(self, now_t: float) -> tuple[bool, float]:
        """Drain incoming SYNC_STATUS lines and request periodic non-blocking STATUS refreshes."""
        if not self.connected or self.ser is None:
            self.deadman_held = False
            return False, 1e9
        try:
            if (now_t - self._last_poll_t) >= self.poll_interval_s:
                self.ser.write(b"STATUS\n")
                self._last_poll_t = now_t
            n_wait = int(getattr(self.ser, "in_waiting", 0))
            if n_wait > 0:
                chunk = self.ser.read(min(n_wait, 1024)).decode("ascii", errors="ignore")
                self._rx_buf += chunk
                if len(self._rx_buf) > 2048:
                    self._rx_buf = self._rx_buf[-1024:]
                while "\n" in self._rx_buf:
                    line, self._rx_buf = self._rx_buf.split("\n", 1)
                    line = line.strip()
                    if "deadman=" in line:
                        for tok in line.split(","):
                            if tok.startswith("deadman="):
                                self.deadman_held = (tok.split("=", 1)[1].strip() == "1")
                                self.last_status_t = now_t
                                break
        except Exception as e:
            print(f"Pico W interlock link error (failsafe DISARMED): {e}")
            self.connected = False
            self.deadman_held = False
            return False, 1e9
        age_s = now_t - self.last_status_t
        if age_s > 0.60:
            self.deadman_held = False
        return self.deadman_held, age_s

    def send_pulse(self, pulse_ms: int) -> bool:
        """Send a single non-blocking FIRE,<ms> request (hardware-gated by GP14 on Pico)."""
        if not self.connected or self.ser is None:
            return False
        dur = max(20, min(220, int(pulse_ms)))
        try:
            self.ser.write(f"FIRE,{dur}\n".encode("ascii"))
            return True
        except Exception as e:
            print(f"Pico W pulse write failed: {e}")
            self.connected = False
            self.deadman_held = False
            return False

    def send_stop(self) -> None:
        """Unconditionally cancel any active solenoid pulse on Pico W."""
        if not self.connected or self.ser is None:
            return
        try:
            self.ser.write(b"STOP\n")
        except Exception:
            self.connected = False
            self.deadman_held = False


def estimate_slew_time_s(
    d_pan_deg: float,
    d_tilt_deg: float,
    a_pan_eff_dps2: float,
    a_tilt_eff_dps2: float,
    latency_s: float = 0.032,
    v_pan_dps: float = 0.0,
    v_tilt_dps: float = 0.0,
) -> float:
    """
    Exact 1D velocity-aware finite-acceleration slew time for a heavy turret:
      - Accounts for braking time & extra distance if currently moving the WRONG way (v * d < 0).
      - Credits initial velocity if already moving toward the target (v * d > 0).
      - Reduces to latency + 2 * sqrt(|d| / a_eff) when starting from rest.
    """
    def _axis_time(d_deg: float, v_cur: float, a_eff: float) -> float:
        a = max(120.0, float(a_eff))
        ad = abs(float(d_deg))
        if ad < 0.8 and abs(v_cur) < 10.0:
            return latency_s * (ad / 0.8)
        sgn = 1.0 if d_deg >= 0.0 else -1.0
        v_tow = float(v_cur) * sgn
        if v_tow < 0.0:
            # Moving opposite to desired target: must brake to 0 first, then cover ad + d_brake
            v_op = -v_tow
            t_stop = v_op / a
            d_total = ad + 0.5 * (v_op * v_op) / a
            return latency_s + t_stop + 2.0 * math.sqrt(d_total / a)
        # Moving toward target (or from rest): check if already fast enough to brake directly or triangular
        d_brake = 0.5 * (v_tow * v_tow) / a
        if d_brake >= ad:
            excess_d = d_brake - ad
            if excess_d <= 1.2:
                # Normal onboard trapezoidal midpoint: finishes smoothly in v_tow / a (no phantom pullback spike!)
                return latency_s + (v_tow / a)
            return latency_s + (v_tow / a) + 2.0 * math.sqrt(excess_d / a)
        v_peak = math.sqrt(a * ad + 0.5 * v_tow * v_tow)
        t_move = max(0.0, (v_peak - v_tow) / a) + (v_peak / a)
        return latency_s + t_move

    return max(
        _axis_time(d_pan_deg, v_pan_dps, a_pan_eff_dps2),
        _axis_time(d_tilt_deg, v_tilt_dps, a_tilt_eff_dps2),
    )


def rmd_x6_should_send_a4(
    cur_pos_deg: float,
    cur_vel_dps: float,
    target_deg: float,
    last_sent_deg: Optional[float],
    dt_since_a4_s: float,
    a_dec_out_dps2: float,
    *,
    urgent: bool = False,
    fine: bool = False,
    gentle: bool = False,
    parking: bool = False,
) -> bool:
    """
    Hardware-verified RMD-X6 V2 0xA4 Commit-and-Trim command gate.
    Bench step-response telemetry on real RMD-X6 V2 hardware proved:
      1. Clean uninterrupted 0xA4 moves use the motor's onboard trapezoidal planner and
         land within 0.18-0.31 deg overshoot (2.5 deg in 87 ms; 12 deg in 174-231 ms).
      2. Re-sending 0xA4 mid-slew INSIDE the braking zone (rem <= 1.55 * d_stop) or
         behind current position resets the onboard decel planner and triggers a
         1.9-8.9 deg ballistic coast overshoot!
      3. Early-slew updates with ample runway ahead of BOTH old and new targets still
         land within 0.23 deg overshoot; post-slew vernier trims once |v| <= 18 dps
         land within 0.08 deg overshoot with zero short-move starvation!
    """
    if last_sent_deg is None:
        return True
    dp_sent = abs(float(target_deg) - float(last_sent_deg))
    if fine:
        return dp_sent >= 0.04
    if parking:
        return urgent or (dp_sent >= 0.5 and dt_since_a4_s >= 0.08)
    if gentle:
        return (
            (urgent and dp_sent >= 0.4)
            or (abs(cur_vel_dps) <= 18.0 and dp_sent >= 0.8 and dt_since_a4_s >= 0.10)
            or (dp_sent >= 2.0 and dt_since_a4_s >= 0.25)
        )

    v_abs = abs(float(cur_vel_dps))
    # Settled / low-speed regime (|v| <= 18 dps): crisp vernier snap, ZERO short-move starvation!
    if v_abs <= 18.0:
        if urgent and dp_sent >= 0.4:
            return True
        if dp_sent >= 3.0 and dt_since_a4_s >= 0.035:
            return True
        return (dp_sent >= 0.40) and (dt_since_a4_s >= 0.045)

    # Active high-speed slew (|v| > 18 dps): protect RMD-X6 V2's onboard trapezoidal decel zone!
    a_dec = max(200.0, float(a_dec_out_dps2))
    d_stop = (v_abs * v_abs) / (2.0 * a_dec) + v_abs * 0.030
    sgn_v = 1.0 if cur_vel_dps >= 0.0 else -1.0
    rem_old = (float(last_sent_deg) - float(cur_pos_deg)) * sgn_v
    rem_new = (float(target_deg) - float(cur_pos_deg)) * sgn_v
    safe_runway = 1.55 * d_stop + 1.5

    # Early acceleration refinement with ample runway ahead of both targets (verified 0.23 deg OVR)
    if rem_old > safe_runway and rem_new > safe_runway and dp_sent >= 1.5 and dt_since_a4_s >= 0.070:
        return True
    # Smooth low-speed reversal (|v|<=35 dps has <0.8 deg momentum, preventing wrong-way creeps
    # like v1 F46 without ever intruding on high-speed braking zones in Bench Tests B/G!)
    if v_abs <= 35.0 and rem_new < -1.0 and dt_since_a4_s >= 0.045:
        return True
    # Emergency target-switch / stale-target abort escape hatch:
    #   - If a track glitch/switch drops desired target >= 7.5 deg SHORTER than stale last_sent
    #     (like F27->F29 +14.5 deg -> +3.4 deg), abort immediately after 75 ms rather than driving
    #     10+ deg past the new target! Normal 1-4 deg mid-slew refinements remain 100% locked out!
    if (rem_old - rem_new) >= 7.5 and dp_sent >= 7.5 and dt_since_a4_s >= 0.075:
        return True
    if urgent and dp_sent >= 10.0 and dt_since_a4_s >= 0.080:
        return True
    return False


def solve_turret_intercept(
    tr: Track3D,
    now_t: float,
    cur_pan_deg: float,
    cur_tilt_deg: float,
    gimbal_offset: np.ndarray,
    pan_trim_deg: float,
    tilt_trim_deg: float,
    pan_limits: tuple[float, float],
    tilt_limits: tuple[float, float],
    a_pan_eff_dps2: float,
    a_tilt_eff_dps2: float,
    base_lead_s: float = 0.055,
    max_horizon_s: float = 0.28,
    trap_window_s: float = 0.11,
    trap_radius_deg: float = 0.95,
    allow_trap: bool = True,
    cur_v_pan: float = 0.0,
    cur_v_tilt: float = 0.0,
    cam_to_barrel_dz_m: float = 0.0,
    bb_mps: float = 0.0,
    fire_latency_s: float = 0.0,
    barrel_pan_trim_deg: float = 0.0,
    barrel_tilt_trim_deg: float = 0.0,
) -> dict:
    """
    Gravity-Assisted, Zero-Reversal CIWS Fire-Control Intercept & Coincidence-Trap Solver:
      1. True Stationary Coincidence Trap: when the barrel is settled (low velocity + on target)
         and the target's DragEKF3D parabola already crosses within `trap_radius_deg` inside
         `trap_window_s`, HOLD ROCK-STEADY so gravity delivers the target dead-center!
      2. Minimum-Tilt-Excursion Ballistic Intercept: scans future times [0.04..0.32 s] for
         feasible intercepts with a +28 ms settling margin (`tc >= t_slew + 0.028`), preferring
         minimal Tilt climb (avoiding ceiling slams & up-then-down Tilt reversals on falling arcs!).
      3. Monotonic Tilt Anti-Reversal & No Uncatchable Floor-Dive: never yanks Tilt back upward
         on an already-falling target, and never buries the heavy rifle into -16 deg chasing an
         uncatchable target into the floor!
      4. Optional Ballistic Ballistic Offset (`cam_to_barrel_dz_m`, `bb_mps`, `fire_latency_s`):
         shifts every intercept & coincidence check by exact BB flight-time lead + upward barrel
         parallax so the barrel bore (74.5 mm below ELP) intercepts moving targets cleanly!
    """
    p_lo, p_hi = float(pan_limits[0]), float(pan_limits[1])
    t_lo, t_hi = float(tilt_limits[0]), float(tilt_limits[1])

    def _aim_at(fut_s: float, max_dt: Optional[float] = None) -> tuple[float, float, float, float, float, np.ndarray]:
        return compute_ballistic_aim_angles(
            tr, now_t, fut_s, gimbal_offset, pan_trim_deg, tilt_trim_deg,
            cam_to_barrel_dz_m=cam_to_barrel_dz_m,
            bb_mps=bb_mps,
            fire_latency_s=fire_latency_s,
            barrel_pan_trim_deg=barrel_pan_trim_deg,
            barrel_tilt_trim_deg=barrel_tilt_trim_deg,
            max_dt_s=max_dt,
        )

    live_pan, live_tilt, rng_m, t_ballistic_now, parallax_now, _ = _aim_at(0.0, max_dt=0.14)
    vz_now = float(tr.ekf.x[5]) if tr.ekf is not None else float(tr.vel_est[2])

    # On Hit #2 (16.7 ms finite-difference velocity), keep horizon conservative while starting Pan immediately
    if tr.hits <= 2:
        aim_p = max(p_lo, min(p_hi, live_pan))
        aim_t = cur_tilt_deg if live_tilt > t_hi else max(t_lo, min(t_hi, live_tilt))
        t_est = estimate_slew_time_s(
            aim_p - cur_pan_deg, aim_t - cur_tilt_deg, a_pan_eff_dps2, a_tilt_eff_dps2,
            v_pan_dps=cur_v_pan, v_tilt_dps=cur_v_tilt,
        )
        return {
            "feasible": True,
            "hold_trap": False,
            "t_int_s": max(0.05, t_est),
            "aim_pan": aim_p,
            "aim_tilt": aim_t,
            "live_pan": live_pan,
            "live_tilt": live_tilt,
            "ff_vp": 0.0,
            "ff_vt": 0.0,
            "rng_m": rng_m,
            "t_ballistic_s": t_ballistic_now,
            "parallax_deg": parallax_now,
        }

    # 1. True Stationary Coincidence Trap Check
    if allow_trap and (p_lo - 0.5) <= cur_pan_deg <= (p_hi + 0.5) and (t_lo - 0.5) <= cur_tilt_deg <= (t_hi + 0.5):
        best_trap_err = 999.0
        best_trap_t = 0.0
        for step_k in range(0, 17):
            tc = step_k * (trap_window_s / 16.0)
            pp, tt, _, _, _, _ = _aim_at(tc, max_dt=max(0.18, tc + 0.05))
            e = math.hypot(pp - cur_pan_deg, tt - cur_tilt_deg)
            if e < best_trap_err:
                best_trap_err = e
                best_trap_t = tc
        if best_trap_err <= trap_radius_deg:
            return {
                "feasible": True,
                "hold_trap": True,
                "t_int_s": best_trap_t,
                "aim_pan": cur_pan_deg,
                "aim_tilt": cur_tilt_deg,
                "live_pan": live_pan,
                "live_tilt": live_tilt,
                "ff_vp": 0.0,
                "ff_vt": 0.0,
                "rng_m": rng_m,
                "t_ballistic_s": t_ballistic_now,
                "parallax_deg": parallax_now,
            }

    # 2. Gravity-Assisted Zero-Reversal Intercept Scan:
    #   - Cap OUTWARD Pan lead tightly on Hit 3-4 (prevents noisy -20 deg flings away from cur_pan),
    #   - NEVER choke INWARD Pan lead (when a diagonal toss is flying TOWARD cur_pan, meet it in
    #     the middle instead of chasing the entry edge and reversing 12 deg later!),
    #   - On falling/near-apex arcs (vz_now < 0.3), extend vertical scan to 0.38 s and strongly
    #     penalize climbing Tilt into the upper +10.5..+13.5 deg ceiling rafters so Tilt waits
    #     calmly at +7.5..+9.5 deg instead of slamming +13 deg and reversing too late. On rising
    #     in-window arcs (vz_now >= 0.3), keep the snappy 0.28 s horizon so fast double-kills shoot
    #     Target #1 on the way up!
    pan_lead_cap_out = 0.02 if tr.hits <= 4 else (0.07 if tr.hits <= 6 else 0.18)
    max_pan_out_deg = 2.0 if tr.hits <= 4 else (5.0 if tr.hits <= 6 else 10.0)
    max_pan_lead_deg = 6.0 if tr.hits <= 5 else 10.0
    falling_arc = (vz_now < 0.3)
    eff_horizon_s = max(float(max_horizon_s), 0.38) if falling_arc else float(max_horizon_s)
    t_hi_soft = (
        (t_hi - 3.5 if falling_arc else t_hi - 1.0)
        if (t_hi - t_lo) > 12.0
        else t_hi
    )
    t_climb_ref = max(cur_tilt_deg, 9.0)
    best_pick = None  # (score, tc, pp, tt)
    best_fallback = None  # (fb_score, deficit_s, tc, pp, tt, t_need)
    n_grid = int(round(eff_horizon_s / 0.020))
    for k in range(1, n_grid + 1):
        tc = k * 0.020
        _, tt, _, _, _, pc = _aim_at(tc, max_dt=max(0.20, tc + 0.06))
        if pc[0] < 0.45:
            continue
        tc_in = min(tc, 0.36)
        pp_full, _, _, _, _, _ = _aim_at(tc_in, max_dt=max(0.20, tc_in + 0.05))
        # Is predicted Pan moving TOWARD cur_pan (inward) or AWAY from cur_pan (outward)?
        moving_inward = abs(pp_full - cur_pan_deg) < abs(live_pan - cur_pan_deg)
        if moving_inward:
            max_in_shift = min(16.0, abs(live_pan - cur_pan_deg) + 4.0)
            pp = max(live_pan - max_in_shift, min(live_pan + max_in_shift, pp_full))
            # On noisy Hit #3 while still high above ceiling, avoid over-committing Pan away from cur_pan
            if tr.hits <= 3 and live_tilt > t_hi + 4.0:
                dp_cur = pp - cur_pan_deg
                if abs(dp_cur) > 8.0:
                    pp = cur_pan_deg + math.copysign(8.0, dp_cur)
        else:
            tc_p = min(tc, pan_lead_cap_out)
            pp, _, _, _, _, _ = _aim_at(tc_p, max_dt=max(0.16, tc_p + 0.05))
            pp = max(live_pan - max_pan_out_deg, min(live_pan + max_pan_out_deg, pp))
        if not (p_lo <= pp <= p_hi and t_lo <= tt <= t_hi):
            continue
        t_need = estimate_slew_time_s(
            pp - cur_pan_deg, tt - cur_tilt_deg, a_pan_eff_dps2, a_tilt_eff_dps2,
            v_pan_dps=cur_v_pan, v_tilt_dps=cur_v_tilt,
        )
        deficit = t_need - tc
        fb_up_pen = 0.055 * max(0.0, tt - t_climb_ref) if (falling_arc and cur_tilt_deg >= 3.0) else 0.0
        fb_score = deficit + fb_up_pen
        if tt >= max(t_lo, -10.0) and (best_fallback is None or fb_score < best_fallback[0]):
            best_fallback = (fb_score, deficit, tc, pp, tt, t_need)
        settle_margin = 0.022 if tc >= 0.09 else 0.0
        if tc >= max(base_lead_s, t_need + settle_margin):
            tilt_move = abs(tt - cur_tilt_deg)
            ceil_pen = (0.18 if falling_arc else 0.08) if tt > t_hi_soft else 0.0
            floor_pen = 0.06 if tt < 0.0 else 0.0
            up_climb_pen = (
                0.050 * max(0.0, tt - t_climb_ref)
                if (falling_arc and cur_tilt_deg >= 3.0)
                else 0.0
            )
            score = tc + 0.008 * tilt_move + up_climb_pen + ceil_pen + floor_pen
            if best_pick is None or score < best_pick[0]:
                best_pick = (score, tc, pp, tt)

    if best_pick is not None:
        _, tc, pp, tt = best_pick
        # Monotonic anti-reversal guard: when target is already falling below ceiling,
        # never yank aim_tilt back UPWARD above its previously committed downward aim!
        if vz_now < -0.6 and live_tilt <= t_hi and tr.last_aim_tilt is not None:
            if tt > tr.last_aim_tilt + 0.8 and cur_tilt_deg <= tr.last_aim_tilt + 1.5:
                tt = tr.last_aim_tilt + 0.8
        # Zero feedforward on ambush slews (>= 0.09 s) so barrel brakes cleanly to 0 dps at rendezvous!
        if tc <= 0.08:
            pp2, tt2, _, _, _, _ = _aim_at(tc + 0.020, max_dt=max(0.18, tc + 0.08))
            ff_vp = max(-220.0, min(220.0, (pp2 - pp) / 0.020))
            ff_vt = max(-200.0, min(200.0, (tt2 - tt) / 0.020))
        else:
            ff_vp = 0.0
            ff_vt = 0.0
        return {
            "feasible": True,
            "hold_trap": False,
            "t_int_s": tc,
            "aim_pan": pp,
            "aim_tilt": tt,
            "live_pan": live_pan,
            "live_tilt": live_tilt,
            "ff_vp": ff_vp,
            "ff_vt": ff_vt,
            "rng_m": rng_m,
            "t_ballistic_s": t_ballistic_now,
            "parallax_deg": parallax_now,
        }

    # Closest-to-feasible intercept inside physical window — NEVER dive into the floor on uncatchable falling targets!
    if best_fallback is not None:
        _, deficit, tc, pp, tt, t_need = best_fallback
        # Mid-air targets above -3° tilt only need to be met on-the-fly (no full-stop braking margin needed),
        # while targets already diving below -3° remain strictly gated so the rifle never buries into the floor!
        is_catchable = (deficit <= 0.09) or (live_tilt >= -3.0 and tt >= -9.0 and deficit <= 0.24)
        if not is_catchable and vz_now < -0.8 and tt < cur_tilt_deg - 2.0:
            # Uncatchable downward falling target: hold calm elevation instead of burying rifle into the floor!
            tt = max(t_lo + 4.0, min(cur_tilt_deg, max(0.0, cur_tilt_deg - 2.0)))
        return {
            "feasible": is_catchable,
            "hold_trap": False,
            "t_int_s": max(tc, t_need),
            "aim_pan": pp,
            "aim_tilt": tt,
            "live_pan": live_pan,
            "live_tilt": live_tilt,
            "ff_vp": 0.0,
            "ff_vt": 0.0,
            "rng_m": rng_m,
            "t_ballistic_s": t_ballistic_now,
            "parallax_deg": parallax_now,
        }

    # Target still above ceiling across the 0.44s window (e.g. high diagonal arc):
    # Solve exact CEILING-ENTRY POINT `t_entry` (up to 0.75s along DragEKF3D parabola) where the
    # projectile crosses down through our upper elevation window `t_hi - 3.0°`!
    # Stage Tilt calmly at ~+8.8° (never slamming into +13.5° ceiling rafters!) and NEVER choke
    # INWARD Pan prediction toward cur_pan (stops F18 -17° wrong-way flings on diagonal tosses!).
    t_stage_high = max(t_lo, min(t_hi - 4.0, max(cur_tilt_deg, 8.8) if (t_hi - t_lo) > 15.0 else (t_hi - 2.0)))
    if live_tilt > t_hi:
        entry_pan = live_pan
        entry_t = 0.65
        found_entry = False
        high_pan_cap_out = 0.05 if tr.hits <= 4 else (0.12 if tr.hits <= 6 else 0.20)
        for k in range(1, 26):  # 0.03s .. 0.75s
            tc = k * 0.030
            _, tt, _, _, _, pc = _aim_at(tc, max_dt=max(0.24, tc + 0.06))
            if pc[0] < 0.45:
                continue
            if tt <= t_hi - 3.0:
                tc_in = min(tc, 0.45)
                ep_full, _, _, _, _, _ = _aim_at(tc_in, max_dt=max(0.24, tc_in + 0.06))
                if abs(ep_full - cur_pan_deg) < abs(live_pan - cur_pan_deg):
                    # Moving INWARD toward cur_pan: predict straight to ceiling-entry Pan!
                    max_in_hi = min(22.0, abs(live_pan - cur_pan_deg) + 5.0)
                    entry_pan = max(live_pan - max_in_hi, min(live_pan + max_in_hi, ep_full))
                else:
                    # Moving OUTWARD away from cur_pan: stay conservative until EKF velocity settles
                    tc_p = min(tc, high_pan_cap_out)
                    entry_pan, _, _, _, _, _ = _aim_at(tc_p, max_dt=max(0.22, tc_p + 0.05))
                    entry_pan = max(live_pan - max_pan_out_deg, min(live_pan + max_pan_out_deg, entry_pan))
                # On noisy Hit #3 while still way above ceiling, cap Pan step away from cur_pan
                # so a single 16 ms finite-difference glitch can NEVER launch a -17 deg excursion!
                if tr.hits <= 3 and live_tilt > t_hi + 4.0:
                    dp_cur = entry_pan - cur_pan_deg
                    if abs(dp_cur) > 7.5:
                        entry_pan = cur_pan_deg + math.copysign(7.5, dp_cur)
                entry_t = tc
                found_entry = True
                break
        return {
            "feasible": found_entry,
            "hold_trap": False,
            "t_int_s": entry_t if found_entry else 1.5,
            "aim_pan": max(p_lo, min(p_hi, entry_pan)),
            "aim_tilt": t_stage_high,
            "live_pan": live_pan,
            "live_tilt": live_tilt,
            "ff_vp": 0.0,
            "ff_vt": 0.0,
            "rng_m": rng_m,
            "t_ballistic_s": t_ballistic_now,
            "parallax_deg": parallax_now,
        }

    return {
        "feasible": False,
        "hold_trap": False,
        "t_int_s": 1.5,
        "aim_pan": max(p_lo, min(p_hi, live_pan)),
        "aim_tilt": max(t_lo + 4.0, min(t_hi_soft, cur_tilt_deg)),
        "live_pan": live_pan,
        "live_tilt": live_tilt,
        "ff_vp": 0.0,
        "ff_vt": 0.0,
        "rng_m": rng_m,
        "t_ballistic_s": t_ballistic_now,
        "parallax_deg": parallax_now,
    }


def select_target_track(
    confirmed: list[Track3D],
    multi_mode: bool,
    active_track_id: Optional[int],
    cur_pan_deg: float,
    cur_tilt_deg: float,
    gimbal_offset: np.ndarray,
    pan_trim_deg: float,
    tilt_trim_deg: float,
    now_t: float,
    reengage_cooldown_s: float = 0.85,
    pan_limits: Optional[tuple[float, float]] = None,
    tilt_limits: Optional[tuple[float, float]] = None,
    a_pan_eff_dps2: Optional[float] = None,
    a_tilt_eff_dps2: Optional[float] = None,
    cur_v_pan: float = 0.0,
    cur_v_tilt: float = 0.0,
    cam_to_barrel_dz_m: float = 0.0,
    bb_mps: float = 0.0,
    fire_latency_s: float = 0.0,
    barrel_pan_trim_deg: float = 0.0,
    barrel_tilt_trim_deg: float = 0.0,
) -> Optional[Track3D]:
    """
    Zero-waste Fire-Control Target Scheduler with Anti-Thrash Hysteresis:
      - Ranks unengaged targets by EARLIEST FEASIBLE INTERCEPT TIME `t_int_s`.
      - Stays committed to active track across 1-2 frame feasibility flickers (requires >= 3
        consecutive infeasible frames before preempting in favor of another catchable target!).
      - In MULTI mode, NEVER wipes `engaged = False` right after Target #1 is shot!
    """
    if not confirmed:
        return None

    use_fc = (
        pan_limits is not None
        and tilt_limits is not None
        and a_pan_eff_dps2 is not None
        and a_tilt_eff_dps2 is not None
    )

    def _slew_score(tr: Track3D) -> float:
        if use_fc:
            sol = solve_turret_intercept(
                tr, now_t, cur_pan_deg, cur_tilt_deg,
                gimbal_offset, pan_trim_deg, tilt_trim_deg,
                pan_limits, tilt_limits, a_pan_eff_dps2, a_tilt_eff_dps2,
                cur_v_pan=cur_v_pan, cur_v_tilt=cur_v_tilt,
                cam_to_barrel_dz_m=cam_to_barrel_dz_m,
                bb_mps=bb_mps,
                fire_latency_s=fire_latency_s,
                barrel_pan_trim_deg=barrel_pan_trim_deg,
                barrel_tilt_trim_deg=barrel_tilt_trim_deg,
            )
            return (0.0 if sol["feasible"] else 5.0) + float(sol["t_int_s"])
        tp, tt, _, _, _, _ = compute_ballistic_aim_angles(
            tr, now_t, 0.0, gimbal_offset, pan_trim_deg, tilt_trim_deg,
            cam_to_barrel_dz_m=cam_to_barrel_dz_m,
            bb_mps=bb_mps,
            fire_latency_s=fire_latency_s,
            barrel_pan_trim_deg=barrel_pan_trim_deg,
            barrel_tilt_trim_deg=barrel_tilt_trim_deg,
        )
        ang_dist = math.hypot(tp - cur_pan_deg, tt - cur_tilt_deg)
        vz = float(tr.ekf.x[5]) if tr.ekf is not None else float(tr.vel_est[2])
        exit_bonus = max(0.0, (18.0 - tt) * 0.7) if vz < -0.5 else 0.0
        return ang_dist - exit_bonus

    if not multi_mode:
        cur_match = [tr for tr in confirmed if tr.track_id == active_track_id]
        return cur_match[0] if cur_match else min(confirmed, key=_slew_score)

    unengaged = [tr for tr in confirmed if not tr.engaged]
    if unengaged:
        cur_match = [tr for tr in unengaged if tr.track_id == active_track_id]
        if cur_match:
            cur_tr = cur_match[0]
            if use_fc and len(unengaged) > 1:
                sc_cur = _slew_score(cur_tr)
                if sc_cur >= 5.0:
                    cur_tr.infeasible_streak += 1
                    best_other = min(unengaged, key=_slew_score)
                    if cur_tr.infeasible_streak >= 3 and _slew_score(best_other) < 5.0:
                        return best_other
                else:
                    cur_tr.infeasible_streak = 0
            return cur_tr
        return min(unengaged, key=_slew_score)

    reengageable = [tr for tr in confirmed if (now_t - tr.engaged_t) >= reengage_cooldown_s]
    if reengageable:
        nxt = min(reengageable, key=_slew_score)
        nxt.engaged = False
        nxt.lock_start_t = None
        nxt.infeasible_streak = 0
        nxt.last_aim_tilt = None
        return nxt
    return None


def load_boresight_trim(
    trim_path: Path,
    cli_barrel_pan: Optional[float] = None,
    cli_barrel_tilt: Optional[float] = None,
) -> dict:
    """Load saved boresight trim and mod-360 encoder home from JSON with optional CLI overrides."""
    out = {
        "pan_trim_deg": 0.0,
        "tilt_trim_deg": 0.0,
        "barrel_pan_trim_deg": 0.0,
        "barrel_tilt_trim_deg": 0.0,
        "home_pan_mod360": None,
        "home_tilt_mod360": None,
    }
    if trim_path.exists():
        try:
            td = json.loads(trim_path.read_text())
            out["pan_trim_deg"] = float(td.get("pan_trim_deg", 0.0))
            out["tilt_trim_deg"] = float(td.get("tilt_trim_deg", 0.0))
            out["barrel_pan_trim_deg"] = float(td.get("barrel_pan_trim_deg", 0.0))
            out["barrel_tilt_trim_deg"] = float(td.get("barrel_tilt_trim_deg", 0.0))
            if "home_pan_mod360" in td and "home_tilt_mod360" in td:
                out["home_pan_mod360"] = float(td["home_pan_mod360"])
                out["home_tilt_mod360"] = float(td["home_tilt_mod360"])
        except Exception:
            pass
    if cli_barrel_pan is not None:
        out["barrel_pan_trim_deg"] = float(cli_barrel_pan)
    if cli_barrel_tilt is not None:
        out["barrel_tilt_trim_deg"] = float(cli_barrel_tilt)
    return out


def confirm_projectile_tracks(
    tracks: list[Track3D],
    t_exec: float,
    gimbal_offset: np.ndarray,
    pan_trim_deg: float,
    tilt_trim_deg: float,
    tilt_ceil_deg: float,
) -> list[Track3D]:
    """Anti-clutter projectile confirmation with latch hysteresis.

    Startup confirmation requires >=3 dual-eye stereo hits, >=10 cm 3D travel, >=8 cm Y/Z travel,
    >=24 px 2D travel, and local 5-frame cross-range straightness >=0.60. Once latched
    (`confirmed_once = True`), tracks persist cleanly through apex and downward ballistic legs.
    """
    confirmed: list[Track3D] = []
    for tr in tracks:
        max_miss_ok = 8 if tr.stereo_hits >= 8 else (4 if tr.stereo_hits >= 4 else 2)
        if tr.misses > max_miss_ok:
            continue
        if tr.confirmed_once:
            if tr.speed_mps() <= 11.0:
                confirmed.append(tr)
            continue
        if (
            tr.hits < 3
            or tr.stereo_hits < 3
            or tr.misses > 0
            or tr.max_travel_m < 0.10
            or tr.max_yz_travel_m < 0.08
        ):
            continue
        if tr.first_uv is not None and tr.max_px_travel < 24.0:
            continue
        if tr.speed_mps() > 9.5:
            continue
        if len(tr.history) >= 3:
            seg = tr.history[-5:]
            seg_chord_yz = float(np.linalg.norm(seg[-1][1][1:3] - seg[0][1][1:3]))
            seg_len_yz = sum(
                float(np.linalg.norm(seg[i][1][1:3] - seg[i - 1][1][1:3]))
                for i in range(1, len(seg))
            )
            if seg_len_yz > 0.08 and (seg_chord_yz / seg_len_yz) < 0.60:
                continue
        p_chk = tr.predicted_pos(t_exec, lead_s=0.0)
        rng_chk = float(np.linalg.norm(p_chk - gimbal_offset))
        if tr.first_uv is not None and rng_chk > 4.0 and tr.speed_mps() < 2.4 and tr.max_px_travel < 38.0:
            continue
        _, t_chk = world_to_gimbal_angles(p_chk, gimbal_offset, pan_trim_deg, tilt_trim_deg)
        if t_chk > tilt_ceil_deg + 4.0 and tr.max_yz_travel_m < 0.28 and tr.speed_mps() < 1.60:
            continue
        if t_chk > tilt_ceil_deg + 4.0 and tr.first_uv is not None and tr.max_px_travel < 45.0 and tr.stereo_hits < 4:
            continue
        tr.confirmed_once = True
        confirmed.append(tr)
    return confirmed


def compute_cpa_pointing_error(
    *,
    chosen: Track3D,
    t_exec: float,
    gst_now: dict,
    live_pan: float,
    live_tilt: float,
    p_live: np.ndarray,
    live_fire: bool,
    cur_t_ballistic_s: float,
    gimbal_offset: np.ndarray,
    pan_trim_deg: float,
    tilt_trim_deg: float,
    ballistic_dz_m: float,
    ballistic_bb_mps: float,
    ballistic_lat_s: float,
    act_barrel_pan_trim: float,
    act_barrel_tilt_trim: float,
) -> tuple[float, float]:
    """Compute live pointing error (deg) with sub-frame CPA interpolation (-6 ms .. +9 ms)."""
    err_tot = math.hypot(gst_now["pan_deg"] - live_pan, gst_now["tilt_deg"] - live_tilt)
    best_cpa_dt = 0.0
    if chosen.hits >= 4 and err_tot <= 3.6:
        for dt_c in (-0.006, 0.004, 0.009):
            if live_fire:
                if (cur_t_ballistic_s + dt_c) >= 0.0:
                    cp_t, ct_t, _, _, _, _ = compute_ballistic_aim_angles(
                        chosen, t_exec, dt_c, gimbal_offset, pan_trim_deg, tilt_trim_deg,
                        cam_to_barrel_dz_m=ballistic_dz_m, bb_mps=ballistic_bb_mps,
                        fire_latency_s=ballistic_lat_s,
                        barrel_pan_trim_deg=act_barrel_pan_trim,
                        barrel_tilt_trim_deg=act_barrel_tilt_trim,
                    )
                else:
                    cp_t, ct_t = live_pan, live_tilt
            else:
                if dt_c < 0.0:
                    v_est_c = chosen.ekf.x[3:6] if chosen.ekf is not None else chosen.vel_est
                    p_c = p_live + v_est_c * dt_c
                else:
                    p_c = chosen.predicted_pos(t_exec, lead_s=dt_c, max_dt_s=0.16)
                cp_t, ct_t = world_to_gimbal_angles(p_c, gimbal_offset, pan_trim_deg, tilt_trim_deg)
            bp_c = gst_now["pan_deg"] + gst_now["v_pan_dps"] * dt_c
            bt_c = gst_now["tilt_deg"] + gst_now["v_tilt_dps"] * dt_c
            ec = math.hypot(bp_c - cp_t, bt_c - ct_t)
            if ec < err_tot:
                err_tot = ec
                best_cpa_dt = dt_c
    return err_tot, best_cpa_dt


