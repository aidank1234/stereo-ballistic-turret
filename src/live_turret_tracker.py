#!/usr/bin/env python3
"""
Live Hardware-Synced 3-Camera Stereo Optical Tracker + Dual RMD-X6 Gimbal Controller.

Pipeline:
  1. Left & Right Arducam OV9281 (60 Hz Pico W hardware-synced) -> background subtraction
     -> multi-blob detection -> 1-to-1 epipolar 3D triangulation.
  2. Multi-target 3D track manager (`src/stereo_tracker/tracking.py`) with per-track
     DragEKF3D state estimator & velocity prediction.
  3. Parallax- and latency-compensated Pan/Tilt aim solver (`src/turret_control/fire_control.py`).
  4. Dedicated 55 Hz bounded 0xA4 CAN position controller (`src/turret_control/gimbal_thread.py`)
     with softened asymmetric ramps, hardware CAN-loss timeout (0xB3), and 2-stage soft-park.
  5. Live telemetry HUD & hands-free 8x slow-motion volley recorder (`src/turret_control/hud.py`).

Controls inside live window:
  SPACE   : ARM / SOFT-PARK / DISARM gimbal motors (starts DISARMED unless --arm)
  e       : Immediate 0x80 Motor OFF + Relay STOP
  h / z   : Set True Horizon (disarmed) / Return to Standby Ready
  - / +   : Lower / Raise motion detection threshold live
  m / c   : Toggle SINGLE/MULTI targeting / ANY-OBJECT vs SMALL-BALL filter
  t / b   : Toggle Pico W Hardware Trigger / Reset background & tracks
  i/k/j/l : Fine-trim boresight Tilt (+/-0.5°) & Pan (+/-0.5°); [s] saves trim
  f / [/] : Mute relay / Adjust pulse width ms (in --live-fire mode)
  p / r   : Open latest 8x slow-mo replay / Start-Stop continuous HUD recording
  q / ESC : Soft-park, Relay STOP & Quit
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.boresight_camera import ElpReader
from src.stereo_sync_capture import (
    SyncedStereoCapture,
    configure_b0332_trigger,
    find_arducam_uvc_indices,
    list_uvc_devices,
    open_pico_serial,
    send_pico_cmd,
    set_uvc_control,
)
from src.stereo_tracker.stereo import StabilizedTemporalDetector, Target3D
from src.stereo_tracker.tracking import (  # noqa: F401
    MultiTargetTracker3D,
    SpatialClutterMap,
    Track3D,
    compute_eye_contrast_match,
)
from src.turret_control.fire_control import (  # noqa: F401
    PicoInterlockLink,
    compute_ballistic_aim_angles,
    compute_cpa_pointing_error,
    confirm_projectile_tracks,
    estimate_slew_time_s,
    load_boresight_trim,
    load_gimbal_limits,
    load_rectifier,
    nearest_home_from_mod360,
    rmd_x6_should_send_a4,
    select_target_track,
    should_trigger_solenoid,
    solve_turret_intercept,
    world_to_gimbal_angles,
)
from src.turret_control.gimbal_thread import (  # noqa: F401
    AutoVolleyClipper,
    SilkyGimbalThread,
)
from src.turret_control.hud import (  # noqa: F401
    SlowMoReplayRecorder,
    brighten_elp,
    draw_elp_reticle,
    render_live_dashboard,
    render_stereo_mini,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the live stereo turret tracker."""
    ap = argparse.ArgumentParser(description="Live 3-Camera Stereo Optical Tracker + Dual RMD-X6 Gimbal")
    ap.add_argument("--left", type=int, default=0, help="Left OV9281 OpenCV index (default 0)")
    ap.add_argument("--right", type=int, default=1, help="Right OV9281 OpenCV index (default 1)")
    ap.add_argument("--elp", type=int, default=2, help="ELP AR0234 boresight OpenCV index (-1 to disable)")
    ap.add_argument("--calib", type=Path, default=ROOT / "outputs" / "stereo_calibration.json")
    ap.add_argument("--trigger", action="store_true", help="Enable Pico W hardware trigger on startup")
    ap.add_argument("--hz", type=int, default=60, help="Pico W trigger Hz (default 60 = locks to US 60Hz AC lights)")
    ap.add_argument("--exp", type=int, default=12, help="Manual OV9281 exposure (default 12)")
    ap.add_argument("--thresh", type=int, default=7, help="Stabilized 3-frame motion diff threshold (default 7)")
    ap.add_argument("--min-area", type=float, default=20.0, help="Min blob area px (default 20)")
    ap.add_argument("--max-range", type=float, default=8.0, help="Hard 3D stereo max-range depth fence in m")
    ap.add_argument("--standby-tilt", type=float, default=None, help="Standby elevation deg (auto-clamped if omitted)")
    ap.add_argument("--pan-sign", type=float, default=1.0, help="+1 if motor + turns LEFT, -1 if RIGHT")
    ap.add_argument("--tilt-sign", type=float, default=1.0, help="+1 if motor + pitches UP, -1 if DOWN")
    ap.add_argument("--gimbal-dz", type=float, default=None, help="Gimbal optical axis height above stereo bar in m")
    ap.add_argument("--lead-ms", type=float, default=None, help="Predictive mechanical lead in ms (auto: 105 rifle / 68 bare)")
    ap.add_argument("--accel-pan", type=int, default=None, help="Override Pan 0x43 rotor accel")
    ap.add_argument("--accel-tilt", type=int, default=None, help="Override Tilt 0x43 rotor accel")
    ap.add_argument("--dec-pan", type=int, default=None, help="Override Pan 0x43 rotor decel")
    ap.add_argument("--dec-tilt", type=int, default=None, help="Override Tilt 0x43 rotor decel")
    ap.add_argument("--fire-err", type=float, default=None, help="Max live angular error (deg) required for lock/actuation")
    ap.add_argument("--elp-lag-ms", type=float, default=36.0, help="ELP USB video lag offset (ms) for time-aligned replays")
    ap.add_argument("--garage-elp", action="store_true", help="Tone down ELP gain/brightness for bright garage lighting")
    ap.add_argument("--elp-gain", type=int, default=None, help="Override ELP UVC gain")
    ap.add_argument("--elp-bright", type=int, default=None, help="Override ELP UVC brightness")
    ap.add_argument("--live-fire", action="store_true", help="Enable ballistic offset (parallax + lead) & foot-pedal-gated relay")
    ap.add_argument("--bb-mps", type=float, default=88.0, help="Projectile speed in m/s for ballistic lead")
    ap.add_argument("--fire-latency-ms", type=float, default=74.0, help="Measured USB + Pico + relay + solenoid actuation lag in ms")
    ap.add_argument("--pulse-ms", type=int, default=45, help="Relay closure pulse duration in ms (capped 20..220 ms)")
    ap.add_argument("--barrel-pan-trim", type=float, default=None, help="Static barrel-vs-ELP pan offset in deg")
    ap.add_argument("--barrel-tilt-trim", type=float, default=None, help="Static barrel-vs-ELP tilt offset in deg")
    ap.add_argument("--multi", action="store_true", help="Start directly in MULTI-TARGET SEQUENTIAL SNAP mode")
    ap.add_argument("--arm", action="store_true", help="Arm motors immediately on startup")
    ap.add_argument("--no-motors", action="store_true", help="Vision-only mode (do not open CAN)")
    return ap


def open_elp_boresight(
    elp_idx: int,
    *,
    garage_elp: bool = False,
    elp_gain: Optional[int] = None,
    elp_bright: Optional[int] = None,
) -> Optional[ElpReader]:
    """Open and configure the optional ELP AR0234 top-rail color boresight camera."""
    if elp_idx < 0:
        return None
    try:
        elp = ElpReader(elp_idx, 1280, 720, 60).start()
        time.sleep(0.15)
        blc = 40 if garage_elp else 140
        gain = int(elp_gain) if elp_gain is not None else (130 if garage_elp else 255)
        gamma = 120 if garage_elp else 180
        bright = int(elp_bright) if elp_bright is not None else (112 if garage_elp else 145)
        contrast = 64 if garage_elp else 68
        for udev in list_uvc_devices():
            if "global shutter" in udev["name"].lower() or udev["vid"].lower() == "32e4":
                uid = udev["uvc_index"]
                set_uvc_control(uid, "auto-exposure-mode", "8")
                set_uvc_control(uid, "auto-exposure-priority", "0")
                set_uvc_control(uid, "backlight-compensation", str(blc))
                set_uvc_control(uid, "gain", str(gain))
                set_uvc_control(uid, "gamma", str(gamma))
                set_uvc_control(uid, "brightness", str(bright))
                set_uvc_control(uid, "contrast", str(contrast))
                set_uvc_control(uid, "sharpness", "4")
        print(
            f"ELP AR0234 boresight camera opened on idx {elp_idx} "
            f"(60 FPS AE, {'GARAGE' if garage_elp else 'INDOOR'}: BLC={blc}, gain={gain}, bright={bright})"
        )
        return elp
    except Exception as e:
        print(f"Note: ELP camera idx {elp_idx} unavailable: {e}")
        return None


class TurretSession:
    """Interactive closed-loop stereo vision, gimbal tracking, HUD, and live-fire session."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cfg, self.maps_l, self.maps_r = load_rectifier(args.calib)
        self.uvc_targets = find_arducam_uvc_indices()
        self.pico = open_pico_serial()
        self.pico_link = PicoInterlockLink(self.pico, poll_interval_s=0.12)
        self.pico_link.send_stop()
        self.trigger_on = False

        self.stereo = SyncedStereoCapture(args.left, args.right, max_skew_ms=10.5).start()
        if args.trigger:
            if self.pico is not None:
                print("Pico W:", send_pico_cmd(self.pico, f"RATE,{args.hz}"))
            configure_b0332_trigger(self.uvc_targets, True, args.exp)
            self.trigger_on = True

        self.elp = open_elp_boresight(
            args.elp, garage_elp=args.garage_elp, elp_gain=args.elp_gain, elp_bright=args.elp_bright,
        )

        self.trim_path = ROOT / "outputs" / "boresight_trim.json"
        trims = load_boresight_trim(self.trim_path, args.barrel_pan_trim, args.barrel_tilt_trim)
        self.pan_trim_deg = trims["pan_trim_deg"]
        self.tilt_trim_deg = trims["tilt_trim_deg"]
        self.barrel_pan_trim_deg = trims["barrel_pan_trim_deg"]
        self.barrel_tilt_trim_deg = trims["barrel_tilt_trim_deg"]

        self.lim = load_gimbal_limits()
        if args.standby_tilt is None:
            self.standby_tilt = float(self.lim["standby_tilt_deg"])
        else:
            self.standby_tilt = max(self.lim["tilt_limits"][0], min(self.lim["tilt_limits"][1], float(args.standby_tilt)))
        gimbal_dz = float(self.lim["gimbal_dz_m"]) if args.gimbal_dz is None else float(args.gimbal_dz)
        saved_hp = trims["home_pan_mod360"] if trims["home_pan_mod360"] is not None else self.lim["home_pan_mod360"]
        saved_ht = trims["home_tilt_mod360"] if trims["home_tilt_mod360"] is not None else self.lim["home_tilt_mod360"]

        self.is_rifle = bool(self.lim["is_rifle"])
        self.lead_ms = float(args.lead_ms) if args.lead_ms is not None else (105.0 if self.is_rifle else 68.0)
        self.fire_err = float(args.fire_err) if args.fire_err is not None else (1.6 if self.is_rifle else 2.0)
        self.acc_pan = int(args.accel_pan) if args.accel_pan is not None else (3000 if self.is_rifle else 16000)
        self.acc_tilt = int(args.accel_tilt) if args.accel_tilt is not None else (2200 if self.is_rifle else 16000)
        self.dec_pan = int(args.dec_pan) if args.dec_pan is not None else (3800 if self.is_rifle else self.acc_pan)
        self.dec_tilt = int(args.dec_tilt) if args.dec_tilt is not None else (2600 if self.is_rifle else self.acc_tilt)

        self.gimbal = SilkyGimbalThread(
            pan_sign=args.pan_sign,
            tilt_sign=args.tilt_sign,
            pan_limits=self.lim["pan_limits"],
            tilt_limits=self.lim["tilt_limits"],
            max_spd_pan=230.0 if self.is_rifle else 520.0,
            max_spd_tilt=180.0 if self.is_rifle else 480.0,
            gentle_spd_dps=35.0 if self.is_rifle else 160.0,
            onboard_accel_dps2=min(self.acc_pan, self.acc_tilt),
            onboard_accel_pan=self.acc_pan,
            onboard_accel_tilt=self.acc_tilt,
            onboard_dec_pan=self.dec_pan,
            onboard_dec_tilt=self.dec_tilt,
            slew_pos_kp=0.85 if self.is_rifle else 1.25,
            hold_pos_kp=0.45,
            spd_kp=0.045 if self.is_rifle else 0.030,
            kd_gain=0.08 if self.is_rifle else 0.04,
        )
        if not args.no_motors:
            if self.gimbal.connect(saved_home_pan_mod360=saved_hp, saved_home_tilt_mod360=saved_ht):
                self.gimbal.start()
                if args.arm:
                    self.gimbal.set_armed(True, standby_tilt_deg=self.standby_tilt)

        self.det_l = StabilizedTemporalDetector(diff_thresh=args.thresh, min_area_px=args.min_area, max_area_px=65000.0, lag1=3, lag2=7)
        self.det_r = StabilizedTemporalDetector(diff_thresh=args.thresh, min_area_px=args.min_area, max_area_px=65000.0, lag1=3, lag2=7)
        self.clutter_l = SpatialClutterMap(self.cfg.width_px, self.cfg.height_px, cell_px=24, window_s=12.0, suppress_hits=4, cooldown_s=25.0, min_repeat_gap_s=0.15, max_clutter_area_px=1200.0)
        self.clutter_r = SpatialClutterMap(self.cfg.width_px, self.cfg.height_px, cell_px=24, window_s=12.0, suppress_hits=4, cooldown_s=25.0, min_repeat_gap_s=0.15, max_clutter_area_px=1200.0)
        self.tracker = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)

        self.gimbal_offset = np.array([0.0, 0.0, gimbal_dz], dtype=float)
        self.live_fire = bool(args.live_fire)
        self.solenoid_muted = False
        self.pulse_ms = max(20, min(220, int(args.pulse_ms)))
        self.ballistic_dz_m = float(self.lim["cam_to_barrel_dz_m"]) if self.live_fire else 0.0
        self.ballistic_bb_mps = max(10.0, float(args.bb_mps)) if self.live_fire else 0.0
        self.ballistic_lat_s = max(0.0, float(args.fire_latency_ms) / 1000.0) if self.live_fire else 0.0
        self.act_barrel_pan_trim = self.barrel_pan_trim_deg if self.live_fire else 0.0
        self.act_barrel_tilt_trim = self.barrel_tilt_trim_deg if self.live_fire else 0.0

        self.multi_mode = bool(args.multi)
        self.small_ball_only = False
        self.active_track_id: Optional[int] = None
        self.multi_returned_standby = True
        self.last_track_seen_t = 0.0
        self.recording = False
        self.csv_file = None
        self.csv_writer = None
        self.vid_writer = None

        self.last_draw = 0.0
        self.last_gl: Optional[np.ndarray] = None
        self.last_gr: Optional[np.ndarray] = None
        self.last_bl_l: list = []
        self.last_bl_r: list = []
        self.last_tgts: list[Target3D] = []
        self.last_tracks: list[Track3D] = []
        self.last_skew = 0.0
        self.eye_gain_l: tuple[float, float] = (1.0, 0.0)
        self.eye_gain_r: tuple[float, float] = (1.0, 0.0)
        self.eye_gain_locked = False
        self.eye_warmup_frames = 0
        self.last_aim: Optional[tuple[float, float, float]] = None
        self.last_live_aim: Optional[tuple[float, float]] = None
        self.last_parallax_deg = 0.0
        self.last_ballistic_ms = 0.0
        self.hold_home_until = 0.0
        self.fire_dwell_until = 0.0
        self.fire_dwell_track_id: Optional[int] = None
        self.pending_handoff_track_id: Optional[int] = None
        self.last_global_fire_t = -1e9
        self.deadman_held = False
        self.deadman_age_s = 1e9

        self.elp_lag_s = max(0.0, float(args.elp_lag_ms) / 1000.0)
        self.replay = SlowMoReplayRecorder(ROOT / "outputs" / "recordings", elp_lag_s=self.elp_lag_s)
        self.virtual_shots = 0
        self.live_pulses = 0
        self.last_lock_ms: Optional[float] = None
        self.last_shot_err: Optional[float] = None
        self.fire_flash_until = 0.0
        self.last_fire_was_live = False
        self.pending_shots: list[tuple[float, Path, str, str, str, float, bool]] = []

    def _effective_accel(self) -> tuple[Optional[float], Optional[float]]:
        if not self.is_rifle:
            return None, None
        ap_a, ap_d = self.acc_pan / 6.0, self.dec_pan / 6.0
        at_a, at_d = self.acc_tilt / 6.0, self.dec_tilt / 6.0
        return (2.0 * ap_a * ap_d) / (ap_a + ap_d), (2.0 * at_a * at_d) / (at_a + at_d)

    def _flush_pending_shots(self, now_t: float) -> None:
        if not self.pending_shots or self.elp is None:
            return
        still_waiting = []
        for item in self.pending_shots:
            save_at_t, spath, top_txt, bot_txt, log_txt, p_deg_s, is_live_s = item
            if now_t >= save_at_t:
                ef_shot, _ = self.elp.latest()
                if ef_shot is not None:
                    shot_img = draw_elp_reticle(
                        cv2.resize(ef_shot, (960, 540)),
                        locked=True, fired=True, has_aim=True,
                        info_top=top_txt, info_bot=bot_txt,
                        parallax_deg=p_deg_s, is_live_pulse=is_live_s,
                    )
                    cv2.imwrite(str(spath), shot_img)
                    print(log_txt)
            else:
                still_waiting.append(item)
        self.pending_shots[:] = still_waiting

    def _preprocess_stereo_pair(self, fl: np.ndarray, fr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY) if fl.ndim == 3 else fl
        gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        if self.maps_l is not None and self.maps_r is not None:
            gl = cv2.remap(gl, self.maps_l[0], self.maps_l[1], cv2.INTER_LINEAR)
            gr = cv2.remap(gr, self.maps_r[0], self.maps_r[1], cv2.INTER_LINEAR)
        if not self.eye_gain_locked:
            self.eye_warmup_frames += 1
            if self.eye_warmup_frames >= 8:
                self.eye_gain_l, self.eye_gain_r = compute_eye_contrast_match(gl, gr, max_gain=1.6)
                self.eye_gain_locked = True
                if self.eye_gain_l[0] > 1.05 or self.eye_gain_r[0] > 1.05:
                    self.det_l.reset_background()
                    self.det_r.reset_background()
        if self.eye_gain_l[0] != 1.0:
            gl = cv2.convertScaleAbs(gl, alpha=self.eye_gain_l[0], beta=self.eye_gain_l[1])
        if self.eye_gain_r[0] != 1.0:
            gr = cv2.convertScaleAbs(gr, alpha=self.eye_gain_r[0], beta=self.eye_gain_r[1])
        return gl, gr

    def _complete_deferred_handoff(self, t_exec: float, confirmed: list[Track3D]) -> None:
        if self.pending_handoff_track_id is None or t_exec < self.fire_dwell_until:
            return
        done_tr = next((t_i for t_i in self.tracker.tracks if t_i.track_id == self.pending_handoff_track_id), None)
        if done_tr is not None:
            done_tr.engaged = True
            done_tr.engaged_t = t_exec
            dp_done, dt_done, _, _, _, _ = compute_ballistic_aim_angles(
                done_tr, t_exec, 0.0, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                fire_latency_s=self.ballistic_lat_s,
                barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
            )
            for tr_dup in confirmed:
                if tr_dup.track_id == done_tr.track_id or tr_dup.engaged:
                    continue
                dp_dup, dt_dup, _, _, _, _ = compute_ballistic_aim_angles(
                    tr_dup, t_exec, 0.0, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                    cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                    fire_latency_s=self.ballistic_lat_s,
                    barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
                )
                if math.hypot(dp_dup - dp_done, dt_dup - dt_done) < 3.0:
                    tr_dup.engaged = True
                    tr_dup.engaged_t = t_exec
        if self.active_track_id == self.pending_handoff_track_id:
            self.active_track_id = None
        self.pending_handoff_track_id = None

    def _engage_target(
        self,
        chosen: Track3D,
        confirmed: list[Track3D],
        t_exec: float,
        skew_ms: float,
        gl: np.ndarray,
        bl_l: list,
        tgts: list[Target3D],
        gst_sel: dict,
        in_fire_dwell: bool,
        prev_active_id: Optional[int],
        a_pan_eff: Optional[float],
        a_tilt_eff: Optional[float],
    ) -> None:
        switched_target = (chosen.track_id != prev_active_id)
        if switched_target and not in_fire_dwell:
            self.fire_flash_until = 0.0
        self.active_track_id = chosen.track_id
        self.multi_returned_standby = False
        self.last_track_seen_t = t_exec
        full_lead_s = self.lead_ms / 1000.0
        hold_trap = False
        sol_feasible = True

        if self.is_rifle:
            settled_near_tgt = (
                abs(gst_sel["v_pan_dps"]) <= 18.0
                and abs(gst_sel["v_tilt_dps"]) <= 18.0
                and abs(gst_sel["tgt_pan"] - gst_sel["pan_deg"]) <= 1.2
                and abs(gst_sel["tgt_tilt"] - gst_sel["tilt_deg"]) <= 1.2
            )
            sol = solve_turret_intercept(
                chosen, t_exec, gst_sel["pan_deg"], gst_sel["tilt_deg"],
                self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                self.lim["pan_limits"], self.lim["tilt_limits"],
                float(a_pan_eff), float(a_tilt_eff),
                base_lead_s=0.055, allow_trap=settled_near_tgt,
                cur_v_pan=gst_sel["v_pan_dps"], cur_v_tilt=gst_sel["v_tilt_dps"],
                cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                fire_latency_s=self.ballistic_lat_s,
                barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
            )
            pan_deg, tilt_deg = sol["aim_pan"], sol["aim_tilt"]
            live_pan, live_tilt = sol["live_pan"], sol["live_tilt"]
            ff_vp, ff_vt = sol["ff_vp"], sol["ff_vt"]
            rng_m = sol["rng_m"]
            cur_parallax_deg = float(sol.get("parallax_deg", 0.0))
            cur_t_ballistic_s = float(sol.get("t_ballistic_s", 0.0))
            hold_trap = bool(sol["hold_trap"])
            sol_feasible = bool(sol["feasible"])
            if sol_feasible and not hold_trap and live_tilt <= float(self.lim["tilt_limits"][1]):
                chosen.last_aim_tilt = tilt_deg
            p_live = chosen.predicted_pos(t_exec, lead_s=0.0)
            first_ekf_intercept = (chosen.hits == 4)
        else:
            eff_lead_s = full_lead_s * 0.45 if chosen.hits <= 2 else full_lead_s
            p_live = chosen.predicted_pos(t_exec, lead_s=0.0)
            pan_deg, tilt_deg, rng_m, cur_t_ballistic_s, cur_parallax_deg, _ = compute_ballistic_aim_angles(
                chosen, t_exec, eff_lead_s, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                fire_latency_s=self.ballistic_lat_s,
                barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
            )
            pan_n, tilt_n, _, _, _, _ = compute_ballistic_aim_angles(
                chosen, t_exec, eff_lead_s + 0.020, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                fire_latency_s=self.ballistic_lat_s,
                barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
            )
            live_pan, live_tilt, _, _, _, _ = compute_ballistic_aim_angles(
                chosen, t_exec, 0.0, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                fire_latency_s=self.ballistic_lat_s,
                barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
            )
            if chosen.hits <= 2 and tilt_deg > live_tilt + 2.5:
                tilt_deg = live_tilt + 2.5
                tilt_n = min(tilt_n, tilt_deg)
            ff_vp = max(-380.0, min(380.0, (pan_n - pan_deg) / 0.020))
            ff_vt = max(-340.0, min(340.0, (tilt_n - tilt_deg) / 0.020))
            first_ekf_intercept = False

        self.last_aim = (pan_deg, tilt_deg, rng_m)
        self.last_live_aim = (live_pan, live_tilt)
        self.last_parallax_deg = cur_parallax_deg
        self.last_ballistic_ms = cur_t_ballistic_s * 1000.0

        if in_fire_dwell:
            if chosen.track_id == self.fire_dwell_track_id:
                lp_n, lt_n, _, _, _, _ = compute_ballistic_aim_angles(
                    chosen, t_exec, 0.020, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                    cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                    fire_latency_s=self.ballistic_lat_s,
                    barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
                )
                b_vp = max(-240.0, min(240.0, (lp_n - live_pan) / 0.020))
                b_vt = max(-220.0, min(220.0, (lt_n - live_tilt) / 0.020))
                self.gimbal.set_target(live_pan, live_tilt, b_vp, b_vt, gentle=False, urgent=False, fine=False)
        elif hold_trap:
            if abs(gst_sel["tgt_pan"] - gst_sel["pan_deg"]) > 0.60 or abs(gst_sel["tgt_tilt"] - gst_sel["tilt_deg"]) > 0.60:
                self.gimbal.set_target(gst_sel["pan_deg"], gst_sel["tilt_deg"], 0.0, 0.0, gentle=False, urgent=False)
        elif sol_feasible or not self.is_rifle or live_tilt >= gst_sel["tilt_deg"] - 2.0:
            self.gimbal.set_target(pan_deg, tilt_deg, ff_vp, ff_vt, gentle=False, urgent=(switched_target or first_ekf_intercept))

        gst_now = self.gimbal.get_state()
        active_armed = bool(gst_now["armed"] and not gst_now.get("parking"))
        err_p = gst_now["pan_deg"] - live_pan
        err_t = gst_now["tilt_deg"] - live_tilt
        err_tot, best_cpa_dt = compute_cpa_pointing_error(
            chosen=chosen, t_exec=t_exec, gst_now=gst_now, live_pan=live_pan, live_tilt=live_tilt,
            p_live=p_live, live_fire=self.live_fire, cur_t_ballistic_s=cur_t_ballistic_s,
            gimbal_offset=self.gimbal_offset, pan_trim_deg=self.pan_trim_deg, tilt_trim_deg=self.tilt_trim_deg,
            ballistic_dz_m=self.ballistic_dz_m, ballistic_bb_mps=self.ballistic_bb_mps,
            ballistic_lat_s=self.ballistic_lat_s,
            act_barrel_pan_trim=self.act_barrel_pan_trim, act_barrel_tilt_trim=self.act_barrel_tilt_trim,
        )

        fire_gate = (
            min(self.fire_err, 0.85)
            if (self.live_fire and chosen.diam_m < 0.070 and live_tilt > -4.0)
            else self.fire_err
        )
        locked_tick = bool(active_armed and err_tot <= fire_gate)
        fired_tick, real_pulse_sent = self._evaluate_firing(
            chosen=chosen, t_exec=t_exec, gst_now=gst_now, active_armed=active_armed,
            in_fire_dwell=in_fire_dwell, rng_m=rng_m, err_tot=err_tot, fire_gate=fire_gate,
            best_cpa_dt=best_cpa_dt, live_pan=live_pan, live_tilt=live_tilt,
            cur_t_ballistic_s=cur_t_ballistic_s, cur_parallax_deg=cur_parallax_deg,
        )

        if self.elp is not None:
            ef_buf, _ = self.elp.latest()
            if ef_buf is not None:
                state_tag = (
                    f"PULSE {self.pulse_ms}ms!" if real_pulse_sent else
                    "LOCKED!" if fired_tick else
                    "LOCK (PEDAL UP)" if (locked_tick and self.live_fire and not self.deadman_held) else
                    "LOCKED" if locked_tick else
                    "DWELL" if in_fire_dwell else
                    "TRAP" if hold_trap else "SLEWING"
                )
                payload = (
                    t_exec,
                    render_stereo_mini(gl, bl_l, tgts),
                    cv2.resize(ef_buf, (480, 320)),
                    locked_tick,
                    fired_tick or (t_exec < self.fire_flash_until),
                    True,
                    f"t={t_exec:.3f}s | ID#{chosen.track_id} | ERR {err_tot:4.2f}° | {state_tag}",
                    f"RNG {rng_m:.2f}m | CMD({pan_deg:+.1f},{tilt_deg:+.1f}) ACT({gst_now['pan_deg']:+.1f},{gst_now['tilt_deg']:+.1f}) | V={chosen.speed_mps():.1f}m/s",
                    cur_parallax_deg,
                    real_pulse_sent or (t_exec < self.fire_flash_until and self.last_fire_was_live),
                )
                self.replay.push_frame(t_exec, payload, is_active=True, fired_tick=fired_tick, armed=active_armed)

        if self.multi_mode and not real_pulse_sent and not in_fire_dwell:
            self._handle_multi_handoff(
                chosen, confirmed, t_exec, gst_now, active_armed,
                err_p, err_t, fire_gate, fired_tick, live_pan, live_tilt,
                a_pan_eff, a_tilt_eff, full_lead_s,
            )

        if self.recording and self.csv_writer is not None:
            self.csv_writer.writerow([
                round(t_exec, 5), chosen.track_id, len(confirmed),
                round(p_live[0], 4), round(p_live[1], 4), round(p_live[2], 4),
                round(chosen.diam_m * 1000.0, 1), round(rng_m, 3),
                round(pan_deg, 2), round(tilt_deg, 2),
                round(gst_now["pan_deg"], 2), round(gst_now["tilt_deg"], 2),
                round(chosen.speed_mps(), 2), round(skew_ms, 2),
            ])

    def _evaluate_firing(
        self,
        *,
        chosen: Track3D,
        t_exec: float,
        gst_now: dict,
        active_armed: bool,
        in_fire_dwell: bool,
        rng_m: float,
        err_tot: float,
        fire_gate: float,
        best_cpa_dt: float,
        live_pan: float,
        live_tilt: float,
        cur_t_ballistic_s: float,
        cur_parallax_deg: float,
    ) -> tuple[bool, bool]:
        if self.live_fire:
            global_cd_s = max(0.14, (self.pulse_ms / 1000.0) + 0.06)
            if should_trigger_solenoid(
                live_fire=self.live_fire, solenoid_muted=self.solenoid_muted,
                pico_connected=self.pico_link.connected, deadman_held=self.deadman_held,
                deadman_age_s=self.deadman_age_s, active_armed=active_armed,
                in_hold_home=(t_exec < self.hold_home_until), in_fire_dwell=in_fire_dwell,
                track_hits=chosen.hits, track_stereo_hits=chosen.stereo_hits, track_misses=chosen.misses,
                rng_m=rng_m, err_tot_deg=err_tot, fire_gate_deg=fire_gate,
                dt_since_track_fire_s=(t_exec - chosen.last_fire_t),
                dt_since_global_fire_s=(t_exec - self.last_global_fire_t),
                track_cooldown_s=0.40, global_cooldown_s=global_cd_s,
                v_pan_dps=gst_now["v_pan_dps"], v_tilt_dps=gst_now["v_tilt_dps"], max_slew_dps=145.0,
            ) and self.pico_link.send_pulse(self.pulse_ms):
                self.live_pulses += 1
                self.virtual_shots += 1
                chosen.last_fire_t = t_exec
                self.last_global_fire_t = t_exec
                self.last_lock_ms = (t_exec - chosen.first_t) * 1000.0
                self.last_shot_err = err_tot
                self.fire_flash_until = t_exec + 0.16
                self.last_fire_was_live = True
                dwell_s = max(
                    self.ballistic_lat_s + 0.018,
                    ((self.pulse_ms / 1000.0) + 0.010) if self.pulse_ms > 55 else (self.ballistic_lat_s + 0.018),
                )
                self.fire_dwell_until = t_exec + dwell_s
                self.fire_dwell_track_id = chosen.track_id
                lp_n, lt_n, _, _, _, _ = compute_ballistic_aim_angles(
                    chosen, t_exec, 0.020, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                    cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                    fire_latency_s=self.ballistic_lat_s,
                    barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
                )
                b_vp = max(-240.0, min(240.0, (lp_n - live_pan) / 0.020))
                b_vt = max(-220.0, min(220.0, (lt_n - live_tilt) / 0.020))
                calm_burst = (abs(gst_now["v_pan_dps"]) <= 22.0 and abs(gst_now["v_tilt_dps"]) <= 22.0)
                self.gimbal.set_target(live_pan, live_tilt, b_vp, b_vt, gentle=False, urgent=calm_burst, fine=False)
                if self.multi_mode:
                    self.pending_handoff_track_id = chosen.track_id
                if self.elp is not None:
                    shot_dir = ROOT / "outputs" / "recordings" / "shots"
                    shot_dir.mkdir(parents=True, exist_ok=True)
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    spath = shot_dir / f"pulse_{stamp}_id{chosen.track_id}_n{self.live_pulses}.jpg"
                    top_txt = f"SOLENOID PULSE #{self.live_pulses} ({self.pulse_ms}ms) | ID#{chosen.track_id} | LOCK {self.last_lock_ms:.0f} ms | ERR {err_tot:.2f} deg"
                    bot_txt = f"RNG {rng_m:.2f}m | LEAD {cur_t_ballistic_s*1000:.0f}ms | BORE +{cur_parallax_deg:.1f}d | V {chosen.speed_mps():.1f}m/s"
                    log_txt = f"[SOLENOID PULSE #{self.live_pulses} {self.pulse_ms}ms] ID#{chosen.track_id} locked in {self.last_lock_ms:.0f} ms | err={err_tot:.2f}° -> {spath.name}"
                    self.pending_shots.append((t_exec + max(0.0, best_cpa_dt) + self.elp_lag_s, spath, top_txt, bot_txt, log_txt, cur_parallax_deg, True))
                return True, True
            return False, False

        if (
            active_armed
            and chosen.hits >= 3
            and 0.65 <= rng_m <= 10.0
            and err_tot <= fire_gate
            and (t_exec - chosen.last_fire_t) >= 0.40
        ):
            chosen.last_fire_t = t_exec
            self.virtual_shots += 1
            self.last_lock_ms = (t_exec - chosen.first_t) * 1000.0
            self.last_shot_err = err_tot
            self.fire_flash_until = t_exec + 0.14
            self.last_fire_was_live = False
            if self.elp is not None:
                shot_dir = ROOT / "outputs" / "recordings" / "shots"
                shot_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                spath = shot_dir / f"shot_{stamp}_id{chosen.track_id}_n{self.virtual_shots}.jpg"
                top_txt = f"VIRTUAL LOCK #{self.virtual_shots} | ID#{chosen.track_id} | LOCK {self.last_lock_ms:.0f} ms | LIVE ERR {err_tot:.2f} deg"
                bot_txt = f"RNG {rng_m:.2f}m | DIAM {int(chosen.diam_m*1000)}mm | V {chosen.speed_mps():.1f}m/s"
                log_txt = f"[VIRTUAL LOCK #{self.virtual_shots}] ID#{chosen.track_id} locked in {self.last_lock_ms:.0f} ms | err={err_tot:.2f}° -> {spath.name}"
                self.pending_shots.append((t_exec + max(0.0, best_cpa_dt) + self.elp_lag_s, spath, top_txt, bot_txt, log_txt, 0.0, False))
            return True, False
        return False, False

    def _handle_multi_handoff(
        self,
        chosen: Track3D,
        confirmed: list[Track3D],
        t_exec: float,
        gst_now: dict,
        active_armed: bool,
        err_p: float,
        err_t: float,
        fire_gate: float,
        fired_tick: bool,
        live_pan: float,
        live_tilt: float,
        a_pan_eff: Optional[float],
        a_tilt_eff: Optional[float],
        full_lead_s: float,
    ) -> None:
        done_current = fired_tick
        if not done_current and abs(err_p) < fire_gate and abs(err_t) < fire_gate:
            if chosen.lock_start_t is None:
                chosen.lock_start_t = t_exec
            elif (t_exec - chosen.lock_start_t) >= 0.055:
                done_current = True
        if not done_current:
            return
        chosen.engaged = True
        chosen.engaged_t = t_exec
        for tr_dup in confirmed:
            if tr_dup.track_id == chosen.track_id or tr_dup.engaged:
                continue
            dp_dup, dt_dup, _, _, _, _ = compute_ballistic_aim_angles(
                tr_dup, t_exec, 0.0, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                fire_latency_s=self.ballistic_lat_s,
                barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
            )
            if math.hypot(dp_dup - live_pan, dt_dup - live_tilt) < 3.0:
                tr_dup.engaged = True
                tr_dup.engaged_t = t_exec
        self.active_track_id = None
        nxt = select_target_track(
            confirmed=confirmed, multi_mode=True, active_track_id=None,
            cur_pan_deg=gst_now["pan_deg"], cur_tilt_deg=gst_now["tilt_deg"],
            gimbal_offset=self.gimbal_offset, pan_trim_deg=self.pan_trim_deg, tilt_trim_deg=self.tilt_trim_deg,
            now_t=t_exec,
            pan_limits=self.lim["pan_limits"] if self.is_rifle else None,
            tilt_limits=self.lim["tilt_limits"] if self.is_rifle else None,
            a_pan_eff_dps2=a_pan_eff, a_tilt_eff_dps2=a_tilt_eff,
            cur_v_pan=gst_now["v_pan_dps"], cur_v_tilt=gst_now["v_tilt_dps"],
            cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
            fire_latency_s=self.ballistic_lat_s,
            barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
        )
        if nxt is not None:
            self.active_track_id = nxt.track_id
            self.fire_flash_until = 0.0
            if self.is_rifle:
                sol2 = solve_turret_intercept(
                    nxt, t_exec, gst_now["pan_deg"], gst_now["tilt_deg"],
                    self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                    self.lim["pan_limits"], self.lim["tilt_limits"],
                    float(a_pan_eff), float(a_tilt_eff),
                    base_lead_s=0.055, allow_trap=False,
                    cur_v_pan=gst_now["v_pan_dps"], cur_v_tilt=gst_now["v_tilt_dps"],
                    cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                    fire_latency_s=self.ballistic_lat_s,
                    barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
                )
                if sol2["feasible"] or sol2["live_tilt"] >= gst_now["tilt_deg"] - 2.0:
                    self.gimbal.set_target(sol2["aim_pan"], sol2["aim_tilt"], sol2["ff_vp"], sol2["ff_vt"], gentle=False, urgent=True)
            else:
                lead2_s = full_lead_s * 0.35 if nxt.hits <= 2 else full_lead_s
                pan2, tilt2, _, _, _, _ = compute_ballistic_aim_angles(
                    nxt, t_exec, lead2_s, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                    cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                    fire_latency_s=self.ballistic_lat_s,
                    barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
                )
                pan2_n, tilt2_n, _, _, _, _ = compute_ballistic_aim_angles(
                    nxt, t_exec, lead2_s + 0.020, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg,
                    cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
                    fire_latency_s=self.ballistic_lat_s,
                    barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
                )
                ff_vp2 = max(-380.0, min(380.0, (pan2_n - pan2) / 0.020))
                ff_vt2 = max(-340.0, min(340.0, (tilt2_n - tilt2) / 0.020))
                self.gimbal.set_target(pan2, tilt2, ff_vp2, ff_vt2, gentle=False, urgent=True)
        elif active_armed:
            self.gimbal.set_target(gst_now["pan_deg"], self.standby_tilt, 0.0, 0.0, gentle=True, urgent=False)
            self.multi_returned_standby = False

    def _step_no_target(self, t_exec: float, gst_sel: dict, gl: np.ndarray, bl_l: list, bl_r: list, tgts: list) -> None:
        self.active_track_id = None
        self.last_aim = None
        self.last_live_aim = None
        self.last_parallax_deg = (
            math.degrees(math.atan2(self.ballistic_dz_m, 3.0)) if self.live_fire and self.ballistic_dz_m > 0.0 else 0.0
        )
        ret_wait = 0.15 if self.multi_mode else 0.50
        if (
            not self.multi_returned_standby
            and gst_sel["armed"]
            and not gst_sel.get("parking")
            and t_exec >= self.hold_home_until
            and t_exec >= self.fire_dwell_until
            and (t_exec - self.last_track_seen_t) >= ret_wait
        ):
            self.gimbal.set_target(0.0, self.standby_tilt, 0.0, 0.0, gentle=True)
            self.multi_returned_standby = True
        if self.elp is not None:
            ef_buf, _ = self.elp.latest()
            if ef_buf is not None:
                gst_now = self.gimbal.get_state()
                payload = (
                    t_exec,
                    render_stereo_mini(gl, bl_l, tgts),
                    cv2.resize(ef_buf, (480, 320)),
                    False, False, False,
                    f"t={t_exec:.3f}s | NO TARGET (2D={len(bl_l)}/{len(bl_r)} 3D={len(tgts)})",
                    f"GIMBAL({gst_now['pan_deg']:+.1f}, {gst_now['tilt_deg']:+.1f}) | {'ARMED' if gst_now['armed'] else 'DISARMED'}",
                    self.last_parallax_deg,
                    False,
                )
                self.replay.push_frame(
                    t_exec, payload, is_active=False, fired_tick=False,
                    armed=bool(gst_now["armed"] and not gst_now.get("parking")),
                )

    def _step_stereo_pair(self, pair: tuple, now_t: float) -> None:
        fl, fr, t_cap, skew_ms = pair
        t_shutter = t_cap - 0.012
        gl, gr = self._preprocess_stereo_pair(fl, fr)

        gst_pre = self.gimbal.get_state()
        clutter_learn = bool(gst_pre["armed"] and not gst_pre.get("parking") and now_t >= self.hold_home_until)
        prot_l, prot_r = [], []
        for tr_p in self.tracker.tracks:
            if tr_p.confirmed_once and tr_p.misses <= 4:
                proj_p = MultiTargetTracker3D._project_unbounded(tr_p.predicted_pos(t_shutter, lead_s=0.0), self.cfg)
                if proj_p is not None:
                    prot_l.append((proj_p[0], proj_p[2]))
                    prot_r.append((proj_p[1], proj_p[2]))

        min_circ, max_asp = (0.30, 2.6) if self.small_ball_only else (0.0, 8.0)
        bl_l = self.clutter_l.filter_blobs(self.det_l.detect_all(gl, min_circularity=min_circ, max_aspect=max_asp), t_shutter, learn=clutter_learn, protected_pts=prot_l)
        bl_r = self.clutter_r.filter_blobs(self.det_r.detect_all(gr, min_circularity=min_circ, max_aspect=max_asp), t_shutter, learn=clutter_learn, protected_pts=prot_r)
        shake_now = max(self.det_l.last_shake_px, self.det_r.last_shake_px)
        epi_dyn = max(self.cfg.max_epipolar_err_px, 12.0) if shake_now >= 2.5 else None
        tracks, tgts = self.tracker.update_from_blobs(
            bl_l, bl_r, t_shutter, self.cfg,
            min_diam_m=0.018 if self.small_ball_only else 0.012,
            max_diam_m=0.115 if self.small_ball_only else 0.95,
            min_range_m=0.65 if self.small_ball_only else 0.55,
            max_range_m=float(self.args.max_range),
            max_area_ratio=3.5 if self.small_ball_only else 4.5,
            max_epipolar_err_px=epi_dyn,
        )

        t_exec = time.perf_counter()
        confirmed = confirm_projectile_tracks(
            tracks, t_exec, self.gimbal_offset, self.pan_trim_deg, self.tilt_trim_deg, float(self.lim["tilt_limits"][1]),
        )
        gst_sel = self.gimbal.get_state()
        self._complete_deferred_handoff(t_exec, confirmed)
        in_fire_dwell = (t_exec < self.fire_dwell_until)
        if not in_fire_dwell:
            self.fire_dwell_track_id = None
        prev_active_id = self.active_track_id
        a_pan_eff, a_tilt_eff = self._effective_accel()

        chosen = select_target_track(
            confirmed=confirmed, multi_mode=self.multi_mode, active_track_id=self.active_track_id,
            cur_pan_deg=gst_sel["pan_deg"], cur_tilt_deg=gst_sel["tilt_deg"],
            gimbal_offset=self.gimbal_offset, pan_trim_deg=self.pan_trim_deg, tilt_trim_deg=self.tilt_trim_deg,
            now_t=t_exec,
            pan_limits=self.lim["pan_limits"] if self.is_rifle else None,
            tilt_limits=self.lim["tilt_limits"] if self.is_rifle else None,
            a_pan_eff_dps2=a_pan_eff, a_tilt_eff_dps2=a_tilt_eff,
            cur_v_pan=gst_sel["v_pan_dps"], cur_v_tilt=gst_sel["v_tilt_dps"],
            cam_to_barrel_dz_m=self.ballistic_dz_m, bb_mps=self.ballistic_bb_mps,
            fire_latency_s=self.ballistic_lat_s,
            barrel_pan_trim_deg=self.act_barrel_pan_trim, barrel_tilt_trim_deg=self.act_barrel_tilt_trim,
        )
        if chosen is not None and t_exec >= self.hold_home_until:
            self._engage_target(
                chosen, confirmed, t_exec, skew_ms, gl, bl_l, tgts, gst_sel,
                in_fire_dwell, prev_active_id, a_pan_eff, a_tilt_eff,
            )
        else:
            self._step_no_target(t_exec, gst_sel, gl, bl_l, bl_r, tgts)

        self.last_gl, self.last_gr = gl, gr
        self.last_bl_l, self.last_bl_r = bl_l, bl_r
        self.last_tgts = tgts
        self.last_tracks = confirmed
        self.last_skew = skew_ms

    def _handle_keypress(self, key: int, gst: dict) -> bool:
        """Handle operator keyboard controls. Returns False to quit."""
        if key in (ord("q"), 27):
            self.pico_link.send_stop()
            return False
        if key == ord(" "):
            if not gst["armed"]:
                self.hold_home_until = time.perf_counter() + 1.5
                self.gimbal.set_armed(True, standby_tilt_deg=self.standby_tilt)
            elif not gst.get("parking"):
                self.pico_link.send_stop()
                self.replay.flush(auto_open=False)
                self.gimbal.set_armed(False, force_immediate_off=False)
            else:
                self.pico_link.send_stop()
                self.gimbal.set_armed(False, force_immediate_off=True)
        elif key == ord("e"):
            self.pico_link.send_stop()
            self.gimbal.set_armed(False, force_immediate_off=True)
        elif key == ord("f") and self.live_fire:
            self.solenoid_muted = not self.solenoid_muted
            if self.solenoid_muted:
                self.pico_link.send_stop()
        elif key == ord("[") and self.live_fire:
            self.pulse_ms = max(25, self.pulse_ms - 10)
        elif key == ord("]") and self.live_fire:
            self.pulse_ms = min(220, self.pulse_ms + 10)
        elif key == ord("m"):
            self.multi_mode = not self.multi_mode
        elif key == ord("c"):
            self.small_ball_only = not self.small_ball_only
        elif key == ord("b"):
            self.eye_gain_locked = False
            self.eye_warmup_frames = 0
            self.eye_gain_l, self.eye_gain_r = (1.0, 0.0), (1.0, 0.0)
            self.det_l.reset_background()
            self.det_r.reset_background()
            self.clutter_l.reset()
            self.clutter_r.reset()
            self.tracker.reset()
        elif key == ord("h") and self.gimbal.set_home_here():
            self.hold_home_until = time.perf_counter() + 1.0
            self.active_track_id = None
            self.trim_path.parent.mkdir(parents=True, exist_ok=True)
            self.trim_path.write_text(json.dumps({
                "pan_trim_deg": round(self.pan_trim_deg, 2),
                "tilt_trim_deg": round(self.tilt_trim_deg, 2),
                "barrel_pan_trim_deg": round(self.barrel_pan_trim_deg, 2),
                "barrel_tilt_trim_deg": round(self.barrel_tilt_trim_deg, 2),
                "home_pan_mod360": round(self.gimbal.home_pan % 360.0, 3),
                "home_tilt_mod360": round(self.gimbal.home_tilt % 360.0, 3),
            }, indent=2))
        elif key in (ord("z"), ord("a")):
            self.hold_home_until = time.perf_counter() + 1.5
            self.active_track_id = None
            if gst.get("parking") or not gst["armed"]:
                self.gimbal.set_armed(True, standby_tilt_deg=self.standby_tilt)
            else:
                self.gimbal.set_target(0.0, self.standby_tilt, 0.0, 0.0, gentle=True)
        elif key in (ord("-"), ord("_")):
            self.det_l.diff_thresh = self.det_r.diff_thresh = max(6, self.det_l.diff_thresh - 2)
        elif key in (ord("="), ord("+")):
            self.det_l.diff_thresh = self.det_r.diff_thresh = min(60, self.det_l.diff_thresh + 2)
        elif key == ord("i"):
            self.tilt_trim_deg += 0.5
        elif key == ord("k"):
            self.tilt_trim_deg -= 0.5
        elif key == ord("j"):
            self.pan_trim_deg += 0.5
        elif key == ord("l"):
            self.pan_trim_deg -= 0.5
        elif key == ord("s"):
            self.trim_path.parent.mkdir(parents=True, exist_ok=True)
            self.trim_path.write_text(json.dumps({
                "pan_trim_deg": round(self.pan_trim_deg, 2),
                "tilt_trim_deg": round(self.tilt_trim_deg, 2),
                "barrel_pan_trim_deg": round(self.barrel_pan_trim_deg, 2),
                "barrel_tilt_trim_deg": round(self.barrel_tilt_trim_deg, 2),
                "home_pan_mod360": round(self.gimbal.home_pan % 360.0, 3),
                "home_tilt_mod360": round(self.gimbal.home_tilt % 360.0, 3),
            }, indent=2))
        elif key == ord("p"):
            self.replay.open_latest()
        elif key == ord("t"):
            self.trigger_on = not self.trigger_on
            if self.trigger_on and self.pico is not None:
                send_pico_cmd(self.pico, f"RATE,{self.args.hz}")
            configure_b0332_trigger(self.uvc_targets, self.trigger_on, self.args.exp)
            self.eye_gain_locked = False
            self.eye_warmup_frames = 0
            self.det_l.reset_background()
            self.det_r.reset_background()
            self.stereo.clear()
        elif key == ord("r"):
            self._toggle_recording()
        return True

    def _toggle_recording(self) -> None:
        if not self.recording:
            rec_dir = ROOT / "outputs" / "recordings"
            rec_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.csv_file = open(rec_dir / f"turret_{stamp}.csv", "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "t_s", "track_id", "n_tracks", "x_m", "y_m", "z_m", "diam_mm",
                "range_m", "cmd_pan", "cmd_tilt", "meas_pan", "meas_tilt", "speed_mps", "skew_ms",
            ])
            self.vid_writer = cv2.VideoWriter(str(rec_dir / f"turret_{stamp}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 760))
            self.recording = True
        else:
            self.recording = False
            if self.csv_file:
                self.csv_file.close()
                self.csv_file = None
            if self.vid_writer:
                self.vid_writer.release()
                self.vid_writer = None

    def run(self) -> int:
        print("Live Turret Tracker running! Press [SPACE] to arm, [p] for slow-mo replay, [q] to quit.")
        try:
            while True:
                pair = self.stereo.get_pair(require_new=True)
                now_t = time.perf_counter()
                if self.pico_link.connected:
                    self.deadman_held, self.deadman_age_s = self.pico_link.poll(now_t)
                else:
                    self.deadman_held, self.deadman_age_s = False, 1e9
                self._flush_pending_shots(now_t)

                if pair is None:
                    time.sleep(0.001)
                else:
                    self._step_stereo_pair(pair, now_t)

                if (now_t - self.last_draw) < 0.030 or self.last_gl is None or self.last_gr is None:
                    continue
                self.last_draw = now_t

                gst = self.gimbal.get_state()
                elp_frame, elp_fps = self.elp.latest() if self.elp is not None else (None, 0.0)
                canvas = render_live_dashboard(
                    last_gl=self.last_gl, last_gr=self.last_gr, last_bl_l=self.last_bl_l, last_bl_r=self.last_bl_r,
                    last_tgts=self.last_tgts, last_tracks=self.last_tracks, elp_frame=elp_frame, elp_fps=elp_fps,
                    gst=gst, fps=int(round(self.stereo.pair_fps())), last_skew=self.last_skew,
                    diff_thresh=self.det_l.diff_thresh, trigger_on=self.trigger_on, multi_mode=self.multi_mode,
                    small_ball_only=self.small_ball_only, live_fire=self.live_fire,
                    pico_connected=self.pico_link.connected, solenoid_muted=self.solenoid_muted,
                    deadman_held=self.deadman_held, deadman_age_s=self.deadman_age_s,
                    pulse_ms=self.pulse_ms, live_pulses=self.live_pulses, virtual_shots=self.virtual_shots,
                    last_lock_ms=self.last_lock_ms, last_shot_err=self.last_shot_err,
                    last_aim=self.last_aim, last_live_aim=self.last_live_aim,
                    last_parallax_deg=self.last_parallax_deg, last_ballistic_ms=self.last_ballistic_ms,
                    fire_err_deg=self.fire_err, fired_now=(now_t < self.fire_flash_until),
                    last_fire_was_live=self.last_fire_was_live, clip_badge=self.replay.badge,
                    pan_trim_deg=self.pan_trim_deg, tilt_trim_deg=self.tilt_trim_deg,
                    active_track_id=self.active_track_id, standby_tilt_deg=self.standby_tilt, recording=self.recording,
                )
                cv2.imshow("Stereo Optical Turret Tracker (L | R / ELP Boresight)", canvas)
                if self.recording and self.vid_writer is not None:
                    self.vid_writer.write(canvas)
                if not self._handle_keypress(cv2.waitKey(1) & 0xFF, gst):
                    break
        finally:
            self.close()
        return 0

    def close(self) -> None:
        self.pico_link.send_stop()
        self.gimbal.stop()
        self.replay.join_all(timeout_s=3.0)
        if self.trigger_on:
            configure_b0332_trigger(self.uvc_targets, False, self.args.exp)
        if self.csv_file:
            self.csv_file.close()
        if self.vid_writer:
            self.vid_writer.release()
        if self.elp is not None:
            self.elp.stop()
        self.stereo.stop()
        if self.pico is not None:
            self.pico.close()
        cv2.destroyAllWindows()


def main() -> int:
    args = build_arg_parser().parse_args()
    return TurretSession(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
