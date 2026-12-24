"""Boresight reticle overlay, live telemetry dashboard, and async slow-motion replay writer."""
from __future__ import annotations

import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.turret_control.gimbal_thread import AutoVolleyClipper


def brighten_elp(img_bgr: np.ndarray) -> np.ndarray:
    """Linear contrast/gain lift for dim indoor ELP frames (preserves clean black levels)."""
    m = float(img_bgr.mean())
    if m < 78.0:
        gain_lin = min(2.2, 84.0 / max(20.0, m))
        return cv2.convertScaleAbs(img_bgr, alpha=gain_lin, beta=-4)
    return img_bgr


def draw_elp_reticle(
    frame_bgr: np.ndarray,
    locked: bool,
    fired: bool,
    has_aim: bool,
    info_top: str,
    info_bot: str,
    parallax_deg: float = 0.0,
    is_live_pulse: bool = False,
) -> np.ndarray:
    """Render optical boresight crosshair, secondary barrel-parallax reticle, and status banners."""
    out = brighten_elp(frame_bgr).copy()
    h_e, w_e = out.shape[:2]
    cx_e, cy_e = w_e // 2, h_e // 2
    if fired:
        col = (40, 60, 255)
    elif locked:
        col = (0, 255, 80)
    elif has_aim:
        col = (0, 220, 255)
    else:
        col = (160, 180, 200)

    cv2.circle(out, (cx_e, cy_e), 28, col, 2 if fired else 1, cv2.LINE_AA)
    cv2.circle(out, (cx_e, cy_e), 4, col, -1, cv2.LINE_AA)
    cv2.line(out, (cx_e - 52, cy_e), (cx_e - 12, cy_e), col, 1, cv2.LINE_AA)
    cv2.line(out, (cx_e + 12, cy_e), (cx_e + 52, cy_e), col, 1, cv2.LINE_AA)
    cv2.line(out, (cx_e, cy_e - 44), (cx_e, cy_e - 12), col, 1, cv2.LINE_AA)
    cv2.line(out, (cx_e, cy_e + 12), (cx_e, cy_e + 44), col, 1, cv2.LINE_AA)

    if parallax_deg > 0.05:
        dy_bar = max(4, min(h_e // 3, int(round(parallax_deg * (h_e / 36.0)))))
        cy_b = cy_e + dy_bar
        bcol = (255, 240, 40)
        cv2.circle(out, (cx_e, cy_b), 14, bcol, 2 if fired else 1, cv2.LINE_AA)
        cv2.line(out, (cx_e - 22, cy_b), (cx_e + 22, cy_b), bcol, 1, cv2.LINE_AA)
        cv2.line(out, (cx_e, cy_b - 10), (cx_e, cy_b + 10), bcol, 1, cv2.LINE_AA)
        cv2.putText(
            out, f"BORE +{parallax_deg:.1f}d", (cx_e + 24, cy_b + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, bcol, 1, cv2.LINE_AA,
        )

    if fired:
        cv2.rectangle(out, (2, 2), (w_e - 3, h_e - 3), (40, 60, 255), 4)
        badge = "SOLENOID PULSE!" if is_live_pulse else "VIRTUAL LOCK!"
        cv2.putText(
            out, badge, (cx_e - 98, cy_e - 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.78, (40, 60, 255), 2, cv2.LINE_AA,
        )

    cv2.rectangle(out, (0, 0), (w_e, 32), (10, 15, 24), -1)
    cv2.putText(out, info_top, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
    if info_bot:
        cv2.rectangle(out, (0, h_e - 28), (w_e, h_e), (10, 15, 24), -1)
        cv2.putText(
            out, info_bot, (10, h_e - 9),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 235, 250), 1, cv2.LINE_AA,
        )
    return out


def render_stereo_mini(gl: np.ndarray, bl_l: list, tgts: list) -> np.ndarray:
    """Build 480x320 annotated stereo-left thumbnail for synchronized slow-mo volley replays."""
    sl_mini = cv2.cvtColor(cv2.resize(gl, (480, 320)), cv2.COLOR_GRAY2BGR)
    for b in bl_l:
        cv2.circle(sl_mini, (int(b.u * 480 / 1280), int(b.v * 320 / 800)), 5, (255, 160, 40), 1)
    for tg in tgts:
        cv2.circle(sl_mini, (int(tg.left.u * 480 / 1280), int(tg.left.v * 320 / 800)), 8, (0, 220, 255), 2)
    return sl_mini


def render_live_dashboard(
    *,
    last_gl: np.ndarray,
    last_gr: np.ndarray,
    last_bl_l: list,
    last_bl_r: list,
    last_tgts: list,
    last_tracks: list,
    elp_frame: Optional[np.ndarray],
    elp_fps: float,
    gst: dict,
    fps: int,
    last_skew: float,
    diff_thresh: int,
    trigger_on: bool,
    multi_mode: bool,
    small_ball_only: bool,
    live_fire: bool,
    pico_connected: bool,
    solenoid_muted: bool,
    deadman_held: bool,
    deadman_age_s: float,
    pulse_ms: int,
    live_pulses: int,
    virtual_shots: int,
    last_lock_ms: Optional[float],
    last_shot_err: Optional[float],
    last_aim: Optional[tuple[float, float, float]],
    last_live_aim: Optional[tuple[float, float]],
    last_parallax_deg: float,
    last_ballistic_ms: float,
    fire_err_deg: float,
    fired_now: bool,
    last_fire_was_live: bool,
    clip_badge: str,
    pan_trim_deg: float,
    tilt_trim_deg: float,
    active_track_id: Optional[int],
    standby_tilt_deg: float,
    recording: bool,
) -> np.ndarray:
    """Compose the 1280x760 live operator dashboard (Stereo L | Stereo R / ELP Boresight | Telemetry)."""
    vis_l = cv2.cvtColor(cv2.resize(last_gl, (640, 400)), cv2.COLOR_GRAY2BGR)
    vis_r = cv2.cvtColor(cv2.resize(last_gr, (640, 400)), cv2.COLOR_GRAY2BGR)

    for b in last_bl_l:
        cv2.circle(vis_l, (int(b.u * 0.5), int(b.v * 0.5)), 6, (255, 160, 40), 1)
    for b in last_bl_r:
        cv2.circle(vis_r, (int(b.u * 0.5), int(b.v * 0.5)), 6, (255, 160, 40), 1)

    for tg in last_tgts:
        col = (0, 220, 255)
        cv2.circle(vis_l, (int(tg.left.u * 0.5), int(tg.left.v * 0.5)), 10, col, 2)
        cv2.circle(vis_r, (int(tg.right.u * 0.5), int(tg.right.v * 0.5)), 10, col, 2)
        lbl = f"{int(round(tg.diam_m * 1000))}mm {np.linalg.norm(tg.p_world):.2f}m"
        cv2.putText(
            vis_l, lbl, (int(tg.left.u * 0.5) + 12, int(tg.left.v * 0.5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA,
        )

    top_row = np.hstack([vis_l, vis_r])
    vis_elp = cv2.resize(elp_frame, (640, 360)) if elp_frame is not None else np.zeros((360, 640, 3), dtype=np.uint8)

    locked_now = (
        last_live_aim is not None
        and gst["armed"]
        and not gst.get("parking")
        and math.hypot(gst["pan_deg"] - last_live_aim[0], gst["tilt_deg"] - last_live_aim[1]) <= fire_err_deg
    )
    info_bot = (
        clip_badge
        if clip_badge
        else (
            f"{'PULSES' if live_fire else 'LOCKS'}: {live_pulses if live_fire else virtual_shots} | "
            f"LAST: {last_lock_ms:.0f}ms (err {last_shot_err:.2f} deg) | Auto-saves every volley!"
            if last_lock_ms is not None
            else "AUTO-REPLAY ON: toss target anytime, press [p] to watch slow-mo!"
        )
    )
    vis_elp = draw_elp_reticle(
        vis_elp,
        locked=locked_now,
        fired=fired_now,
        has_aim=(last_aim is not None),
        info_top=f"ELP BORESIGHT ({int(elp_fps)} FPS) {'[BALLISTIC]' if live_fire else ''} {'[LOCKED]' if locked_now else ''}",
        info_bot=info_bot,
        parallax_deg=last_parallax_deg if live_fire else 0.0,
        is_live_pulse=(fired_now and last_fire_was_live),
    )

    panel = np.full((360, 640, 3), (18, 24, 38), dtype=np.uint8)
    if gst.get("parking"):
        arm_txt, arm_col = "SOFT-PARKED (HOLDING) — [z]/[a]=RE-ARM | [SPACE]=0x80 OFF", (0, 180, 255)
    elif gst["armed"]:
        arm_txt, arm_col = "ARMED (LIVE TRACK) — [SPACE]=SOFT-PARK | [e]=OFF", (0, 255, 110)
    elif gst["connected"]:
        arm_txt, arm_col = "DISARMED (0x80 OFF) — [SPACE] TO ARM GENTLY", (0, 200, 255)
    else:
        arm_txt, arm_col = "CAN OFFLINE (VISION ONLY)", (80, 120, 255)
    cv2.putText(panel, arm_txt, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, arm_col, 2, cv2.LINE_AA)

    if not live_fire:
        act_txt = f"ACTUATOR: OPTICAL SIM ONLY (RELAY OFF) | Pedal={'HELD' if deadman_held else 'UP'}"
        act_col = (150, 175, 200)
    elif not pico_connected:
        act_txt, act_col = "ACTUATOR: PICO DISCONNECTED (LOCKED SAFE)", (60, 100, 255)
    elif solenoid_muted:
        act_txt = f"ACTUATOR: MUTED [f] (BALLISTIC DRY) | Pulse={pulse_ms}ms | Pedal={'HELD' if deadman_held else 'UP'}"
        act_col = (0, 200, 255)
    elif deadman_held and deadman_age_s <= 0.50:
        act_txt = f"ACTUATOR: PEDAL HELD (LIVE!) | Pulse={pulse_ms}ms | Lead={last_ballistic_ms:.0f}ms | Bore=+{last_parallax_deg:.1f}d"
        act_col = (50, 80, 255)
    else:
        act_txt = f"ACTUATOR: READY — PEDAL UP (SAFE) | Pulse={pulse_ms}ms | Pulses={live_pulses}"
        act_col = (0, 230, 160)
    cv2.putText(
        panel, act_txt, (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, act_col,
        2 if (live_fire and deadman_held and not solenoid_muted) else 1, cv2.LINE_AA,
    )

    mode_str = f"TARGETING: {'MULTI-TARGET SNAP' if multi_mode else 'SINGLE-TARGET LOCK'} | FILTER: {'BALLS (18-115mm)' if small_ball_only else 'ANY OBJECT (15-700mm)'}"
    cv2.putText(panel, mode_str, (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 225, 240), 1, cv2.LINE_AA)

    sync_str = f"STEREO: {'SYNC' if trigger_on else 'FREE'} {fps} FPS (dt={last_skew:+.1f}ms) | TH={diff_thresh} | 2D={len(last_bl_l)}/{len(last_bl_r)} 3D={len(last_tracks)}"
    cv2.putText(panel, sync_str, (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 210, 240), 1, cv2.LINE_AA)

    if last_aim is not None:
        aim_str = f"AIM CMD : PAN {last_aim[0]:+6.2f} deg | TILT {last_aim[1]:+6.2f} deg | RNG {last_aim[2]:4.2f} m"
        cv2.putText(panel, aim_str, (20, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 150), 1, cv2.LINE_AA)
    else:
        cv2.putText(panel, "AIM CMD : Waiting for moving target in BOTH stereo views...", (20, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 160, 180), 1, cv2.LINE_AA)

    g_str = f"GIMBAL  : PAN {gst['pan_deg']:+6.2f} deg | TILT {gst['tilt_deg']:+6.2f} deg | {gst['hz']:4.0f} Hz"
    cv2.putText(panel, g_str, (20, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

    iq_str = f"MOTORS  : |iq| P={gst['iq'][0]:.2f}A T={gst['iq'][1]:.2f}A | Temp={gst['temp'][0]}/{gst['temp'][1]}C | Trim=({pan_trim_deg:+.1f},{tilt_trim_deg:+.1f})"
    cv2.putText(panel, iq_str, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 220), 1, cv2.LINE_AA)

    if gst["fault"]:
        cv2.putText(panel, f"FAULT: {gst['fault']}", (20, 226), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 80, 255), 2, cv2.LINE_AA)

    y_row = 252
    for tr in last_tracks[:3]:
        star = "*" if tr.track_id == active_track_id else " "
        t_line = f"{star} ID#{tr.track_id:02d}: ({tr.p_raw[0]:4.2f}, {tr.p_raw[1]:+4.2f}, {tr.p_raw[2]:+4.2f})m | {int(tr.diam_m * 1000)}mm | {tr.speed_mps():4.1f} m/s"
        cv2.putText(
            panel, t_line, (20, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
            (0, 230, 255) if star == "*" else (170, 190, 210), 1, cv2.LINE_AA,
        )
        y_row += 22

    help1 = "[SPACE] Arm/Soft-Park/Off  [e] Off  [p] Slow-Mo  [m] Single/Multi" + ("  [f] Mute  [/] Pulse" if live_fire else "")
    help2 = f"[h] Zero Flat  [z] Ready {standby_tilt_deg:+.0f}°  [i/k/j/l] Trim  [s] Save  [q] Soft-Quit"
    cv2.putText(panel, help1, (20, 326), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 150, 175), 1, cv2.LINE_AA)
    cv2.putText(panel, help2, (20, 348), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 150, 175), 1, cv2.LINE_AA)

    if recording:
        cv2.circle(panel, (614, 28), 9, (0, 0, 255), -1)

    return np.vstack([top_row, np.hstack([vis_elp, panel])])


class SlowMoReplayRecorder:
    """Hands-free background 8x slow-motion volley clip exporter with ELP USB lag alignment."""

    def __init__(self, rec_dir: Path, elp_lag_s: float = 0.036):
        self.rec_dir = rec_dir
        self.elp_lag_s = max(0.0, float(elp_lag_s))
        self.clipper = AutoVolleyClipper(max_ring_frames=450, pre_roll_frames=18, post_roll_s=0.50, min_active_frames=3)
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.volley_count = 0
        self.last_clip_path: Optional[Path] = None
        self.last_shot_clip_path: Optional[Path] = None
        self.last_clip_badge: str = ""

    @property
    def badge(self) -> str:
        with self._lock:
            return self.last_clip_badge

    def push_frame(self, t_exec: float, payload: tuple, *, is_active: bool, fired_tick: bool, armed: bool) -> None:
        done = self.clipper.push(t_exec, payload, is_active=is_active, fired_tick=fired_tick, armed=armed)
        if done is not None:
            self.save_async(done[0], prefix="volley", shots_n=done[1])

    def flush(self, auto_open: bool = False) -> None:
        flushed = self.clipper.flush_now()
        if flushed is not None:
            self.save_async(flushed[0], prefix="volley", shots_n=flushed[1], auto_open=auto_open)

    def save_async(
        self,
        frames_copy: list[tuple],
        prefix: str = "volley",
        shots_n: int = 0,
        auto_open: bool = False,
    ) -> Path:
        self.rec_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.volley_count += 1
        vc = self.volley_count
        tag = f"{shots_n}shot" if shots_n == 1 else f"{shots_n}shots"
        sm_path = self.rec_dir / f"{prefix}_{stamp}_v{vc}_{tag}.mp4"

        def _encode() -> None:
            t_base = frames_copy[0][0]
            ts_arr = [item[0] for item in frames_copy]
            n_f = len(frames_copy)
            vw = cv2.VideoWriter(str(sm_path), cv2.VideoWriter_fourcc(*"avc1"), 8.0, (960, 320))
            if not vw.isOpened():
                vw = cv2.VideoWriter(str(sm_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (960, 320))
            j_elp = 0
            for idx_f, item in enumerate(frames_copy):
                tf, sl_bgr, fr_bgr, lck, frd, h_aim, top_s, bot_s = item[:8]
                p_deg_f = float(item[8]) if len(item) >= 9 else 0.0
                is_live_f = bool(item[9]) if len(item) >= 10 else False
                if self.elp_lag_s > 0.0:
                    target_t = tf + self.elp_lag_s
                    while j_elp + 1 < n_f and abs(ts_arr[j_elp + 1] - target_t) <= abs(ts_arr[j_elp] - target_t):
                        j_elp += 1
                    aligned_elp = frames_copy[j_elp][2]
                else:
                    aligned_elp = fr_bgr
                rel_s = tf - t_base
                top_lbl = f"SLOW-MO #{idx_f+1:03d}/{n_f} (+{rel_s:5.3f}s) | " + top_s.split(" | ", 1)[-1]
                out_elp = draw_elp_reticle(
                    aligned_elp, locked=lck, fired=frd, has_aim=h_aim,
                    info_top=top_lbl, info_bot=bot_s,
                    parallax_deg=p_deg_f, is_live_pulse=is_live_f,
                )
                sl_vis = sl_bgr.copy()
                cv2.putText(
                    sl_vis, "STEREO LEFT (blue=2D, yel=3D)", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA,
                )
                vw.write(np.hstack([sl_vis, out_elp]))
            vw.release()
            with self._lock:
                self.last_clip_path = sm_path
                if shots_n > 0:
                    self.last_shot_clip_path = sm_path
                    self.last_clip_badge = f"AUTO-SAVED #{vc} ({shots_n} shots, {n_f}f, synced) — [p] to watch!"
                elif self.last_shot_clip_path is None:
                    self.last_clip_badge = f"AUTO-SAVED #{vc} ({n_f}f, synced) — [p] to watch!"
            print(f"[AUTO-REPLAY #{vc}] Saved {n_f}f ({shots_n} shots, ELP synced +{self.elp_lag_s*1000:.0f}ms) -> {sm_path.name}")
            if auto_open:
                subprocess.Popen(["open", str(sm_path)])

        th = threading.Thread(target=_encode, name=f"clip-writer-{vc}", daemon=True)
        th.start()
        self._threads[:] = [t for t in self._threads if t.is_alive()]
        self._threads.append(th)
        return sm_path

    def open_latest(self) -> None:
        flushed = self.clipper.flush_now()
        if flushed is not None and flushed[1] > 0:
            self.save_async(flushed[0], prefix="volley", shots_n=flushed[1], auto_open=True)
            return
        if flushed is not None:
            self.save_async(flushed[0], prefix="volley", shots_n=flushed[1], auto_open=False)
        for th in list(self._threads):
            if th.is_alive():
                th.join(timeout=1.5)
        with self._lock:
            open_path = (
                self.last_clip_path
                if (self.last_clip_path is not None and self.last_clip_path.exists())
                else self.last_shot_clip_path
            )
        if open_path is not None and open_path.exists():
            print(f"Opening latest auto-saved volley replay -> {open_path.name}")
            subprocess.Popen(["open", str(open_path)])
        else:
            recent = self.clipper.recent_frames(max_frames=240)
            if len(recent) < 5:
                print("Replay buffer still filling — wait 1 second and press [p] again.")
            else:
                self.save_async(recent, prefix="slowmo", shots_n=0, auto_open=True)

    def join_all(self, timeout_s: float = 3.0) -> None:
        self.flush(auto_open=False)
        for th in list(self._threads):
            th.join(timeout=timeout_s)
