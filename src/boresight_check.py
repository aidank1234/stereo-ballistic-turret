#!/usr/bin/env python3
"""
Interactive 30-Second Static Boresight Verification & Trim Tool.

Separates static mechanical/optical alignment from dynamic motion lag with 0.1° precision:
  1. Press [SPACE] to arm motors (smoothly raises to Standby Ready 0°, +28°).
  2. Click ANY crisp stationary landmark in the LEFT stereo view (e.g. lamp screw, wall tape,
     window frame corner at 2-4 m) -> draws the live horizontal epipolar line on the RIGHT view!
  3. Click the EXACT SAME point in the RIGHT stereo view -> triangulates its 3D coordinate
     and smoothly points the ELP boresight crosshair straight at it!
  4. Inspect the 2x-zoomed ELP crosshair inset:
       - Dead center? Static alignment is 0.0° verified!
       - Slightly off? Tap [i/k] (Tilt ±0.25°) & [j/l] (Pan ±0.25°) until dead-on, then press [s]
         to save boresight_trim.json (auto-loaded by live_turret_tracker.py!).
  5. Press [c] to save a proof screenshot, click a 2nd landmark at another distance/height to
     verify parallax across the room, and press [SPACE] then [q] when done.
"""
from __future__ import annotations

import argparse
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

from src.live_turret_tracker import SilkyGimbalThread, load_gimbal_limits, load_rectifier, world_to_gimbal_angles
from src.stereo_tracker.stereo import Detection2D, triangulate_3d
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive 2-Click Static Boresight Verification Tool")
    ap.add_argument("--left", type=int, default=0)
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--elp", type=int, default=2)
    ap.add_argument("--calib", type=Path, default=ROOT / "outputs" / "stereo_calibration.json")
    ap.add_argument("--hz", type=int, default=60)
    ap.add_argument("--exp", type=int, default=12)
    ap.add_argument("--standby-tilt", type=float, default=None)
    ap.add_argument("--gimbal-dz", type=float, default=None)
    ap.add_argument("--no-motors", action="store_true")
    args = ap.parse_args()

    cfg, maps_l, maps_r = load_rectifier(args.calib)
    uvc_targets = find_arducam_uvc_indices()
    pico = open_pico_serial()

    stereo = SyncedStereoCapture(args.left, args.right, max_skew_ms=10.5).start()
    if pico is not None:
        print("Pico W:", send_pico_cmd(pico, f"RATE,{args.hz}"))
    configure_b0332_trigger(uvc_targets, True, args.exp)

    elp: Optional[ElpReader] = None
    if args.elp >= 0:
        try:
            elp = ElpReader(args.elp, 1280, 720, 60).start()
            time.sleep(0.15)
            for udev in list_uvc_devices():
                if "global shutter" in udev["name"].lower() or udev["vid"].lower() == "32e4":
                    uid = udev["uvc_index"]
                    set_uvc_control(uid, "auto-exposure-mode", "8")
                    set_uvc_control(uid, "auto-exposure-priority", "0")
                    set_uvc_control(uid, "backlight-compensation", "140")
                    set_uvc_control(uid, "gain", "255")
                    set_uvc_control(uid, "gamma", "180")
                    set_uvc_control(uid, "brightness", "145")
                    set_uvc_control(uid, "contrast", "68")
                    set_uvc_control(uid, "sharpness", "4")
            print(f"ELP AR0234 opened on idx {args.elp} (60 FPS bright AE)")
        except Exception as e:
            print(f"ELP unavailable: {e}")

    trim_path = ROOT / "outputs" / "boresight_trim.json"
    pan_trim_deg = 0.0
    tilt_trim_deg = 0.0
    saved_hp_mod: Optional[float] = None
    saved_ht_mod: Optional[float] = None
    if trim_path.exists():
        try:
            td = json.loads(trim_path.read_text())
            pan_trim_deg = float(td.get("pan_trim_deg", 0.0))
            tilt_trim_deg = float(td.get("tilt_trim_deg", 0.0))
            if "home_pan_mod360" in td and "home_tilt_mod360" in td:
                saved_hp_mod = float(td["home_pan_mod360"])
                saved_ht_mod = float(td["home_tilt_mod360"])
            print(f"Loaded {trim_path.name}: trim=({pan_trim_deg:+.2f}°, {tilt_trim_deg:+.2f}°), home_mod360=({saved_hp_mod}, {saved_ht_mod})")
        except Exception:
            pass

    lim = load_gimbal_limits()
    if args.standby_tilt is None:
        args.standby_tilt = float(lim["standby_tilt_deg"])
    else:
        args.standby_tilt = max(lim["tilt_limits"][0], min(lim["tilt_limits"][1], float(args.standby_tilt)))
    if args.gimbal_dz is None:
        args.gimbal_dz = float(lim["gimbal_dz_m"])
    if saved_hp_mod is None and lim["home_pan_mod360"] is not None:
        saved_hp_mod = lim["home_pan_mod360"]
        saved_ht_mod = lim["home_tilt_mod360"]

    is_rifle = bool(lim["is_rifle"])
    gimbal = SilkyGimbalThread(
        pan_sign=1.0,
        tilt_sign=1.0,
        pan_limits=lim["pan_limits"],
        tilt_limits=lim["tilt_limits"],
        max_spd_pan=90.0 if is_rifle else 400.0,
        max_spd_tilt=70.0 if is_rifle else 360.0,
        gentle_spd_dps=35.0 if is_rifle else 150.0,
        onboard_accel_dps2=500 if is_rifle else 16000,
        slew_pos_kp=0.55 if is_rifle else 1.25,
        hold_pos_kp=0.45 if is_rifle else 0.45,
        spd_kp=0.042 if is_rifle else 0.030,
        kd_gain=0.08 if is_rifle else 0.04,
    )
    if not args.no_motors:
        if gimbal.connect(saved_home_pan_mod360=saved_hp_mod, saved_home_tilt_mod360=saved_ht_mod):
            gimbal.start()

    gimbal_offset = np.array([0.0, 0.0, float(args.gimbal_dz)], dtype=float)
    click_l: Optional[tuple[float, float]] = None
    click_r: Optional[tuple[float, float]] = None
    p_world_cur: Optional[np.ndarray] = None
    epi_err_cur: Optional[float] = None
    disp_cur: Optional[float] = None
    cmd_angles_cur: Optional[tuple[float, float]] = None
    status_note = "Step 1: Press [SPACE] to arm. Step 2: Click a sharp stationary spot in LEFT view, then same spot in RIGHT view."

    def command_current_point() -> None:
        nonlocal cmd_angles_cur
        if p_world_cur is None:
            pan_deg = pan_trim_deg
            tilt_deg = args.standby_tilt + tilt_trim_deg
        else:
            pan_deg, tilt_deg = world_to_gimbal_angles(p_world_cur, gimbal_offset, pan_trim_deg, tilt_trim_deg)
        cmd_angles_cur = (pan_deg, tilt_deg)
        gimbal.set_target(pan_deg, tilt_deg, 0.0, 0.0, gentle=True, urgent=True, fine=True)

    def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        nonlocal click_l, click_r, p_world_cur, epi_err_cur, disp_cur, status_note
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if y >= 400:
            return
        if x < 640:
            # Click inside Left rectified panel (640x400 -> 1280x800)
            click_l = (x * 2.0, y * 2.0)
            click_r = None
            p_world_cur = None
            status_note = f"LEFT clicked ({click_l[0]:.0f}, {click_l[1]:.0f}). Now click the SAME spot near the cyan line in RIGHT view!"
            print(status_note)
        else:
            # Click inside Right rectified panel (x in 640..1280)
            if click_l is None:
                status_note = "Click LEFT view first, then the matching spot in RIGHT view!"
                return
            click_r = ((x - 640) * 2.0, y * 2.0)
            epi = abs(click_l[1] - click_r[1])
            disp = click_l[0] - click_r[0]
            epi_err_cur = epi
            disp_cur = disp
            if disp <= 3.0:
                status_note = f"Invalid disparity ({disp:+.1f} px <= 3) — make sure you clicked the SAME spot in Right!"
                print(status_note)
                return
            # Allow up to 40 px epipolar err during diagnostics so we can MEASURE calibration drift!
            p_w = triangulate_3d(
                Detection2D(click_l[0], click_l[1], 100.0, 100.0),
                Detection2D(click_r[0], click_r[1], 100.0, 100.0),
                cfg,
                max_epipolar_err_px=40.0,
            )
            if p_w is None:
                status_note = f"Triangulation rejected (epi={epi:.1f}px, disp={disp:.1f}px). Re-click carefully."
                print(status_note)
                return
            p_world_cur = p_w
            rng = float(np.linalg.norm(p_w))
            command_current_point()
            assert cmd_angles_cur is not None
            status_note = (
                f"POINTING -> RNG {rng:.2f}m | 3D({p_w[0]:.2f}, {p_w[1]:+.2f}, {p_w[2]:+.2f})m | "
                f"epi={epi:.1f}px | CMD({cmd_angles_cur[0]:+.2f}°, {cmd_angles_cur[1]:+.2f}°)"
            )
            print(status_note)

    win_name = "Static Boresight Check (Click LEFT then RIGHT | i/k/j/l=Trim | s=Save | c=Capture)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, on_mouse)

    def brighten_elp(img_bgr: np.ndarray) -> np.ndarray:
        m = float(img_bgr.mean())
        if m < 78.0:
            gain_lin = min(2.2, 84.0 / max(20.0, m))
            return cv2.convertScaleAbs(img_bgr, alpha=gain_lin, beta=-4)
        return img_bgr

    print("Static Boresight Check running!")
    print("  [SPACE]=ARM/DISARM | Click LEFT then RIGHT to aim | [i/k/j/l]=Trim ±0.25° | [s]=SAVE | [c]=CAPTURE | [z]=READY +28° | [q]=QUIT")

    last_gl = last_gr = None
    shot_idx = 0
    try:
        while True:
            pair = stereo.get_pair(require_new=False)
            if pair is not None:
                fl, fr, _, _ = pair
                gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY) if fl.ndim == 3 else fl
                gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
                if maps_l is not None and maps_r is not None:
                    gl = cv2.remap(gl, maps_l[0], maps_l[1], cv2.INTER_LINEAR)
                    gr = cv2.remap(gr, maps_r[0], maps_r[1], cv2.INTER_LINEAR)
                last_gl, last_gr = gl, gr

            if last_gl is None or last_gr is None:
                time.sleep(0.01)
                continue

            vis_l = cv2.cvtColor(cv2.resize(last_gl, (640, 400)), cv2.COLOR_GRAY2BGR)
            vis_r = cv2.cvtColor(cv2.resize(last_gr, (640, 400)), cv2.COLOR_GRAY2BGR)
            cv2.putText(vis_l, "1) CLICK LANDMARK IN LEFT STEREO", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(vis_r, "2) CLICK SAME LANDMARK IN RIGHT STEREO", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)

            if click_l is not None:
                lx, ly = int(round(click_l[0] * 0.5)), int(round(click_l[1] * 0.5))
                cv2.drawMarker(vis_l, (lx, ly), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
                # Horizontal epipolar guide line across RIGHT view!
                cv2.line(vis_r, (0, ly), (639, ly), (255, 220, 0), 1, cv2.LINE_AA)
                cv2.putText(vis_r, f"epipolar y={click_l[1]:.0f}", (10, max(44, ly - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1, cv2.LINE_AA)
            if click_r is not None:
                rx, ry = int(round(click_r[0] * 0.5)), int(round(click_r[1] * 0.5))
                cv2.drawMarker(vis_r, (rx, ry), (0, 255, 100), cv2.MARKER_CROSS, 18, 2)

            top_row = np.hstack([vis_l, vis_r])

            gst = gimbal.get_state()
            if elp is not None:
                ef, elp_fps = elp.latest()
                if ef is not None:
                    ef_b = brighten_elp(ef)
                    vis_elp = cv2.resize(ef_b, (640, 360))
                    # 2.5x center magnification inset (bottom-right of ELP view) for 0.1° visual alignment!
                    eh, ew = ef_b.shape[:2]
                    crop_w, crop_h = ew // 4, eh // 4
                    cx0, cy0 = ew // 2, eh // 2
                    crop = ef_b[cy0 - crop_h // 2 : cy0 + crop_h // 2, cx0 - crop_w // 2 : cx0 + crop_w // 2]
                    zoom = cv2.resize(crop, (190, 130), interpolation=cv2.INTER_LINEAR)
                    zcx, zcy = 95, 65
                    cv2.line(zoom, (zcx - 24, zcy), (zcx + 24, zcy), (0, 255, 80), 1, cv2.LINE_AA)
                    cv2.line(zoom, (zcx, zcy - 24), (zcx, zcy + 24), (0, 255, 80), 1, cv2.LINE_AA)
                    cv2.circle(zoom, (zcx, zcy), 3, (0, 255, 80), -1)
                    cv2.rectangle(zoom, (0, 0), (189, 129), (0, 255, 80), 2)
                    cv2.putText(zoom, "2.5x ZOOM", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 80), 1, cv2.LINE_AA)
                    vis_elp[360 - 138 : 360 - 8, 640 - 198 : 640 - 8] = zoom
                else:
                    vis_elp = np.zeros((360, 640, 3), dtype=np.uint8)
            else:
                vis_elp = np.zeros((360, 640, 3), dtype=np.uint8)

            # Main ELP crosshair
            cx, cy = 320, 180
            col = (0, 255, 80) if (gst["armed"] and p_world_cur is not None) else (0, 220, 255)
            cv2.circle(vis_elp, (cx, cy), 22, col, 1, cv2.LINE_AA)
            cv2.circle(vis_elp, (cx, cy), 3, col, -1, cv2.LINE_AA)
            cv2.line(vis_elp, (cx - 46, cy), (cx - 10, cy), col, 1, cv2.LINE_AA)
            cv2.line(vis_elp, (cx + 10, cy), (cx + 46, cy), col, 1, cv2.LINE_AA)
            cv2.line(vis_elp, (cx, cy - 38), (cx, cy - 10), col, 1, cv2.LINE_AA)
            cv2.line(vis_elp, (cx, cy + 10), (cx, cy + 38), col, 1, cv2.LINE_AA)
            cv2.rectangle(vis_elp, (0, 0), (640, 28), (10, 15, 24), -1)
            cv2.putText(vis_elp, "ELP BORESIGHT LIVE (verify dot lands dead-center on clicked landmark!)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)

            panel = np.full((360, 640, 3), (18, 24, 38), dtype=np.uint8)
            if gst.get("parking"):
                arm_txt = "SOFT-PARKED (HOLDING) — [z]/[a]=RE-ARM | [SPACE]=0x80 OFF"
                arm_col = (0, 180, 255)
            elif gst["armed"]:
                arm_txt = "ARMED (ULTRA-GENTLE) — [SPACE]=SOFT-PARK | [e]=INSTANT OFF"
                arm_col = (0, 255, 110)
            else:
                arm_txt = "DISARMED (0x80 OFF) — PRESS [SPACE] TO ARM GENTLY"
                arm_col = (0, 200, 255)
            cv2.putText(panel, arm_txt, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.50, arm_col, 2, cv2.LINE_AA)
            cv2.putText(panel, f"GIMBAL ACT : PAN {gst['pan_deg']:+6.2f} deg | TILT {gst['tilt_deg']:+6.2f} deg | IQ({gst['iq'][0]:.2f}A,{gst['iq'][1]:.2f}A)", (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(panel, f"SAFE LIMITS: PAN [{lim['pan_limits'][0]:+.1f}, {lim['pan_limits'][1]:+.1f}] | TILT [{lim['tilt_limits'][0]:+.1f}, {lim['tilt_limits'][1]:+.1f}] | dz={args.gimbal_dz:.2f}m", (18, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 220, 255), 1, cv2.LINE_AA)
            if cmd_angles_cur is not None and p_world_cur is not None:
                rng = float(np.linalg.norm(p_world_cur))
                clamped_warn = " [TILT CLAMPED!]" if (cmd_angles_cur[1] > lim["tilt_limits"][1] or cmd_angles_cur[1] < lim["tilt_limits"][0]) else ""
                cv2.putText(panel, f"TARGET CMD : PAN {cmd_angles_cur[0]:+6.2f} deg | TILT {cmd_angles_cur[1]:+6.2f} deg | RNG {rng:.2f}m{clamped_warn}", (18, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (60, 120, 255) if clamped_warn else (0, 255, 150), 1, cv2.LINE_AA)
                epi_col = (0, 255, 110) if (epi_err_cur or 0) <= 4.0 else ((0, 220, 255) if (epi_err_cur or 0) <= 10.0 else (60, 80, 255))
                cv2.putText(panel, f"STEREO CHK : epipolar |dv| = {epi_err_cur:.1f} px | disparity = {disp_cur:.1f} px", (18, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.46, epi_col, 1, cv2.LINE_AA)
            else:
                cv2.putText(panel, "TARGET CMD : Click LEFT stereo view, then RIGHT stereo view", (18, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 170, 195), 1, cv2.LINE_AA)

            cv2.putText(panel, f"STATIC TRIM: PAN {pan_trim_deg:+5.2f} deg (j/l) | TILT {tilt_trim_deg:+5.2f} deg (i/k)", (18, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, "  [i/k] Tilt +/-0.10°  (SHIFT I/K = +/-0.50°)", (18, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 210, 230), 1, cv2.LINE_AA)
            cv2.putText(panel, "  [j/l] Pan  +/-0.10°  (SHIFT J/L = +/-0.50°)  [0] Reset trim", (18, 226), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 210, 230), 1, cv2.LINE_AA)
            cv2.putText(panel, "  [s] SAVE trim to boresight_trim.json   [c] SAVE proof image", (18, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 160), 1, cv2.LINE_AA)
            cv2.putText(panel, f"  [f] FLAT (0°,0°) | [z] READY (0°,{args.standby_tilt:+.0f}°) | [SPACE] Arm | [q] Quit", (18, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 180, 205), 1, cv2.LINE_AA)
            cv2.putText(panel, status_note[:78], (18, 326), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 235, 250), 1, cv2.LINE_AA)
            if len(status_note) > 78:
                cv2.putText(panel, status_note[78:156], (18, 346), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 235, 250), 1, cv2.LINE_AA)

            canvas = np.vstack([top_row, np.hstack([vis_elp, panel])])
            cv2.imshow(win_name, canvas)

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                if not gst["armed"]:
                    gimbal.set_armed(True, standby_tilt_deg=args.standby_tilt)
                    if p_world_cur is not None:
                        command_current_point()
                    print("Motors: ARMED (gentle lift)")
                elif not gst.get("parking"):
                    gimbal.set_armed(False, force_immediate_off=False)
                    print("Motors: SOFT-PARKING slowly to +14.5° (support tail & press [SPACE] again for 0x80 OFF!)")
                else:
                    gimbal.set_armed(False, force_immediate_off=True)
                    print("Motors: DISARMED (0x80 OFF)")
            elif key == ord("e"):
                gimbal.set_armed(False, force_immediate_off=True)
                print("Motors: EMERGENCY IMMEDIATE DISARM (0x80 OFF)")
            elif key == ord("f"):
                p_world_cur = None
                cmd_angles_cur = (0.0, 0.0)
                gimbal.set_target(0.0, 0.0, 0.0, 0.0, gentle=True, urgent=True, fine=True)
                status_note = "Moved smoothly to FLAT HORIZON (0.0°, 0.0°)."
            elif key in (ord("z"), ord("a")):
                p_world_cur = None
                cmd_angles_cur = (0.0, args.standby_tilt)
                if gst.get("parking") or not gst["armed"]:
                    gimbal.set_armed(True, standby_tilt_deg=args.standby_tilt)
                    status_note = f"RE-ARMED directly from Soft-Park -> Ready (0.0°, {args.standby_tilt:+.1f}°)."
                else:
                    gimbal.set_target(0.0, args.standby_tilt, 0.0, 0.0, gentle=True, urgent=True, fine=True)
                    status_note = f"Returned smoothly to Standby Ready (0.0°, {args.standby_tilt:+.1f}°)."
            elif key == ord("0"):
                pan_trim_deg = 0.0
                tilt_trim_deg = 0.0
                command_current_point()
                status_note = "Reset trim to (0.00°, 0.00°)."
                print(status_note)
            elif key == ord("i"):
                tilt_trim_deg = round(tilt_trim_deg + 0.10, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("k"):
                tilt_trim_deg = round(tilt_trim_deg - 0.10, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("j"):
                pan_trim_deg = round(pan_trim_deg + 0.10, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("l"):
                pan_trim_deg = round(pan_trim_deg - 0.10, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("I"):
                tilt_trim_deg = round(tilt_trim_deg + 0.50, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("K"):
                tilt_trim_deg = round(tilt_trim_deg - 0.50, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("J"):
                pan_trim_deg = round(pan_trim_deg + 0.50, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("L"):
                pan_trim_deg = round(pan_trim_deg - 0.50, 2)
                command_current_point()
                print(f"Trim -> PAN {pan_trim_deg:+.2f}°, TILT {tilt_trim_deg:+.2f}°")
            elif key == ord("s"):
                trim_path.parent.mkdir(parents=True, exist_ok=True)
                trim_path.write_text(json.dumps({
                    "pan_trim_deg": round(pan_trim_deg, 2),
                    "tilt_trim_deg": round(tilt_trim_deg, 2),
                    "home_pan_mod360": round(gimbal.home_pan % 360.0, 3),
                    "home_tilt_mod360": round(gimbal.home_tilt % 360.0, 3),
                }, indent=2))
                status_note = f"SAVED trim=({pan_trim_deg:+.2f}°, {tilt_trim_deg:+.2f}°) -> {trim_path.name}"
                print(status_note)
            elif key == ord("c"):
                shot_idx += 1
                out_dir = ROOT / "outputs" / "recordings"
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out_p = out_dir / f"boresight_verify_{stamp}_{shot_idx}.jpg"
                cv2.imwrite(str(out_p), canvas)
                status_note = f"Captured static boresight proof -> {out_p.name}"
                print(status_note)
    finally:
        gimbal.stop()
        configure_b0332_trigger(uvc_targets, False, args.exp)
        if elp is not None:
            elp.stop()
        stereo.stop()
        if pico is not None:
            pico.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
