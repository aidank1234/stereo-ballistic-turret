#!/usr/bin/env python3
"""
Interactive Dual-Camera Stereo Checkerboard Calibrator for Arducam B0332 (1280x800).

Uses `SyncedStereoCapture` (zero-skew threaded capture) + HANDS-FREE AUTO-CAPTURE with audio chime!
Stand 1.5–3 m in front of the tripod, hold your cardboard-backed checkerboard steady for ~0.5 s at
varied angles/heights/distances, listen for the macOS "Pop" chime on each capture, then press 's'!

Matches `docs/reference/STEREO_CHECKERBOARD_9x6_25mm.pdf`:
  - 9 x 6 inner corners (10 x 7 squares)
  - 25.000 mm (0.025 m) nominal square size (pass `--square-mm <calipered>` if printer scaled it!)
  - Expected stereo baseline on our +28 deg pods flush to 610 mm bar: ~531–532 mm

Usage:
  .venv/bin/python src/calibrate_stereo.py --left 0 --right 1 --trigger
  .venv/bin/python src/calibrate_stereo.py --left 0 --right 1 --trigger --square-mm 25.0

Controls:
  a     : Toggle hands-free Auto-Capture (ON by default! Steady ~0.5s + moved from last pose)
  SPACE : Manual capture immediately
  s     : Solve stereo calibration & save `outputs/stereo_calibration.json` (need >= 10 pairs, 20-25 ideal)
  d     : Delete last captured pair
  q     : Quit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.stereo_sync_capture import (
    SyncedStereoCapture,
    configure_b0332_trigger,
    find_arducam_uvc_indices,
    open_pico_serial,
    send_pico_cmd,
)


def play_chime(sound: str = "/System/Library/Sounds/Pop.aiff") -> None:
    try:
        subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def solve_and_save(
    img_size: tuple[int, int],
    objpoints: list[np.ndarray],
    imgpoints_l: list[np.ndarray],
    imgpoints_r: list[np.ndarray],
    pattern: tuple[int, int],
    square_m: float,
    mount_pitch_deg: float,
    out_path: Path,
) -> dict:
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, img_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, img_size, None, None)

    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_l,
        imgpoints_r,
        K1,
        D1,
        K2,
        D2,
        img_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, img_size, R, T, alpha=0.0
    )

    baseline_m = float(np.linalg.norm(T))
    swapped_warning = bool(T[0, 0] > 0)

    calib = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_size": list(img_size),
        "pattern_inner_corners": list(pattern),
        "square_size_m": square_m,
        "mount_pitch_deg": mount_pitch_deg,
        "pairs_used": len(objpoints),
        "rms_left_px": round(float(rms_l), 4),
        "rms_right_px": round(float(rms_r), 4),
        "rms_stereo_px": round(float(rms_stereo), 4),
        "baseline_m": round(baseline_m, 5),
        "baseline_mm": round(baseline_m * 1000.0, 2),
        "left_right_possibly_swapped": swapped_warning,
        "f_rectified_px": round(float(P1[0, 0]), 3),
        "cx_rectified": round(float(P1[0, 2]), 3),
        "cy_rectified": round(float(P1[1, 2]), 3),
        "K1": K1.tolist(),
        "D1": D1.tolist(),
        "K2": K2.tolist(),
        "D2": D2.tolist(),
        "R": R.tolist(),
        "T": T.tolist(),
        "R1": R1.tolist(),
        "R2": R2.tolist(),
        "P1": P1.tolist(),
        "P2": P2.tolist(),
        "Q": Q.tolist(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calib, indent=2))
    return calib


def main() -> int:
    ap = argparse.ArgumentParser(description="Hands-Free Dual-Camera Stereo Calibrator (9x6, 25 mm)")
    ap.add_argument("--left", type=int, default=0, help="Left B0332 camera index")
    ap.add_argument("--right", type=int, default=1, help="Right B0332 camera index")
    ap.add_argument("--cols", type=int, default=9, help="Inner checkerboard corners across (default 9)")
    ap.add_argument("--rows", type=int, default=6, help="Inner checkerboard corners down (default 6)")
    ap.add_argument("--square-mm", type=float, default=25.0, help="Exact printed square size in mm (default 25.0)")
    ap.add_argument("--pitch-deg", type=float, default=28.0, help="Upward stereo pod tilt in deg (default 28.0)")
    ap.add_argument("--trigger", action="store_true", help="Enable Pico W hardware trigger mode (recommended)")
    ap.add_argument("--hz", type=int, default=60, help="Pico W trigger Hz when --trigger is used (default 60 = zero indoor flicker)")
    ap.add_argument("--exp", type=int, default=20, help="Manual exposure in 0.1ms units (default 20 = 2.0ms)")
    ap.add_argument("--target-pairs", type=int, default=25, help="Target number of calibration pairs (default 25)")
    ap.add_argument("--no-auto", action="store_true", help="Start with hands-free auto-capture OFF")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "stereo_calibration.json")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    square_m = args.square_mm / 1000.0
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m

    uvc_targets = find_arducam_uvc_indices()
    pico = open_pico_serial()
    trigger_on = False

    stereo = SyncedStereoCapture(args.left, args.right, max_skew_ms=10.0).start()
    if args.trigger:
        if pico is not None:
            print("Pico W:", send_pico_cmd(pico, f"RATE,{args.hz}"))
        configure_b0332_trigger(uvc_targets, True, args.exp)
        trigger_on = True

    objpoints: list[np.ndarray] = []
    imgpoints_l: list[np.ndarray] = []
    imgpoints_r: list[np.ndarray] = []
    subpix_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK

    auto_mode = not args.no_auto
    steady_since: Optional[float] = None
    steady_anchor_l: Optional[np.ndarray] = None
    last_cap_center_l: Optional[np.ndarray] = None
    last_cap_time = 0.0
    flash_until = 0.0
    img_size = (1280, 800)

    print(f"Ready! Hold your flat {args.cols}x{args.rows} ({args.square_mm:.2f} mm) checkerboard in view of BOTH cameras.")
    print("Hands-free AUTO-CAPTURE is ON: move to a new angle/position, hold still ~0.5 s, wait for the 'Pop' chime!")
    print("Keys: [a] toggle auto | [SPACE] manual capture | [s] solve & save | [d] undo | [q] quit")

    try:
        while True:
            pair = stereo.get_pair(require_new=True)
            if pair is None:
                time.sleep(0.005)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue

            fl, fr, _, skew_ms = pair
            now = time.perf_counter()
            gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY) if fl.ndim == 3 else fl
            gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            img_size = (gl.shape[1], gl.shape[0])

            # Detect on half-res for snappy live UI; refine on full-res when capturing!
            gl_s = cv2.resize(gl, (640, 400))
            gr_s = cv2.resize(gr, (640, 400))
            found_l, c_l = cv2.findChessboardCorners(gl_s, pattern, flags)
            found_r, c_r = cv2.findChessboardCorners(gr_s, pattern, flags)
            both = bool(found_l and found_r)

            vis_l = cv2.cvtColor(gl_s, cv2.COLOR_GRAY2BGR)
            vis_r = cv2.cvtColor(gr_s, cv2.COLOR_GRAY2BGR)

            # Draw subtle blue coverage dots of previously captured board centers so user covers whole frame
            for pts_l, pts_r in zip(imgpoints_l, imgpoints_r):
                ml = pts_l.reshape(-1, 2).mean(axis=0) * 0.5
                mr = pts_r.reshape(-1, 2).mean(axis=0) * 0.5
                cv2.circle(vis_l, (int(ml[0]), int(ml[1])), 5, (255, 190, 60), -1)
                cv2.circle(vis_r, (int(mr[0]), int(mr[1])), 5, (255, 190, 60), -1)

            if found_l:
                cv2.drawChessboardCorners(vis_l, pattern, c_l, found_l)
            if found_r:
                cv2.drawChessboardCorners(vis_r, pattern, c_r, found_r)

            # Check hands-free auto-capture state
            want_capture = False
            status_hint = "Move checkerboard into BOTH views"
            if both:
                cur_center_l = c_l.reshape(-1, 2).mean(axis=0)
                moved_enough = (
                    last_cap_center_l is None
                    or float(np.linalg.norm(cur_center_l - last_cap_center_l)) >= 38.0
                    or (now - last_cap_time) >= 4.0
                )
                if auto_mode:
                    if not moved_enough:
                        steady_since = None
                        steady_anchor_l = None
                        status_hint = "Captured! Move board to a NEW angle / spot"
                    else:
                        if steady_anchor_l is None or float(np.linalg.norm(cur_center_l - steady_anchor_l)) > 5.0:
                            steady_anchor_l = cur_center_l
                            steady_since = now
                        held_s = now - (steady_since or now)
                        if held_s >= 0.55 and (now - last_cap_time) >= 1.1:
                            want_capture = True
                        else:
                            pct = int(min(100, 100 * held_s / 0.55))
                            status_hint = f"HOLD STEADY... {pct}%"
                else:
                    status_hint = "LOCKED - PRESS SPACE!"
            else:
                steady_since = None
                steady_anchor_l = None

            canvas = np.hstack([vis_l, vis_r])
            if now < flash_until:
                cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (0, 255, 120), 10)
            bar_color = (20, 140, 60) if both else (30, 41, 59)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), bar_color, -1)
            auto_str = "AUTO:ON" if auto_mode else "AUTO:OFF"
            cv2.putText(
                canvas,
                f"Pairs: {len(objpoints)}/{args.target_pairs} | {auto_str} | dt={skew_ms:+4.1f}ms | {status_hint}",
                (14, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "[a] auto  [SPACE] capture  [s] solve & save  [d] undo  [q] quit",
                (14, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 235, 250),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Stereo Calibrator (Left | Right)", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("a"):
                auto_mode = not auto_mode
                steady_since = None
                print(f"Hands-free auto-capture -> {'ON' if auto_mode else 'OFF'}")
            elif key == ord(" ") and both:
                want_capture = True
            elif key == ord("d") and objpoints:
                objpoints.pop()
                imgpoints_l.pop()
                imgpoints_r.pop()
                last_cap_center_l = None
                print(f"Deleted last pair (now {len(objpoints)}).")
            elif key == ord("s"):
                if len(objpoints) < 10:
                    print(f"Need at least 10 pairs before solving (currently {len(objpoints)}).")
                    continue
                print(f"Solving stereo calibration from {len(objpoints)} pairs...")
                calib = solve_and_save(img_size, objpoints, imgpoints_l, imgpoints_r, pattern, square_m, args.pitch_deg, args.out)
                play_chime("/System/Library/Sounds/Glass.aiff")
                print("\n=== STEREO CALIBRATION COMPLETE ===")
                print(f"  Saved to      : {args.out}")
                print(f"  RMS Reproj Err: {calib['rms_stereo_px']:.3f} px  (target < 0.50 px)")
                print(f"  Left / Right  : {calib['rms_left_px']:.3f} px / {calib['rms_right_px']:.3f} px")
                print(f"  Measured Base : {calib['baseline_mm']:.1f} mm  (expected ~531–532 mm!)")
                print(f"  Rectified f   : {calib['f_rectified_px']:.1f} px")
                if calib["left_right_possibly_swapped"]:
                    print("  WARNING: T[0] > 0 -> Left & Right camera indices appear SWAPPED!")
                break

            if want_capture and both:
                full_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                ok1, cl_full = cv2.findChessboardCorners(gl, pattern, full_flags)
                ok2, cr_full = cv2.findChessboardCorners(gr, pattern, full_flags)
                if ok1 and ok2:
                    cl_full = np.ascontiguousarray(cl_full, dtype=np.float32)
                    cr_full = np.ascontiguousarray(cr_full, dtype=np.float32)
                    cv2.cornerSubPix(gl, cl_full, (11, 11), (-1, -1), subpix_crit)
                    cv2.cornerSubPix(gr, cr_full, (11, 11), (-1, -1), subpix_crit)
                    objpoints.append(objp)
                    imgpoints_l.append(cl_full.reshape(-1, 1, 2))
                    imgpoints_r.append(cr_full.reshape(-1, 1, 2))
                    last_cap_center_l = c_l.reshape(-1, 2).mean(axis=0).copy()
                    last_cap_time = now
                    steady_since = None
                    steady_anchor_l = None
                    flash_until = now + 0.30
                    play_chime("/System/Library/Sounds/Pop.aiff")
                    print(f"Captured pair #{len(objpoints)}/{args.target_pairs} (dt={skew_ms:+.1f} ms)!")
                    if len(objpoints) == args.target_pairs:
                        play_chime("/System/Library/Sounds/Hero.aiff")
                        print(f"Reached {args.target_pairs} pairs! Press 's' to solve & save (or keep capturing more).")
                else:
                    steady_since = None
                    print("Full-res corner check missed — hold steady and try again.")
    finally:
        if trigger_on:
            configure_b0332_trigger(uvc_targets, False, args.exp)
        stereo.stop()
        if pico:
            pico.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
