#!/usr/bin/env python3
"""
Live 80-90 FPS Hardware-Synced Dual-Camera Stereo 3D Target Tracker & Recorder (Phase 1 -> Phase 2).

Uses `SyncedStereoCapture` (dedicated capture thread per camera + strict USB arrival-timestamp pairing)
so macOS AVFoundation never introduces multi-frame skew between Left and Right eyes!

Uses `outputs/stereo_calibration.json` if present (full OpenCV stereo rectification),
or falls back gracefully to nominal B0332 +28 deg / 532 mm CAD geometry for instant testing.

Outputs live in Turret World Frame [X_fwd, Y_left, Z_up] (meters) + Pan/Tilt aim angles (deg)!

Usage:
  .venv/bin/python src/live_3d_tracker.py --left 0 --right 1 --trigger

Controls:
  t : Toggle External Hardware Trigger Mode (auto-sets Pico W to 80 Hz)
  b : Reset stationary background model
  r : Start / Stop synchronized CSV + video recording in `outputs/recordings/`
  q : Quit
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

from src.stereo_tracker.stereo import (
    StationaryMotionDetector,
    StereoRigConfig,
    triangulate_3d,
)
from src.stereo_sync_capture import (
    SyncedStereoCapture,
    configure_b0332_trigger,
    find_arducam_uvc_indices,
    open_pico_serial,
    send_pico_cmd,
)


def load_rectifier(calib_path: Path):
    if not calib_path.exists():
        print(f"Note: {calib_path} not found — using nominal +28 deg, 532 mm baseline, 2.8 mm lens (f=933 px).")
        cfg = StereoRigConfig(
            width_px=1280,
            height_px=800,
            f_px=933.3,          # Stock B0332 2.8 mm EFL / 0.003 mm pixel pitch
            baseline_m=0.532,    # Flush-mounted V3 stereo pods on 610 mm 2040 rail
            mount_pitch_deg=28.0,
            cx=640.0,
            cy=400.0,
            max_epipolar_err_px=12.0,  # Slightly looser before checkerboard calibration
            min_disparity_px=3.0,
            max_disparity_px=600.0,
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
        max_epipolar_err_px=max(6.0, float(d.get("rms_stereo_px", 1.0)) * 4.5),
        min_disparity_px=3.0,
        max_disparity_px=600.0,
    )
    print(f"Loaded calibration ({d['rms_stereo_px']} px RMS, baseline={d['baseline_mm']} mm, f={cfg.f_px:.1f} px)!")
    return cfg, (map1_l, map2_l), (map1_r, map2_r)


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Hardware-Synced 3D Stereo Tracker")
    ap.add_argument("--left", type=int, default=0)
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--calib", type=Path, default=ROOT / "outputs" / "stereo_calibration.json")
    ap.add_argument("--trigger", action="store_true", help="Enable Pico W hardware trigger mode on startup")
    ap.add_argument("--hz", type=int, default=80, help="Pico W trigger rate in Hz when --trigger is used (default 80)")
    ap.add_argument("--exp", type=int, default=15, help="Manual exposure in 0.1ms units (default 15 = 1.5ms)")
    ap.add_argument("--thresh", type=int, default=24, help="Motion difference threshold (default 24)")
    ap.add_argument("--min-area", type=float, default=16.0, help="Minimum blob area in px (default 16)")
    args = ap.parse_args()

    cfg, maps_l, maps_r = load_rectifier(args.calib)

    uvc_targets = find_arducam_uvc_indices()
    pico = open_pico_serial()
    trigger_on = False

    stereo = SyncedStereoCapture(args.left, args.right, max_skew_ms=8.0).start()
    if args.trigger:
        if pico is not None:
            print("Pico W:", send_pico_cmd(pico, f"RATE,{args.hz}"))
        configure_b0332_trigger(uvc_targets, True, args.exp)
        trigger_on = True

    det_l = StationaryMotionDetector(diff_thresh=args.thresh, min_area_px=args.min_area)
    det_r = StationaryMotionDetector(diff_thresh=args.thresh, min_area_px=args.min_area)

    recording = False
    csv_file = None
    csv_writer = None
    vid_writer = None

    prev_p: Optional[np.ndarray] = None
    prev_t: float = 0.0
    vel_ema = np.zeros(3)
    last_draw = 0.0
    last_gl: Optional[np.ndarray] = None
    last_gr: Optional[np.ndarray] = None
    last_dl = None
    last_dr = None
    last_p = None
    last_metrics = (0.0, 0.0, 0.0, 0.0, 0.0)

    print("Live 3D Stereo Tracker running! Keys: [t] trigger | [b] bg reset | [r] rec | [q] quit")
    try:
        while True:
            pair = stereo.get_pair(require_new=True)
            if pair is None:
                time.sleep(0.001)
            else:
                fl, fr, t_cap, skew_ms = pair
                gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY) if fl.ndim == 3 else fl
                gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr

                if maps_l is not None and maps_r is not None:
                    gl = cv2.remap(gl, maps_l[0], maps_l[1], cv2.INTER_LINEAR)
                    gr = cv2.remap(gr, maps_r[0], maps_r[1], cv2.INTER_LINEAR)

                dl = det_l.detect(gl)
                dr = det_r.detect(gr)
                p_world = triangulate_3d(dl, dr, cfg) if (dl is not None and dr is not None) else None

                speed_mps = 0.0
                pan_deg = 0.0
                tilt_deg = 0.0
                rng_m = 0.0
                if p_world is not None:
                    rng_m = float(np.linalg.norm(p_world))
                    pan_deg = math.degrees(math.atan2(p_world[1], p_world[0]))
                    horiz = math.hypot(p_world[0], p_world[1])
                    tilt_deg = math.degrees(math.atan2(p_world[2], max(1e-4, horiz)))
                    if prev_p is not None and 0.002 < (t_cap - prev_t) < 0.25:
                        v_inst = (p_world - prev_p) / (t_cap - prev_t)
                        vel_ema = 0.7 * vel_ema + 0.3 * v_inst
                        speed_mps = float(np.linalg.norm(vel_ema))
                    prev_p = p_world
                    prev_t = t_cap

                    if recording and csv_writer is not None:
                        csv_writer.writerow([
                            round(t_cap, 5),
                            round(p_world[0], 4), round(p_world[1], 4), round(p_world[2], 4),
                            round(rng_m, 4), round(pan_deg, 2), round(tilt_deg, 2),
                            round(speed_mps, 2), round(skew_ms, 2),
                            round(dl.u, 2), round(dl.v, 2), round(dr.u, 2), round(dr.v, 2),
                        ])

                last_gl, last_gr = gl, gr
                last_dl, last_dr = dl, dr
                last_p = p_world
                last_metrics = (rng_m, pan_deg, tilt_deg, speed_mps, skew_ms)

            now = time.perf_counter()
            if (now - last_draw) < 0.030 or last_gl is None or last_gr is None:
                continue
            last_draw = now

            fps = int(round(stereo.pair_fps()))
            rng_m, pan_deg, tilt_deg, speed_mps, skew_ms = last_metrics

            vis_l = cv2.cvtColor(cv2.resize(last_gl, (640, 400)), cv2.COLOR_GRAY2BGR)
            vis_r = cv2.cvtColor(cv2.resize(last_gr, (640, 400)), cv2.COLOR_GRAY2BGR)
            if last_dl is not None:
                cv2.circle(vis_l, (int(last_dl.u * 0.5), int(last_dl.v * 0.5)), 10, (0, 255, 100), 2)
            if last_dr is not None:
                cv2.circle(vis_r, (int(last_dr.u * 0.5), int(last_dr.v * 0.5)), 10, (0, 255, 100), 2)

            canvas = np.hstack([vis_l, vis_r])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 46), (15, 23, 42), -1)
            sync_tag = "SYNC" if trigger_on else "FREE"
            if last_p is not None:
                hud = (
                    f"{sync_tag} {fps:2d}FPS dt={skew_ms:+4.1f}ms | X={last_p[0]:4.2f}m Y={last_p[1]:+4.2f}m Z={last_p[2]:+4.2f}m "
                    f"| RNG={rng_m:4.2f}m | PAN={pan_deg:+5.1f} TILT={tilt_deg:+5.1f} | V={speed_mps:4.1f}m/s"
                )
                hud_col = (0, 255, 140)
            else:
                hud = f"{sync_tag} {fps:2d}FPS dt={skew_ms:+4.1f}ms | Waiting for moving target in BOTH views | [t] sync [b] bg [r] rec [q] quit"
                hud_col = (180, 200, 220)
            if recording:
                cv2.circle(canvas, (canvas.shape[1] - 24, 23), 8, (0, 0, 255), -1)
            cv2.putText(canvas, hud, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_col, 1, cv2.LINE_AA)
            cv2.imshow("Live 3D Stereo Tracker (Left | Right)", canvas)

            if recording and vid_writer is not None:
                vid_writer.write(canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("t"):
                trigger_on = not trigger_on
                if trigger_on and pico is not None:
                    print("Pico W:", send_pico_cmd(pico, f"RATE,{args.hz}"))
                configure_b0332_trigger(uvc_targets, trigger_on, args.exp)
                stereo.clear()
            elif key == ord("b"):
                det_l.reset_background(last_gl)
                det_r.reset_background(last_gr)
                prev_p = None
                print("Background reset.")
            elif key == ord("r"):
                if not recording:
                    rec_dir = ROOT / "outputs" / "recordings"
                    rec_dir.mkdir(parents=True, exist_ok=True)
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    csv_path = rec_dir / f"track_{stamp}.csv"
                    vid_path = rec_dir / f"stereo_{stamp}.mp4"
                    csv_file = open(csv_path, "w", newline="")
                    csv_writer = csv.writer(csv_file)
                    csv_writer.writerow(["t_s", "x_m", "y_m", "z_m", "range_m", "pan_deg", "tilt_deg", "speed_mps", "skew_ms", "uL", "vL", "uR", "vR"])
                    vid_writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 400))
                    recording = True
                    print(f"Recording started -> {csv_path.name} + {vid_path.name}")
                else:
                    recording = False
                    if csv_file:
                        csv_file.close()
                        csv_file = None
                    if vid_writer:
                        vid_writer.release()
                        vid_writer = None
                    print("Recording stopped & saved.")
    finally:
        if trigger_on:
            configure_b0332_trigger(uvc_targets, False, args.exp)
        if csv_file:
            csv_file.close()
        if vid_writer:
            vid_writer.release()
        stereo.stop()
        if pico:
            pico.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
