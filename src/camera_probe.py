#!/usr/bin/env python3
"""
Hardware Bring-Up Tool: Probe connected USB cameras on macOS
and run a live moving-target centroid overlay (press 'q' to quit, 'b' to reset background).
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.stereo_tracker.stereo import StationaryMotionDetector


def probe_cameras(max_idx: int = 6) -> list[dict]:
    found = []
    for idx in range(max_idx):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
        cap.set(cv2.CAP_PROP_FPS, 100)
        ok, frame = cap.read()
        if ok and frame is not None:
            found.append({
                "index": idx,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps_reported": round(float(cap.get(cv2.CAP_PROP_FPS)), 1),
            })
        cap.release()
    return found


def live_preview(cam_index: int = 0) -> None:
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
    cap.set(cv2.CAP_PROP_FPS, 100)

    det = StationaryMotionDetector(diff_thresh=25, min_area_px=15)
    t_prev = time.perf_counter()
    fps_ema = 0.0

    print(f"Live tracking on camera {cam_index}. Press 'b' to reset background, 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        d = det.detect(gray)

        now = time.perf_counter()
        fps = 1.0 / max(1e-4, now - t_prev)
        fps_ema = fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * fps
        t_prev = now

        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if d is not None:
            cv2.circle(vis, (int(round(d.u)), int(round(d.v))), 12, (0, 255, 0), 2)
            cv2.putText(vis, f"({d.u:.1f}, {d.v:.1f}) area={d.area_px:.0f}", (int(d.u) + 14, int(d.v)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(vis, f"FPS: {fps_ema:.1f}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        cv2.imshow(f"OV9281 Live Tracker (cam {cam_index})", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            det.reset_background(gray)
            print("Background reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("uvc-util installed:", bool(shutil.which("uvc-util")))
    cams = probe_cameras()
    print("Detected cameras:", cams)
    if "--preview" in sys.argv and cams:
        idx = int(sys.argv[sys.argv.index("--preview") + 1]) if len(sys.argv) > sys.argv.index("--preview") + 1 else cams[0]["index"]
        live_preview(idx)
