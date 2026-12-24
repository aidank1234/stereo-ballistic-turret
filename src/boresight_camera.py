#!/usr/bin/env python3
"""
ELP AR0234 Color Global-Shutter USB 3.0 Zoom Camera (#3) Bring-Up & Manual Focus Helper.

Features:
  - Lists UVC devices + OpenCV indices so you immediately spot the ELP AR0234
  - Dedicated background reader thread to measure TRUE delivered hardware FPS (not GUI-throttled)
  - Live center boresight crosshair + real-time sharpness/focus meter (Laplacian variance)
    to dial in the 2.8–12 mm manual CS zoom & focus rings cleanly!

Usage:
  .venv/bin/python src/boresight_camera.py --list
  .venv/bin/python src/boresight_camera.py --cam 0

Keys inside preview window:
  1 : 1920x1200 (requests 120 FPS)
  2 : 1280x720  (requests 200 FPS)
  3 : 1920x1080 (requests 120 FPS)
  r : Reset peak focus bar (press after changing zoom ring)
  s : Save snapshot PNG to outputs/elp_snapshots/
  q : Quit
"""
from __future__ import annotations

import argparse
import collections
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.stereo_sync_capture import list_uvc_devices


class ElpReader:
    def __init__(self, cam_idx: int, width: int, height: int, req_fps: int):
        self.cam_idx = cam_idx
        self.width = width
        self.height = height
        self.req_fps = req_fps
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_t: float = 0.0
        self._times: collections.deque[float] = collections.deque(maxlen=400)
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "ElpReader":
        cap = cv2.VideoCapture(self.cam_idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cam_idx)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.cam_idx}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        self.cap = cap
        self._thread = threading.Thread(target=self._loop, name=f"elp-{self.cam_idx}", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        assert self.cap is not None
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.001)
                continue
            now = time.perf_counter()
            with self._lock:
                self._frame = frame
                self._frame_t = now
                self._times.append(now)

    def latest(self) -> tuple[Optional[np.ndarray], float]:
        now = time.perf_counter()
        with self._lock:
            while self._times and (now - self._times[0]) > 1.0:
                self._times.popleft()
            f = None if self._frame is None else self._frame.copy()
            return f, float(len(self._times))

    def latest_with_ts(self) -> tuple[Optional[np.ndarray], float, float]:
        now = time.perf_counter()
        with self._lock:
            while self._times and (now - self._times[0]) > 1.0:
                self._times.popleft()
            f = None if self._frame is None else self._frame.copy()
            return f, float(len(self._times)), self._frame_t

    def actual_info(self) -> tuple[int, int, float]:
        if self.cap is None:
            return 0, 0, 0.0
        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            round(float(self.cap.get(cv2.CAP_PROP_FPS)), 1),
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self.cap is not None:
            self.cap.release()


def list_all_cameras(max_idx: int = 6) -> None:
    print("=== macOS uvc-util USB cameras ===")
    devs = list_uvc_devices()
    if not devs:
        print("  (none found)")
    for d in devs:
        print(f"  UVC #{d['uvc_index']}: {d['vid']}:{d['pid']}  {d['name']}")

    print("\n=== OpenCV camera indices ===")
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            continue
        ok, frame = False, None
        for _ in range(6):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if ok and frame is not None:
            h, w = frame.shape[:2]
            ch = frame.shape[2] if frame.ndim == 3 else 1
            # Check if color vs monochrome (Arducam B0332 has R==G==B)
            is_color = False
            if ch == 3:
                diff = float(np.mean(np.abs(frame[:, :, 0].astype(np.int16) - frame[:, :, 2].astype(np.int16))))
                is_color = diff > 2.5
            print(
                f"  --cam {i}: {w}x{h} | {'COLOR' if is_color else 'MONO'} | "
                f"fps_reported={cap.get(cv2.CAP_PROP_FPS):.1f}"
            )
        cap.release()


def compute_focus_score(frame: np.ndarray) -> float:
    h, w = frame.shape[:2]
    # Center 30% ROI where you aim at a crisp target (text / checkerboard / wall edge)
    y0, y1 = int(h * 0.35), int(h * 0.65)
    x0, x1 = int(w * 0.35), int(w * 0.65)
    roi = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> int:
    ap = argparse.ArgumentParser(description="ELP AR0234 Color Zoom Camera Bring-Up & Focus Helper")
    ap.add_argument("--list", action="store_true", help="List connected cameras and exit")
    ap.add_argument("--cam", type=int, default=0, help="OpenCV camera index for ELP AR0234")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--fps", type=int, default=120)
    args = ap.parse_args()

    if args.list:
        list_all_cameras()
        return 0

    modes = {
        ord("1"): (1920, 1200, 120),
        ord("2"): (1280, 720, 200),
        ord("3"): (1920, 1080, 120),
    }

    reader = ElpReader(args.cam, args.width, args.height, args.fps).start()
    peak_focus = 1.0
    last_draw = 0.0
    print("ELP AR0234 Preview running! Keys: [1] 1920x1200 | [2] 1280x720 | [3] 1920x1080 | [r] reset focus bar | [s] save | [q] quit")

    try:
        while True:
            now = time.perf_counter()
            if (now - last_draw) < 0.030:
                time.sleep(0.005)
                continue
            last_draw = now

            frame, real_fps = reader.latest()
            if frame is None:
                if (cv2.waitKey(10) & 0xFF) == ord("q"):
                    break
                continue

            h, w = frame.shape[:2]
            focus = compute_focus_score(frame)
            if focus > peak_focus:
                peak_focus = focus

            # Display scaled cleanly to ~1100 px wide on MacBook screen
            scale = min(1.0, 1100.0 / float(w))
            vis = cv2.resize(frame, (int(w * scale), int(h * scale)))
            vh, vw = vis.shape[:2]

            # Center focus ROI box & boresight crosshair
            rx0, rx1 = int(vw * 0.35), int(vw * 0.65)
            ry0, ry1 = int(vh * 0.35), int(vh * 0.65)
            cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (0, 220, 255), 1)
            cx, cy = vw // 2, vh // 2
            cv2.line(vis, (cx - 24, cy), (cx + 24, cy), (0, 255, 120), 1)
            cv2.line(vis, (cx, cy - 24), (cx, cy + 24), (0, 255, 120), 1)

            # HUD bar + sharpness meter
            cv2.rectangle(vis, (0, 0), (vw, 54), (15, 23, 42), -1)
            pct = min(1.0, focus / max(1.0, peak_focus))
            bar_w = int(200 * pct)
            bar_col = (0, 255, 120) if pct > 0.85 else (0, 200, 255)
            cv2.rectangle(vis, (vw - 220, 12), (vw - 20, 30), (50, 60, 80), -1)
            cv2.rectangle(vis, (vw - 220, 12), (vw - 220 + bar_w, 30), bar_col, -1)

            cv2.putText(
                vis,
                f"ELP AR0234 (--cam {args.cam}) | {w}x{h} | REAL FPS: {real_fps:5.1f} | FOCUS: {focus:6.0f} (peak {peak_focus:5.0f})",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 140),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                "[1] 1920x1200  [2] 1280x720  [3] 1920x1080  [r] reset peak focus  [s] save PNG  [q] quit",
                (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (180, 200, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("ELP AR0234 Camera #3 (Focus & FPS Tester)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                peak_focus = max(1.0, focus)
                print("Reset peak focus meter.")
            elif key == ord("s"):
                out_dir = ROOT / "outputs" / "elp_snapshots"
                out_dir.mkdir(parents=True, exist_ok=True)
                p = out_dir / f"elp_{w}x{h}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(p), frame)
                print(f"Saved full-res snapshot -> {p}")
            elif key in modes:
                nw, nh, nfps = modes[key]
                print(f"Switching mode -> {nw}x{nh} @ req {nfps} FPS...")
                reader.stop()
                reader = ElpReader(args.cam, nw, nh, nfps).start()
                peak_focus = 1.0
                time.sleep(0.2)
                aw, ah, af = reader.actual_info()
                print(f"Negotiated: {aw}x{ah}, reported_fps={af}")
    finally:
        reader.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
