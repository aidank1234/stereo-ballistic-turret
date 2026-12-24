#!/usr/bin/env python3
"""
Interactive Arducam B0332 (OV9281) Hardware-Sync & Threaded Zero-Skew Stereo Tester for macOS.

Fixes macOS AVFoundation multi-frame buffer skew by running one dedicated reader thread per
camera (draining buffers continuously with microsecond arrival timestamps) and matching pairs
strictly by minimum arrival skew |t_L - t_R|.

Usage:
  .venv/bin/python src/stereo_sync_capture.py --list
  .venv/bin/python src/stereo_sync_capture.py --cam 0
  .venv/bin/python src/stereo_sync_capture.py --dual --left 0 --right 1

Interactive keys inside preview window:
  t : Toggle Arducam B0332 External Hardware Trigger Mode (auto-sets Pico W to safe 80 Hz -> 0 dropped pulses!)
  p : Pause / Resume Pico W GP15 trigger pulse over USB serial (proves 0 FPS <-> synced FPS!)
  f : Freeze / Unfreeze display on the current timestamp-matched pair (clean stopwatch check!)
  s : Save current side-by-side frame PNG to `outputs/sync_snapshots/`
  1 / 5 / 6 / 8 / 9 / 0 : Set Pico W trigger rate to 10 / 50 / 60 / 80 / 90 / 100 Hz
  - / + : Decrease / Increase manual exposure time (0.1 ms steps)
  q : Quit (automatically restores cameras to normal free-run mode)
"""
from __future__ import annotations

import argparse
import collections
import glob
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UVC_UTIL = ROOT / "tools" / "bin" / "uvc-util"


def find_uvc_util() -> Optional[Path]:
    if UVC_UTIL.exists():
        return UVC_UTIL
    return None


def list_uvc_devices() -> list[dict]:
    bin_path = find_uvc_util()
    if not bin_path:
        return []
    r = subprocess.run([str(bin_path), "--list-devices"], capture_output=True, text=True)
    devices = []
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*(\d+)\s+0x([0-9a-fA-F]+):0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s+(.+?)\s*$", line)
        if m:
            devices.append({
                "uvc_index": int(m.group(1)),
                "vid": m.group(2),
                "pid": m.group(3),
                "location": m.group(4),
                "name": m.group(5),
            })
    return devices


def set_uvc_control(uvc_index: int, control: str, value: str) -> tuple[bool, str]:
    bin_path = find_uvc_util()
    if not bin_path:
        return False, "uvc-util binary not found"
    r = subprocess.run(
        [str(bin_path), "-I", str(uvc_index), "-s", f"{control}={value}"],
        capture_output=True,
        text=True,
    )
    ok = (r.returncode == 0)
    return ok, (r.stdout + r.stderr).strip()


def configure_b0332_trigger(
    uvc_indices: list[int],
    enable_trigger: bool,
    exposure_abs: int = 15,
    contrast: int = 36,
    brightness: int = 16,
    gamma: int = 100,
) -> None:
    """
    Flip Arducam B0332 between Free-Run and External Hardware Trigger Mode via macOS uvc-util.
    Manual exposure (`auto-exposure-mode=1`) is required before enabling external trigger mode!
    Toggles exposure & gain through a dummy value first so macOS UVC always flushes the
    register to the sensor rather than no-oping a cached value.
    """
    for idx in uvc_indices:
        if enable_trigger:
            set_uvc_control(idx, "auto-exposure-priority", "0")
            set_uvc_control(idx, "auto-exposure-mode", "1")
            dummy_exp = max(1, int(exposure_abs) - 1) if int(exposure_abs) > 1 else 2
            set_uvc_control(idx, "exposure-time-abs", str(dummy_exp))
            set_uvc_control(idx, "exposure-time-abs", str(exposure_abs))
            set_uvc_control(idx, "gain", "0")
            set_uvc_control(idx, "gain", "100")
            set_uvc_control(idx, "gamma", str(gamma))
            set_uvc_control(idx, "contrast", str(contrast))
            set_uvc_control(idx, "brightness", str(brightness))
            ok, msg = set_uvc_control(idx, "auto-exposure-priority", "1")
            print(
                f"[UVC #{idx}] Trigger Mode ON (exp={exposure_abs}, gain=100, "
                f"gamma={gamma}, contrast={contrast}, bright={brightness}): ok={ok} {msg}"
            )
        else:
            ok, msg = set_uvc_control(idx, "auto-exposure-priority", "0")
            set_uvc_control(idx, "gamma", "100")
            set_uvc_control(idx, "contrast", "32")
            set_uvc_control(idx, "brightness", "0")
            set_uvc_control(idx, "auto-exposure-mode", "8")
            print(f"[UVC #{idx}] Trigger Mode OFF (free-run): ok={ok} {msg}")


def open_pico_serial():
    try:
        import serial
        import serial.tools.list_ports as lp
    except ImportError:
        return None
    # Match Raspberry Pi / Waveshare Pico W explicitly by VID 0x2E8A so we NEVER
    # accidentally open an ElmueSoft Slcan CAN adapter (VID 0x16D0) on /dev/cu.usbmodem*!
    pico_ports = [p.device for p in sorted(lp.comports(), key=lambda x: x.device) if p.vid == 0x2E8A]
    if not pico_ports:
        # Fallback: any usbmodem port that is NOT ElmueSoft (0x16D0)
        pico_ports = [
            p.device for p in sorted(lp.comports(), key=lambda x: x.device)
            if "usbmodem" in p.device and p.vid != 0x16D0
        ]
    if not pico_ports:
        return None
    try:
        ser = serial.Serial(pico_ports[0], 115200, timeout=0.05)
        print(f"Connected to Pico W sync controller on {pico_ports[0]}")
        return ser
    except Exception as e:
        print(f"Note: could not open Pico W port {pico_ports[0]}: {e}")
        return None


def send_pico_cmd(ser, cmd: str) -> str:
    if ser is None:
        return "(Pico W not connected over USB)"
    try:
        ser.reset_input_buffer()
        ser.write((cmd.strip() + "\n").encode("utf-8"))
        time.sleep(0.03)
        return ser.readline().decode("utf-8", errors="ignore").strip()
    except Exception as e:
        return f"(serial err: {e})"


def open_b0332(cam_idx: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
    cap.set(cv2.CAP_PROP_FPS, 100)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class ThreadedCamera:
    """Dedicated background reader that continuously drains macOS AVFoundation with arrival timestamps."""

    def __init__(self, cam_idx: int, history: int = 6):
        self.cam_idx = cam_idx
        self.cap = open_b0332(cam_idx)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ring: collections.deque[tuple[int, float, np.ndarray]] = collections.deque(maxlen=history)
        self._fps_times: collections.deque[float] = collections.deque(maxlen=200)
        self._seq = 0
        self._thread: Optional[threading.Thread] = None

    @property
    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def start(self) -> "ThreadedCamera":
        if not self.is_opened:
            raise RuntimeError(f"Could not open OpenCV camera index {self.cam_idx}")
        self._thread = threading.Thread(target=self._loop, name=f"cam-{self.cam_idx}", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.001)
                continue
            now = time.perf_counter()
            with self._lock:
                self._seq += 1
                self._ring.append((self._seq, now, frame))
                self._fps_times.append(now)

    def snapshot_ring(self) -> list[tuple[int, float, np.ndarray]]:
        with self._lock:
            return list(self._ring)

    def latest(self) -> Optional[tuple[int, float, np.ndarray]]:
        with self._lock:
            return self._ring[-1] if self._ring else None

    def fps(self) -> float:
        now = time.perf_counter()
        with self._lock:
            while self._fps_times and (now - self._fps_times[0]) > 1.0:
                self._fps_times.popleft()
            return float(len(self._fps_times))

    def clear_history(self) -> None:
        with self._lock:
            self._ring.clear()
            self._fps_times.clear()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        self.cap.release()


class SyncedStereoCapture:
    """
    Pairs frames from two ThreadedCamera instances strictly by minimum USB arrival skew |t_L - t_R|.
    Eliminates macOS AVFoundation multi-frame backlog and prevents 1-frame stagger when one camera
    arrives a millisecond before the other!
    """

    def __init__(self, left_idx: int, right_idx: int, max_skew_ms: float = 8.0):
        self.left = ThreadedCamera(left_idx)
        self.right = ThreadedCamera(right_idx)
        self.max_skew_s = max_skew_ms / 1000.0
        self._last_pair_seq = (0, 0)
        self._pair_times: collections.deque[float] = collections.deque(maxlen=200)
        self.last_skew_ms: float = 0.0

    def start(self) -> "SyncedStereoCapture":
        self.left.start()
        self.right.start()
        return self

    def clear(self) -> None:
        self.left.clear_history()
        self.right.clear_history()
        self._pair_times.clear()

    def get_pair(self, require_new: bool = True) -> Optional[tuple[np.ndarray, np.ndarray, float, float]]:
        """
        Returns (frame_L, frame_R, t_mid_s, skew_ms) for the newest pair with |t_L - t_R| <= max_skew_s,
        or None if no fresh matched pair is ready yet.
        """
        ring_l = self.left.snapshot_ring()
        ring_r = self.right.snapshot_ring()
        if not ring_l or not ring_r:
            return None

        best = None
        best_skew = float("inf")
        # Search newest-first so we always pick the freshest synchronized pair!
        for sl, tl, fl in reversed(ring_l):
            for sr, tr, fr in reversed(ring_r):
                if require_new and (sl <= self._last_pair_seq[0] or sr <= self._last_pair_seq[1]):
                    continue
                skew = abs(tl - tr)
                if skew <= self.max_skew_s:
                    # Prefer the newest pair first; break ties by smallest skew
                    if best is None or (tl + tr) > (best[1] + best[4]) + 0.002 or (
                        abs((tl + tr) - (best[1] + best[4])) <= 0.002 and skew < best_skew
                    ):
                        best = (sl, tl, fl, sr, tr, fr)
                        best_skew = skew

        if best is None:
            return None

        sl, tl, fl, sr, tr, fr = best
        self._last_pair_seq = (sl, sr)
        t_mid = 0.5 * (tl + tr)
        skew_ms = (tl - tr) * 1000.0
        self.last_skew_ms = skew_ms
        self._pair_times.append(t_mid)
        return fl, fr, t_mid, skew_ms

    def pair_fps(self) -> float:
        now = time.perf_counter()
        while self._pair_times and (now - self._pair_times[0]) > 1.0:
            self._pair_times.popleft()
        return float(len(self._pair_times))

    def stop(self) -> None:
        self.left.stop()
        self.right.stop()


def probe_opencv_cameras(max_idx: int = 6) -> list[dict]:
    found = []
    for i in range(max_idx):
        cap = open_b0332(i)
        if not cap.isOpened():
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            found.append({
                "cv_index": i,
                "shape": list(frame.shape),
                "fps_reported": round(float(cap.get(cv2.CAP_PROP_FPS)), 1),
            })
        cap.release()
    return found


def find_arducam_uvc_indices() -> list[int]:
    devs = list_uvc_devices()
    arducams = [d["uvc_index"] for d in devs if "arducam" in d["name"].lower() or "ov9281" in d["name"].lower() or "usb camera" in d["name"].lower()]
    return arducams if arducams else [d["uvc_index"] for d in devs]


def _to_bgr_half(f: np.ndarray) -> np.ndarray:
    if f.ndim == 2:
        f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    return cv2.resize(f, (640, 400))


def run_preview(cam_indices: list[int], start_trigger: bool, exposure_abs: int, trigger_hz: int = 80) -> None:
    uvc_devs = list_uvc_devices()
    print("UVC devices:", uvc_devs)
    uvc_targets = find_arducam_uvc_indices()
    pico = open_pico_serial()

    dual = len(cam_indices) == 2
    stereo: Optional[SyncedStereoCapture] = None
    single: Optional[ThreadedCamera] = None

    if dual:
        stereo = SyncedStereoCapture(cam_indices[0], cam_indices[1], max_skew_ms=8.0).start()
    else:
        single = ThreadedCamera(cam_indices[0]).start()

    trigger_on = False
    pico_on = True
    pico_hz = trigger_hz
    exp = exposure_abs
    frozen = False

    if pico is not None:
        resp = send_pico_cmd(pico, f"RATE,{pico_hz}")
        print(f"Pico W initial rate -> {pico_hz} Hz: {resp}")

    if start_trigger:
        configure_b0332_trigger(uvc_targets, True, exp)
        trigger_on = True

    print(
        "\nControls: [t] toggle trigger | [p] pause/resume Pico | [f] freeze/unfreeze frame | "
        "[s] save PNG | [1/5/6/8/9/0] 10/50/60/80/90/100 Hz | [-/+] exp | [q] quit\n"
    )

    last_frames = [np.zeros((400, 640, 3), dtype=np.uint8) for _ in cam_indices]
    last_skew_ms = 0.0
    last_draw = 0.0
    last_single_seq = 0
    canvas = np.hstack(last_frames) if dual else last_frames[0].copy()

    try:
        while True:
            now = time.perf_counter()

            if not frozen:
                if dual and stereo is not None:
                    pair = stereo.get_pair(require_new=True)
                    if pair is not None:
                        fl, fr, _, skew_ms = pair
                        last_frames[0] = _to_bgr_half(fl)
                        last_frames[1] = _to_bgr_half(fr)
                        last_skew_ms = skew_ms
                elif single is not None:
                    item = single.latest()
                    if item is not None and item[0] != last_single_seq:
                        last_single_seq = item[0]
                        last_frames[0] = _to_bgr_half(item[2])

            if (now - last_draw) < 0.030:
                time.sleep(0.002)
                continue
            last_draw = now

            canvas = np.hstack(last_frames) if dual else last_frames[0].copy()
            mode_str = "EXT TRIGGER" if trigger_on else "FREE-RUN"
            pico_str = f"PICO: {'ON ' + str(pico_hz) + 'Hz' if pico_on else 'PAUSED (0Hz)'}" if pico else "PICO: no USB"

            if dual and stereo is not None:
                fps_l = stereo.left.fps()
                fps_r = stereo.right.fps()
                fps_p = stereo.pair_fps()
                stat = f"PAIR:{fps_p:4.0f} (L:{fps_l:3.0f} R:{fps_r:3.0f}) | dt={last_skew_ms:+4.1f}ms"
                ok_fps = fps_p >= 8
            else:
                fps_s = single.fps() if single else 0.0
                stat = f"FPS:{fps_s:5.1f}"
                ok_fps = fps_s >= 8

            freeze_tag = " [FROZEN]" if frozen else ""
            color = (0, 220, 255) if frozen else ((0, 255, 120) if ok_fps else (0, 80, 255))
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (15, 23, 42), -1)
            cv2.putText(
                canvas,
                f"{stat} | {mode_str} | {pico_str} | EXP={exp}{freeze_tag}",
                (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "[t] trigger  [p] pause Pico  [f] freeze  [s] save PNG  [1/5/6/8/9/0] Hz  [-/+] exp  [q] quit",
                (12, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 200, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Arducam B0332 Hardware-Sync Tester", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("f"):
                frozen = not frozen
                print("Display FROZEN on matched pair." if frozen else "Display LIVE.")
            elif key == ord("s"):
                snap_dir = ROOT / "outputs" / "sync_snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                out_p = snap_dir / f"sync_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(out_p), canvas)
                print(f"Saved snapshot -> {out_p}")
            elif key == ord("t"):
                trigger_on = not trigger_on
                if trigger_on and pico is not None:
                    # Drop from 100 Hz to 80 Hz automatically so B0332 never skips every 2nd pulse!
                    if pico_hz > 85:
                        pico_hz = 80
                    pico_on = True
                    print("Pico W:", send_pico_cmd(pico, f"RATE,{pico_hz}"))
                configure_b0332_trigger(uvc_targets, trigger_on, exp)
                if stereo:
                    stereo.clear()
                elif single:
                    single.clear_history()
            elif key == ord("p"):
                pico_on = not pico_on
                resp = send_pico_cmd(pico, "ON" if pico_on else "OFF")
                print("Pico W:", resp)
                if pico_on:
                    if stereo:
                        stereo.clear()
                    elif single:
                        single.clear_history()
            elif key in (ord("1"), ord("5"), ord("6"), ord("8"), ord("9"), ord("0")):
                hz_map = {ord("1"): 10, ord("5"): 50, ord("6"): 60, ord("8"): 80, ord("9"): 90, ord("0"): 100}
                pico_on, pico_hz = True, hz_map[key]
                print("Pico W:", send_pico_cmd(pico, f"RATE,{pico_hz}"))
                if stereo:
                    stereo.clear()
                elif single:
                    single.clear_history()
            elif key in (ord("-"), ord("_")):
                exp = max(1, exp - 5)
                for idx in uvc_targets:
                    set_uvc_control(idx, "auto-exposure-mode", "1")
                    set_uvc_control(idx, "exposure-time-abs", str(exp))
                print(f"Exposure -> {exp}")
            elif key in (ord("="), ord("+")):
                exp = min(500, exp + 5)
                for idx in uvc_targets:
                    set_uvc_control(idx, "auto-exposure-mode", "1")
                    set_uvc_control(idx, "exposure-time-abs", str(exp))
                print(f"Exposure -> {exp}")
    finally:
        if trigger_on:
            configure_b0332_trigger(uvc_targets, False, exp)
        if stereo:
            stereo.stop()
        if single:
            single.stop()
        if pico:
            pico.close()
        cv2.destroyAllWindows()


def main() -> int:
    ap = argparse.ArgumentParser(description="Arducam B0332 Threaded Hardware-Sync Tester")
    ap.add_argument("--list", action="store_true", help="List all UVC & OpenCV cameras and exit")
    ap.add_argument("--cam", type=int, default=0, help="Single camera OpenCV index (default 0)")
    ap.add_argument("--dual", action="store_true", help="Preview two stereo cameras side-by-side")
    ap.add_argument("--left", type=int, default=0, help="Left camera index for --dual")
    ap.add_argument("--right", type=int, default=1, help="Right camera index for --dual")
    ap.add_argument("--trigger", action="store_true", help="Start directly in External Hardware Trigger mode")
    ap.add_argument("--hz", type=int, default=80, help="Initial Pico W trigger rate in Hz (default 80)")
    ap.add_argument("--exp", type=int, default=15, help="Initial manual exposure value in 0.1ms (default 15 = 1.5ms)")
    args = ap.parse_args()

    if args.list:
        print("=== macOS uvc-util devices ===")
        devs = list_uvc_devices()
        for d in devs:
            print(" ", d)
            r = subprocess.run([str(UVC_UTIL), "-I", str(d["uvc_index"]), "-c"], capture_output=True, text=True)
            print("   controls:", ", ".join(line.strip() for line in r.stdout.splitlines() if line.strip()))
        print("\n=== OpenCV camera indices ===")
        for c in probe_opencv_cameras():
            print(" ", c)
        print("\n=== Pico W serial ports ===")
        print(" ", glob.glob("/dev/cu.usbmodem*"))
        return 0

    cams = [args.left, args.right] if args.dual else [args.cam]
    run_preview(cams, start_trigger=args.trigger, exposure_abs=args.exp, trigger_hz=args.hz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
