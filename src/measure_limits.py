#!/usr/bin/env python3
"""
100% PASSIVE, ZERO-TORQUE Boundary & Flat-Home Calibration Tool.
ONLY queries 0x92 multi-turn angles (NEVER enables or moves motors!).

Keys:
  [h] Capture FLAT & CENTERED HOME (0 deg pan, 0 deg tilt)
  [u] Capture MAX SAFE UPWARD TILT (mag ~10 mm shy of touching motor)
  [r] Capture RESTING-ON-MAG TILT (gun resting all the way back gently on mag)
  [d] Capture MIN SAFE DOWNWARD TILT
  [l] Capture MAX LEFT PAN (optional; defaults to +58 deg)
  [k] Capture MAX RIGHT PAN (optional; defaults to -58 deg)
  [s] Save measured home + boundaries to outputs/gimbal_limits.json & boresight_trim.json, then quit
  [q] Quit without saving
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.turret_control.rmd_x6 import ElmueSlcanTransport, RMDX6Driver


def wrap_delta(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def main() -> int:
    bus = ElmueSlcanTransport()
    m_pan = RMDX6Driver(bus, motor_id=1)
    m_tilt = RMDX6Driver(bus, motor_id=2)

    # Read initial angles (STRICTLY read-only 0x92; never enable or move!)
    p_raw = m_pan.read_multiturn_angle_deg()
    t_raw = m_tilt.read_multiturn_angle_deg()
    if p_raw is None or t_raw is None:
        print(f"ERROR: Could not read motors (pan={p_raw}, tilt={t_raw})")
        bus.shutdown()
        return 1

    # Optional ELP preview so user can eyeball dead-level horizon
    cap = cv2.VideoCapture(2)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(5):
            cap.read()

    home_pan: float | None = None
    home_tilt: float | None = None
    max_tilt_safe: float | None = None
    rest_tilt_deg: float | None = None
    min_tilt_safe: float | None = None
    max_pan_left: float = 58.0
    max_pan_right: float = -58.0
    pan_custom = False

    trim_path = ROOT / "outputs" / "boresight_trim.json"
    limits_path = ROOT / "outputs" / "gimbal_limits.json"
    old_trim = {}
    if trim_path.exists():
        try:
            old_trim = json.loads(trim_path.read_text())
        except Exception:
            pass

    win = "PASSIVE LIMIT SCANNER (MOTORS 0x80 OFF — ZERO TORQUE)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 980, 620)
    print("PASSIVE LIMIT SCANNER running (ZERO motor power).")
    print("  [h]=FLAT HOME | [u]=MAX SAFE UP TILT | [r]=RESTING ON MAG | [d]=MIN DOWN TILT | [l/k]=PAN L/R | [s]=SAVE & QUIT | [q]=QUIT")

    try:
        while True:
            p_new = m_pan.read_multiturn_angle_deg()
            t_new = m_tilt.read_multiturn_angle_deg()
            if p_new is not None:
                p_raw = p_new
            if t_new is not None:
                t_raw = t_new

            pan_rel = wrap_delta(p_raw - home_pan) if home_pan is not None else 0.0
            tilt_rel = wrap_delta(t_raw - home_tilt) if home_tilt is not None else 0.0

            # Build visual panel
            elp_img = None
            if cap.isOpened():
                ok, fr = cap.read()
                if ok and fr is not None:
                    elp_img = cv2.resize(fr, (640, 360))
                    # Draw level crosshair on ELP preview
                    cv2.line(elp_img, (0, 180), (640, 180), (0, 220, 255), 1)
                    cv2.line(elp_img, (320, 0), (320, 360), (0, 220, 255), 1)
                    cv2.circle(elp_img, (320, 180), 18, (0, 255, 120), 1)

            canvas = np.full((620, 980, 3), (18, 22, 30), dtype=np.uint8)
            cv2.rectangle(canvas, (0, 0), (980, 46), (22, 60, 34), -1)
            cv2.putText(
                canvas,
                "ZERO-TORQUE PASSIVE ENCODER SCANNER  (MOTORS COMPLETELY UNPOWERED / 0x80 OFF)",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (140, 255, 170),
                2,
                cv2.LINE_AA,
            )

            if elp_img is not None:
                canvas[64:424, 18:658] = elp_img
                cv2.rectangle(canvas, (18, 64), (658, 424), (70, 80, 95), 1)
                cv2.putText(canvas, "ELP BORESIGHT PREVIEW (use to eyeball flat & centered)", (24, 86),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, (18, 64), (658, 424), (50, 58, 70), 1)
                cv2.putText(canvas, "ELP preview unavailable (angles still live ->)", (130, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 175, 195), 1, cv2.LINE_AA)

            # Right telemetry column
            rx = 678
            cv2.putText(canvas, "LIVE ENCODERS", (rx, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 238, 248), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"PAN  mod360: {p_raw % 360.0:7.2f} deg", (rx, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 210, 235), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"TILT mod360: {t_raw % 360.0:7.2f} deg", (rx, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 210, 235), 1, cv2.LINE_AA)

            if home_pan is not None:
                cv2.putText(canvas, f"PAN  REL: {pan_rel:+6.2f} deg", (rx, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80, 240, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"TILT REL: {tilt_rel:+6.2f} deg", (rx, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80, 255, 140), 2, cv2.LINE_AA)
            else:
                cv2.putText(canvas, "Press [h] while holding", (rx, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 200, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "gun FLAT & CENTERED!", (rx, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 200, 255), 1, cv2.LINE_AA)

            # Captured checklist
            y = 258
            rows = [
                ("[h] Flat Home", f"P={home_pan%360:.2f} T={home_tilt%360:.2f}" if home_pan is not None else "PENDING", home_pan is not None),
                ("[u] Max Safe UP", f"{max_tilt_safe:+.2f} deg" if max_tilt_safe is not None else "PENDING", max_tilt_safe is not None),
                ("[r] Rest on Mag", f"{rest_tilt_deg:+.2f} deg" if rest_tilt_deg is not None else "PENDING", rest_tilt_deg is not None),
                ("[d] Min Safe DOWN", f"{min_tilt_safe:+.2f} deg" if min_tilt_safe is not None else "optional (-15)", min_tilt_safe is not None),
                ("[l/k] Pan L/R", f"{max_pan_right:+.1f}..{max_pan_left:+.1f} deg", pan_custom),
            ]
            for lbl, val, done in rows:
                col = (90, 245, 130) if done else (160, 175, 195)
                cv2.putText(canvas, lbl, (rx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"  {val}", (rx, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 250) if done else (115, 125, 140), 1, cv2.LINE_AA)
                y += 46

            # Bottom instruction bar
            cv2.rectangle(canvas, (18, 444), (962, 602), (28, 34, 46), -1)
            cv2.rectangle(canvas, (18, 444), (962, 602), (65, 78, 98), 1)
            lines = [
                "STEP 1: Hold gun DEAD-FLAT (0 deg) & CENTERED -> press [h]",
                "STEP 2: Tilt gun UP by hand until mag is ~10mm shy of motor -> press [u]",
                "STEP 3: Let gun rest gently all the way back on the mag -> press [r]",
                "STEP 4: (Optional) Tilt DOWN to safe min -> [d]  |  Pan L/R -> [l]/[k]",
                "STEP 5: Press [s] to SAVE exact limits & home, or [q] to cancel",
            ]
            for i, ln in enumerate(lines):
                c = (110, 250, 160) if i == 4 else (225, 232, 242)
                cv2.putText(canvas, ln, (34, 474 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, c, 1, cv2.LINE_AA)

            cv2.imshow(win, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                print("Cancelled without saving.")
                break
            elif key == ord("h"):
                home_pan = p_raw
                home_tilt = t_raw
                print(f"[HOME CAPTURED] pan_mod360={home_pan%360.0:.2f}, tilt_mod360={home_tilt%360.0:.2f}")
            elif key == ord("u") and home_tilt is not None:
                max_tilt_safe = wrap_delta(t_raw - home_tilt)
                print(f"[MAX SAFE UP TILT] {max_tilt_safe:+.2f} deg")
            elif key == ord("r") and home_tilt is not None:
                rest_tilt_deg = wrap_delta(t_raw - home_tilt)
                print(f"[RESTING ON MAG TILT] {rest_tilt_deg:+.2f} deg")
            elif key == ord("d") and home_tilt is not None:
                min_tilt_safe = wrap_delta(t_raw - home_tilt)
                print(f"[MIN SAFE DOWN TILT] {min_tilt_safe:+.2f} deg")
            elif key == ord("l") and home_pan is not None:
                max_pan_left = wrap_delta(p_raw - home_pan)
                pan_custom = True
                print(f"[MAX LEFT PAN] {max_pan_left:+.2f} deg")
            elif key == ord("k") and home_pan is not None:
                max_pan_right = wrap_delta(p_raw - home_pan)
                pan_custom = True
                print(f"[MAX RIGHT PAN] {max_pan_right:+.2f} deg")
            elif key == ord("s"):
                if home_pan is None or home_tilt is None or max_tilt_safe is None:
                    print("Please capture at least [h] Flat Home and [u] Max Safe UP tilt before saving!")
                    continue
                # Ensure sensible ordering and add clean safety buffer
                lo_t = float(min_tilt_safe) if min_tilt_safe is not None else -15.0
                hi_t = float(max_tilt_safe)
                if hi_t < lo_t:
                    lo_t, hi_t = hi_t, lo_t
                lo_p = min(max_pan_left, max_pan_right)
                hi_p = max(max_pan_left, max_pan_right)
                data = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "home_pan_mod360": round(home_pan % 360.0, 2),
                    "home_tilt_mod360": round(home_tilt % 360.0, 2),
                    "tilt_min_deg": round(lo_t, 2),
                    "tilt_max_deg": round(hi_t, 2),
                    "rest_tilt_deg": round(float(rest_tilt_deg), 2) if rest_tilt_deg is not None else None,
                    "pan_min_deg": round(lo_p, 2),
                    "pan_max_deg": round(hi_p, 2),
                    "cam_to_barrel_dz_m": 0.0745,
                }
                limits_path.write_text(json.dumps(data, indent=2))
                # Also update saved home_mod360 in boresight_trim.json (preserve trim until recalibrated)
                old_trim["home_pan_mod360"] = data["home_pan_mod360"]
                old_trim["home_tilt_mod360"] = data["home_tilt_mod360"]
                trim_path.write_text(json.dumps(old_trim, indent=2))
                print(f"SAVED -> {limits_path}")
                print(json.dumps(data, indent=2))
                break
    finally:
        if cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        bus.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
