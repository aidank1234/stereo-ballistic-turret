#!/usr/bin/env python3
"""
End-to-End Closed-Loop Pipeline Benchmark on Apple M5 (Synthetic Stereo Frames -> CAN Bus).

Generates realistic 1280x800 monochrome stereo camera frames of a thrown object arcing
across a textured garage wall at 100 FPS, runs the full pipeline:
  Raw Stereo Frames -> Sub-pixel Blob Detection -> 3D Triangulation -> Drag EKF ->
  Ballistic Lead Solver -> Safety-Clamped RMD-X6 CAN Commands (MockCanBus)

Measures real M5 per-frame latency (ms) and tracking accuracy (mrad).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.ballistics_sim import DragEKF3D, solve_ballistic_aim
from src.stereo_tracker.stereo import (
    StationaryMotionDetector,
    StereoRigConfig,
    project_world_to_stereo,
    triangulate_3d,
)
from src.turret_control.rmd_x6 import MockCanBus, TurretSafetyController


def render_synthetic_frame(
    bg: np.ndarray,
    uv: tuple[float, float],
    radius_px: float = 9.0,
) -> np.ndarray:
    """Render realistic sub-pixel anti-aliased target spot (1/16 px precision + optical PSF blur)."""
    img = bg.copy()
    shift = 4
    scale = 1 << shift
    cx = int(round(uv[0] * scale))
    cy = int(round(uv[1] * scale))
    r = max(3 * scale, int(round(radius_px * scale)))
    cv2.circle(img, (cx, cy), r, 235, -1, lineType=cv2.LINE_AA, shift=shift)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


def run_benchmark(write_output: bool = True) -> dict:
    cfg = StereoRigConfig()  # 1280x800, 4mm lens, 560mm baseline, 25 deg upward pitch
    rng = np.random.default_rng(7)

    # Static textured background (garage wall)
    bg_l = rng.integers(35, 65, size=(cfg.height_px, cfg.width_px), dtype=np.uint8)
    bg_r = rng.integers(35, 65, size=(cfg.height_px, cfg.width_px), dtype=np.uint8)

    det_l = StationaryMotionDetector(diff_thresh=25, min_area_px=15)
    det_r = StationaryMotionDetector(diff_thresh=25, min_area_px=15)
    det_l.reset_background(bg_l)
    det_r.reset_background(bg_r)

    can_bus = MockCanBus()
    ctrl = TurretSafetyController(can_bus)
    ctrl.arm()

    # True 3D thrown target trajectory (80 frames @ 100 Hz = 0.80s)
    p = np.array([11.5, -3.8, 1.8], dtype=float)
    v = np.array([0.6, 10.5, 8.2], dtype=float)
    kd_true = 0.16
    dt = 0.01

    ekf = None
    prev_pts: list[np.ndarray] = []
    frame_times_ms: list[float] = []
    pos_errs_cm: list[float] = []
    ang_errs_mrad: list[float] = []

    for frame_idx in range(85):
        proj = project_world_to_stereo(p, cfg)
        if proj is not None:
            uv_l, uv_r = proj
            r_px = (0.10 / max(1.0, p[0])) * cfg.f_px
            img_l = render_synthetic_frame(bg_l, uv_l, radius_px=r_px)
            img_r = render_synthetic_frame(bg_r, uv_r, radius_px=r_px)

            t0 = time.perf_counter()
            d_l = det_l.detect(img_l, bg_alpha=0.0)
            d_r = det_r.detect(img_r, bg_alpha=0.0)
            if d_l is not None and d_r is not None:
                p_est = triangulate_3d(d_l, d_r, cfg)
                if p_est is not None:
                    pos_errs_cm.append(float(np.linalg.norm(p_est - p) * 100.0))
                    prev_pts.append(p_est)
                    if ekf is None and len(prev_pts) == 3:
                        v0 = (prev_pts[2] - prev_pts[0]) / (2.0 * dt)
                        ekf = DragEKF3D(prev_pts[2], v0, init_kd=0.12)
                    elif ekf is not None:
                        ekf.predict(dt)
                        ekf.update(p_est, np.diag([0.10**2, 0.015**2, 0.015**2]))
                        pan_rad, tilt_rad, _ = solve_ballistic_aim(ekf, latency_s=0.015, use_drag=True)
                        ctrl.command_angles(math.degrees(pan_rad), math.degrees(tilt_rad))

                        # Optical pointing error vs true current angle (for boresight metric)
                        p_now_pred = ekf.x[:3]
                        u1 = p_now_pred / np.linalg.norm(p_now_pred)
                        u2 = p / np.linalg.norm(p)
                        ang_errs_mrad.append(math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0))) * 1000.0)
            t1 = time.perf_counter()
            frame_times_ms.append((t1 - t0) * 1000.0)

        # Advance true target physics
        a = np.array([0.0, 0.0, -9.81]) - kd_true * float(np.linalg.norm(v)) * v
        v = v + a * dt
        p = p + v * dt
        if p[2] < 0.5:
            break

    ctrl.emergency_stop()

    report = {
        "frames_processed": len(frame_times_ms),
        "can_frames_sent": len(can_bus.tx_log),
        "pipeline_median_ms": round(float(np.median(frame_times_ms)), 2),
        "pipeline_p95_ms": round(float(np.percentile(frame_times_ms, 95)), 2),
        "stereo_3d_median_err_cm": round(float(np.median(pos_errs_cm)), 2),
        "ekf_pointing_median_mrad": round(float(np.median(ang_errs_mrad)), 2),
        "max_fps_achievable": round(1000.0 / float(np.median(frame_times_ms)), 1),
    }
    if write_output:
        out_path = ROOT / "outputs" / "closed_loop_benchmark.json"
        out_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    res = run_benchmark()
    print("=== END-TO-END CLOSED-LOOP BENCHMARK ===")
    for k, v in res.items():
        print(f"  {k}: {v}")
