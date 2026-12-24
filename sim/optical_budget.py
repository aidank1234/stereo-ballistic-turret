#!/usr/bin/env python3
"""
Gate 1: Optical & Stereo 3D Ranging Budget for Arducam OV9281 (B0332).

Verifies exact pixel resolution, overlapping 3D field of view, and stereo
triangulation range accuracy across M12 lens choices and stereo bar baselines.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Verified Arducam B0332 (OmniVision OV9281) sensor specs
SENSOR_WIDTH_PX = 1280
SENSOR_HEIGHT_PX = 800
PIXEL_PITCH_UM = 3.0
SENSOR_WIDTH_MM = SENSOR_WIDTH_PX * PIXEL_PITCH_UM / 1000.0   # 3.84 mm
SENSOR_HEIGHT_MM = SENSOR_HEIGHT_PX * PIXEL_PITCH_UM / 1000.0 # 2.40 mm
SUBPIXEL_ERROR_PX = 0.35  # Conservative real-world centroiding noise (px)


@dataclass
class OpticalPoint:
    lens_mm: float
    baseline_mm: float
    range_m: float
    hfov_deg: float
    vfov_deg: float
    f_px: float
    overlap_width_m: float
    fov_height_m: float
    balloon_20cm_px: float
    ball_10cm_px: float
    drone_30cm_px: float
    disparity_px: float
    range_err_cm: float
    cross_err_cm: float


def compute_optical_point(
    lens_mm: float,
    baseline_mm: float,
    range_m: float,
    subpixel_err_px: float = SUBPIXEL_ERROR_PX,
) -> OpticalPoint:
    f_px = lens_mm / (PIXEL_PITCH_UM / 1000.0)
    hfov_rad = 2.0 * math.atan((SENSOR_WIDTH_MM / 2.0) / lens_mm)
    vfov_rad = 2.0 * math.atan((SENSOR_HEIGHT_MM / 2.0) / lens_mm)

    b_m = baseline_mm / 1000.0
    fov_w = 2.0 * range_m * math.tan(hfov_rad / 2.0)
    overlap_w = max(0.0, fov_w - b_m)
    fov_h = 2.0 * range_m * math.tan(vfov_rad / 2.0)

    disparity = (b_m * f_px) / range_m
    # Standard stereo depth error: dZ = (Z^2 / (B * f_px)) * sigma_d
    # Disparity noise combines left & right centroid errors -> sqrt(2) * sigma_x
    sigma_d = math.sqrt(2.0) * subpixel_err_px
    range_err_m = (range_m ** 2 / (b_m * f_px)) * sigma_d
    cross_err_m = (range_m / f_px) * subpixel_err_px

    return OpticalPoint(
        lens_mm=lens_mm,
        baseline_mm=baseline_mm,
        range_m=range_m,
        hfov_deg=round(math.degrees(hfov_rad), 2),
        vfov_deg=round(math.degrees(vfov_rad), 2),
        f_px=round(f_px, 1),
        overlap_width_m=round(overlap_w, 2),
        fov_height_m=round(fov_h, 2),
        balloon_20cm_px=round((0.20 / range_m) * f_px, 1),
        ball_10cm_px=round((0.10 / range_m) * f_px, 1),
        drone_30cm_px=round((0.30 / range_m) * f_px, 1),
        disparity_px=round(disparity, 2),
        range_err_cm=round(range_err_m * 100.0, 2),
        cross_err_cm=round(cross_err_m * 100.0, 2),
    )


def run_optical_budget(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stock B0332 lens is ~2.74mm (~70 deg HFOV); compare 2.74, 4.0, 6.0 mm stereo lenses
    stereo_lenses = [2.74, 4.0, 6.0]
    baselines = [450.0, 560.0]
    ranges = [6.0, 10.0, 14.0, 18.0]

    table = []
    for b in baselines:
        for fl in stereo_lenses:
            for z in ranges:
                table.append(asdict(compute_optical_point(fl, b, z)))

    # Boresight ("center gun-cam") lens comparison at 14m & 25m
    boresight_options = []
    for fl in [12.0, 16.0, 25.0]:
        for z in [14.0, 25.0]:
            pt = compute_optical_point(fl, 560.0, z)
            boresight_options.append({
                "lens_mm": fl,
                "range_m": z,
                "hfov_deg": pt.hfov_deg,
                "vfov_deg": pt.vfov_deg,
                "mrad_per_px": round(1000.0 / pt.f_px, 3),
                "balloon_20cm_px": pt.balloon_20cm_px,
                "drone_30cm_px": pt.drone_30cm_px,
            })

    # Plot stereo range error & FOV width vs range for 560mm bar (600mm 2040 rail)
    z_grid = np.linspace(5.0, 22.0, 100)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=140)
    colors = {2.74: "#ef4444", 4.0: "#3b82f6", 6.0: "#10b981"}
    labels = {
        2.74: "Stock 2.74mm (70° HFOV)",
        4.0: "4.0mm M12 (51° HFOV) — Recommended",
        6.0: "6.0mm M12 (35.5° HFOV)",
    }

    for fl in stereo_lenses:
        pts = [compute_optical_point(fl, 560.0, float(z)) for z in z_grid]
        axes[0].plot(z_grid, [p.range_err_cm for p in pts], lw=2.2, color=colors[fl], label=labels[fl])
        axes[1].plot(z_grid, [p.overlap_width_m for p in pts], lw=2.2, color=colors[fl], label=labels[fl])

    axes[0].axvspan(8, 16, color="#94a3b8", alpha=0.15, label="Target Throw Zone (8–16m)")
    axes[0].axhline(15.0, color="#f59e0b", ls="--", lw=1.2, label="15 cm Range Error Cap")
    axes[0].set_title("Stereo 3D Range Error (±cm, 560mm Baseline)")
    axes[0].set_xlabel("Target Distance (m)")
    axes[0].set_ylabel("1-Sigma Range Error (±cm)")
    axes[0].set_ylim(0, 40)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].axvspan(8, 16, color="#94a3b8", alpha=0.15)
    axes[1].set_title("Overlapping Throw Zone Width (m, 560mm Baseline)")
    axes[1].set_xlabel("Target Distance (m)")
    axes[1].set_ylabel("Stereo Capture Window Width (m)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    plot_path = out_dir / "optical_budget.png"
    fig.savefig(plot_path)
    plt.close(fig)

    # Recommendation reasoning
    rec_4mm_14m = compute_optical_point(4.0, 560.0, 14.0)
    rec_stock_14m = compute_optical_point(2.74, 560.0, 14.0)
    rec_6mm_14m = compute_optical_point(6.0, 560.0, 14.0)

    summary = {
        "sensor": {
            "model": "Arducam B0332 (OmniVision OV9281)",
            "resolution": [SENSOR_WIDTH_PX, SENSOR_HEIGHT_PX],
            "pixel_pitch_um": PIXEL_PITCH_UM,
            "shutter": "Global Shutter (Monochrome, IR-sensitive)",
            "fps_at_full_res": 100,
        },
        "recommended_stereo": {
            "extrusion_bar_mm": 600,
            "camera_baseline_mm": 560,
            "stock_lens_mm": 2.74,
            "upgrade_lens_mm": 4.0,
            "stock_at_14m": asdict(rec_stock_14m),
            "lens_4mm_at_14m": asdict(rec_4mm_14m),
            "lens_6mm_at_14m": asdict(rec_6mm_14m),
            "verdict": (
                "Stock 2.74mm (70° HFOV) lenses already installed on B0332 for "
                "wide garage throws (6–10m, ±3–9cm range error). Swap in 4.0mm M12 lenses (51° HFOV) "
                "for outdoor 10–18m throws: gives a generous 12.9m wide × 8.4m tall throw window at 14m "
                "with ±13.0cm range error and 19 px balloon width. (6.0mm drops error to ±8.7cm but narrows "
                "vertical FOV to 5.6m at 14m, risking high arcs clipping the top edge.)"
            ),
        },
        "recommended_boresight": {
            "lens_mm": 16.0,
            "hfov_deg": compute_optical_point(16.0, 560.0, 14.0).hfov_deg,
            "mrad_per_px": round(1000.0 / compute_optical_point(16.0, 560.0, 14.0).f_px, 3),
            "verdict": (
                "16mm M12 lens on Camera #3 gives 13.7° HFOV (0.188 mrad/px): wide enough that hard "
                "jinks don't leave the frame, tight enough to resolve 0.2 mrad aiming error and show "
                "dramatic close-up balloon/drone footage."
            ),
        },
        "boresight_options": boresight_options,
        "full_table": table,
        "plot_path": str(plot_path),
    }

    json_path = out_dir / "optical_budget.json"
    json_path.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "outputs"
    res = run_optical_budget(out)
    print("=== GATE 1: OPTICAL & STEREO BUDGET ===")
    print("Stock 2.74mm @ 14m (560mm bar):", res["recommended_stereo"]["stock_at_14m"])
    print("4.0mm M12    @ 14m (560mm bar):", res["recommended_stereo"]["lens_4mm_at_14m"])
    print("6.0mm M12    @ 14m (560mm bar):", res["recommended_stereo"]["lens_6mm_at_14m"])
    print("Boresight 16mm:", res["recommended_boresight"])
