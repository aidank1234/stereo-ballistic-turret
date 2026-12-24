#!/usr/bin/env python3
"""
Gate 2: Mass, Center-of-Mass, Rotational Inertia, Torque & Power Budget.

Verifies that 2x MyActuator RMD-X6 (1:6, 7.0 N·m peak / 3.5 N·m continuous)
and a Mean Well LRS-350-24 (24V / 14.6A) have generous safety margin even
with the Stage-3 HPA airsoft tracer pod installed, and verifies PETG-CF yoke stiffness.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ComponentMass:
    name: str
    mass_kg: float
    # Coordinates relative to nominal Tilt Pivot (0, 0, 0) in meters:
    # +x = forward along barrel, +y = left, +z = up
    x_m: float
    y_m: float
    z_m: float
    # Approximate bounding dimensions (L_x, W_y, H_z) in meters for box inertia
    dims_m: tuple[float, float, float]
    stage: str  # "stage1_optical" or "stage3_range_pod"


def box_inertia_about_point(c: ComponentMass, pivot: tuple[float, float, float]) -> tuple[float, float]:
    """Return (J_tilt_about_Y, J_pan_about_Z) in kg*m^2 via parallel axis theorem."""
    lx, ly, lz = c.dims_m
    m = c.mass_kg
    # Local principal inertias about component CM
    j_y_cm = (1.0 / 12.0) * m * (lx ** 2 + lz ** 2)
    j_z_cm = (1.0 / 12.0) * m * (lx ** 2 + ly ** 2)

    dx = c.x_m - pivot[0]
    dy = c.y_m - pivot[1]
    dz = c.z_m - pivot[2]

    # Parallel axis distance squared from Y axis (tilt) and Z axis (pan)
    r2_tilt = dx ** 2 + dz ** 2
    r2_pan = dx ** 2 + dy ** 2

    return j_y_cm + m * r2_tilt, j_z_cm + m * r2_pan


def run_dynamics_budget(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # All components riding on the TILT head (pivot initially placed at x=0, y=0, z=0)
    tilt_components = [
        ComponentMass("Boresight OV9281 + 16mm M12 lens + housing", 0.065, 0.015, 0.000, 0.042, (0.045, 0.045, 0.045), "stage1_optical"),
        ComponentMass("PETG-CF Center Head Cradle (ribbed)", 0.145, 0.005, 0.000, 0.005, (0.120, 0.070, 0.065), "stage1_optical"),
        ComponentMass("Fasteners & brass inserts (head)", 0.035, 0.000, 0.000, 0.000, (0.060, 0.060, 0.040), "stage1_optical"),
        # Stage 3 removable HPA pod (CoM intentionally balanced near x=0 by sliding clamp)
        ComponentMass("PolarStar Jack / Wolverine Inferno HPA solenoid", 0.155, -0.055, 0.000, -0.015, (0.085, 0.032, 0.032), "stage3_range_pod"),
        ComponentMass("250mm 6.03mm inner barrel + hop-up chamber", 0.120, 0.075, 0.000, -0.015, (0.250, 0.022, 0.022), "stage3_range_pod"),
        ComponentMass("UV Tracer Muzzle Unit (Acetech Lighter S/Brighter C)", 0.055, 0.215, 0.000, -0.015, (0.060, 0.028, 0.028), "stage3_range_pod"),
        ComponentMass("Compact BB spring feed mag + 60x 0.30g BBs", 0.095, -0.025, 0.000, -0.055, (0.045, 0.030, 0.085), "stage3_range_pod"),
        ComponentMass("Flexible 4mm air hose tail + fitting", 0.030, -0.095, 0.000, -0.020, (0.060, 0.015, 0.015), "stage3_range_pod"),
    ]

    # Additional components rotating on the PAN axis (besides the tilt head)
    pan_extra_components = [
        ComponentMass("Tilt Motor (MyActuator RMD-X6, conservative mass)", 0.590, 0.000, 0.068, 0.000, (0.080, 0.064, 0.080), "stage1_optical"),
        ComponentMass("PETG-CF Ribbed Pan-to-Tilt U-Yoke (15mm walls, from CAD)", 0.522, 0.000, 0.000, -0.055, (0.107, 0.146, 0.189), "stage1_optical"),
        ComponentMass("Counter-side bearing pillow block + M4 bolts", 0.085, 0.000, -0.068, 0.000, (0.045, 0.025, 0.045), "stage1_optical"),
    ]

    # Compute CoM of full Stage-3 Tilt Head and optimal clamp shift to minimize gravity torque
    m_tilt_full = sum(c.mass_kg for c in tilt_components)
    com_x = sum(c.mass_kg * c.x_m for c in tilt_components) / m_tilt_full
    com_z = sum(c.mass_kg * c.z_m for c in tilt_components) / m_tilt_full

    # Optimal pivot sits at (com_x, 0, com_z); allow realistic ±8mm balance error
    tilt_pivot = (com_x, 0.0, com_z)
    residual_com_err_m = 0.008  # 8 mm conservative imbalance allowance

    j_tilt_full = sum(box_inertia_about_point(c, tilt_pivot)[0] for c in tilt_components)
    j_tilt_optical = sum(
        box_inertia_about_point(c, tilt_pivot)[0]
        for c in tilt_components if c.stage == "stage1_optical"
    )

    # Pan axis rotates about Z axis through (0, 0, 0)
    pan_pivot = (0.0, 0.0, 0.0)
    j_pan_full = (
        sum(box_inertia_about_point(c, pan_pivot)[1] for c in tilt_components)
        + sum(box_inertia_about_point(c, pan_pivot)[1] for c in pan_extra_components)
    )
    m_pan_full = m_tilt_full + sum(c.mass_kg for c in pan_extra_components)

    # Worst-case snap maneuver: 45 deg switch in 0.22 s (triangular velocity profile)
    # theta = 0.25 * alpha * T^2  => alpha = 4 * theta / T^2
    theta_snap_rad = math.radians(45.0)
    t_snap_s = 0.22
    alpha_snap = 4.0 * theta_snap_rad / (t_snap_s ** 2)   # ~64.9 rad/s^2!
    omega_peak = 0.5 * alpha_snap * t_snap_s              # ~7.14 rad/s (~409 deg/s)

    # Realistic rapid tracking acceleration on 50 mph target at 10m: ~25 rad/s^2
    # Plus cable drag + bearing friction allowance: 0.25 N*m
    friction_and_cable_nm = 0.25
    g = 9.81
    tau_grav_tilt = m_tilt_full * g * residual_com_err_m

    tau_tilt_peak = j_tilt_full * alpha_snap + tau_grav_tilt + friction_and_cable_nm
    tau_pan_peak = j_pan_full * alpha_snap + friction_and_cable_nm

    # Verified MyActuator RMD-X6 (1:6 ratio) ratings
    rmd_peak_nm = 7.0
    rmd_cont_nm = 3.5
    rmd_max_speed_deg_s = 600.0  # 1:6 planetary at 24V (~100+ RPM output = 600+ deg/s)
    rmd_kt_nm_per_a = 0.55       # Approx effective torque constant at output shaft (1:6)

    # Peak electrical power check (2 axes snapping simultaneously)
    # Mechanical power P = tau * omega; assume 65% driver+motor efficiency at peak transient
    p_mech_peak_w = (tau_tilt_peak + tau_pan_peak) * omega_peak
    i_supply_peak_a = (p_mech_peak_w / 0.65) / 24.0 + 1.0  # +1A quiescent overhead
    psu_rated_a = 14.6  # Mean Well LRS-350-24

    # Structural stiffness check: 15mm ribbed PETG-CF yoke arm vs 6mm 6061 aluminum plate
    # Cantilever L = 90mm, width b = 55mm, load F = 7 N*m / 0.09m = 77.8 N (full stall crash!)
    L = 0.090
    b = 0.055
    F_stall = rmd_peak_nm / L  # 77.8 N worst-case motor stall
    # Aluminum 6mm flat: E=69 GPa, I = b*t^3/12
    I_alu = b * (0.006 ** 3) / 12.0
    defl_alu_mm = (F_stall * (L ** 3) / (3.0 * 69e9 * I_alu)) * 1000.0
    # PETG-CF 15mm thick wall with side gusset ribs (effective E=4.5 GPa, effective section factor 1.35x)
    I_petg = 1.35 * b * (0.015 ** 3) / 12.0
    defl_petg_mm = (F_stall * (L ** 3) / (3.0 * 4.5e9 * I_petg)) * 1000.0

    # Normal peak tracking load (tau_tilt_peak instead of 7 N*m stall)
    F_track = tau_tilt_peak / L
    defl_petg_track_mm = (F_track * (L ** 3) / (3.0 * 4.5e9 * I_petg)) * 1000.0
    angular_flex_mrad = (defl_petg_track_mm / 1000.0) / L * 1000.0

    summary = {
        "mass_kg": {
            "tilt_head_stage1_optical": round(sum(c.mass_kg for c in tilt_components if c.stage == "stage1_optical"), 3),
            "tilt_head_stage3_full": round(m_tilt_full, 3),
            "pan_rotating_total_full": round(m_pan_full, 3),
        },
        "center_of_mass_m": {
            "stage3_tilt_com_x_mm": round(com_x * 1000.0, 1),
            "stage3_tilt_com_z_mm": round(com_z * 1000.0, 1),
            "design_note": (
                f"Mount the HPA barrel pod shifted {-com_x*1000.0:+.1f} mm along the cradle rail so its CoM "
                f"sits directly on the Tilt motor axis (keeping gravity torque <= {tau_grav_tilt:.3f} N·m)."
            ),
        },
        "inertia_kg_m2": {
            "J_tilt_stage1": round(j_tilt_optical, 5),
            "J_tilt_stage3_full": round(j_tilt_full, 5),
            "J_pan_stage3_full": round(j_pan_full, 5),
        },
        "snap_maneuver_45deg_in_220ms": {
            "peak_accel_rad_s2": round(alpha_snap, 1),
            "peak_speed_deg_s": round(math.degrees(omega_peak), 1),
            "tau_tilt_required_nm": round(tau_tilt_peak, 3),
            "tau_pan_required_nm": round(tau_pan_peak, 3),
            "actuator_peak_nm": rmd_peak_nm,
            "actuator_continuous_nm": rmd_cont_nm,
            "tilt_safety_factor_vs_peak": round(rmd_peak_nm / tau_tilt_peak, 1),
            "pan_safety_factor_vs_peak": round(rmd_peak_nm / tau_pan_peak, 1),
            "pass": (tau_tilt_peak < rmd_cont_nm) and (tau_pan_peak < rmd_cont_nm),
        },
        "power_budget_24v": {
            "peak_mech_watts": round(p_mech_peak_w, 1),
            "peak_24v_current_a": round(i_supply_peak_a, 2),
            "psu_model": "Mean Well LRS-350-24 (24V, 14.6A)",
            "psu_headroom_factor": round(psu_rated_a / i_supply_peak_a, 1),
            "pass": i_supply_peak_a < psu_rated_a * 0.7,
        },
        "stiffness_petg_cf_vs_aluminum": {
            "stall_7nm_deflection_6mm_alu_mm": round(defl_alu_mm, 3),
            "stall_7nm_deflection_15mm_petgcf_mm": round(defl_petg_mm, 3),
            "normal_track_deflection_15mm_petgcf_mm": round(defl_petg_track_mm, 3),
            "normal_track_angular_flex_mrad": round(angular_flex_mrad, 3),
            "verdict": (
                "15mm thick ribbed PETG-CF deflects only "
                f"{defl_petg_track_mm:.3f} mm ({angular_flex_mrad:.2f} mrad) under aggressive 65 rad/s^2 snaps—"
                "essentially matching a 6mm flat 6061 aluminum plate without needing SendCutSend."
            ),
        },
        "components_tilt": [asdict(c) for c in tilt_components],
        "components_pan_extra": [asdict(c) for c in pan_extra_components],
    }

    (out_dir / "dynamics_budget.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "outputs"
    res = run_dynamics_budget(out)
    print("=== GATE 2: DYNAMICS, TORQUE & POWER BUDGET ===")
    print("Masses (kg):", res["mass_kg"])
    print("CoM shift:", res["center_of_mass_m"])
    print("45° in 220ms Snap:", res["snap_maneuver_45deg_in_220ms"])
    print("24V PSU:", res["power_budget_24v"])
    print("PETG-CF Stiffness:", res["stiffness_petg_cf_vs_aluminum"])
