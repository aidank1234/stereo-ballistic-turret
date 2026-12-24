"""Simulation trade studies, STL watertightness checks, and synthetic pipeline benchmarks."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.optical_budget import compute_optical_point
from sim.dynamics_budget import run_dynamics_budget
from src.stereo_tracker.stereo import (
    Detection2D,
    StereoRigConfig,
    project_world_to_stereo,
    triangulate_3d,
)
from src.turret_control.rmd_x6 import (
    MockCanBus,
    RMDX6Driver,
    SafetyLimits,
    TurretSafetyController,
)
from src.run_closed_loop_demo import run_benchmark




def test_optical_budget_4mm_560mm():
    pt = compute_optical_point(lens_mm=4.0, baseline_mm=560.0, range_m=14.0)
    assert pt.hfov_deg > 48.0
    assert pt.balloon_20cm_px >= 18.0
    assert pt.range_err_cm < 15.0


def test_dynamics_torque_and_psu_margin():
    res = run_dynamics_budget(ROOT / "outputs")
    assert res["snap_maneuver_45deg_in_220ms"]["pass"] is True
    assert res["snap_maneuver_45deg_in_220ms"]["tilt_safety_factor_vs_peak"] >= 5.0
    assert res["snap_maneuver_45deg_in_220ms"]["pan_safety_factor_vs_peak"] >= 5.0
    assert res["power_budget_24v"]["pass"] is True


def test_cad_stls_watertight_and_positive_volume():
    import trimesh

    stls = sorted((ROOT / "cad" / "stl").glob("*.stl"))
    assert len(stls) >= 16, f"Expected 16 production STLs in cad/stl, found {len(stls)}"
    for stl_path in stls:
        mesh = trimesh.load(str(stl_path), force="mesh")
        assert mesh.is_watertight, f"STL is not watertight: {stl_path.name}"
        assert mesh.volume > 0.0, f"STL has non-positive volume: {stl_path.name}"


def test_closed_loop_pipeline_accuracy():
    """Portable synthetic closed-loop correctness check (does not mutate tracked files or assume host CPU speed)."""
    rep = run_benchmark(write_output=False)
    assert rep["frames_processed"] >= 40
    assert rep["can_frames_sent"] >= 40
    assert rep["stereo_3d_median_err_cm"] < 5.0
    assert rep["ekf_pointing_median_mrad"] < 3.0


@pytest.mark.benchmark
def test_closed_loop_pipeline_latency_benchmark():
    """Host-dependent latency benchmark verifying <8 ms median frame time on fast local hardware."""
    rep = run_benchmark(write_output=False)
    assert rep["pipeline_median_ms"] < 8.0
