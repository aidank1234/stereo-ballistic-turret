"""7-state DragEKF3D tracking, multi-target selection, ballistic intercept, clutter & HUD tests."""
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




def test_multi_target_selector_no_premature_reset_and_slew_ordering():
    """Verify zero-waste multi-target scheduling: never wipes engaged right after Shot #1,
    switches to Target #2 on frame #1, and orders by angular slew + exit urgency."""
    from src.live_turret_tracker import Track3D, select_target_track

    offset = np.array([0.0, 0.0, 0.11], dtype=float)
    # Track 1: closer in range (2.0 m) but far right (-26 deg pan, high at +30 deg)
    t1 = Track3D(
        track_id=1, first_t=0.0, last_t=1.0,
        p_first=np.array([2.0, -1.0, 1.25]), p_raw=np.array([2.0, -1.0, 1.25]),
        diam_m=0.10, hits=3, max_travel_m=0.20, vel_est=np.array([0.0, 0.0, 0.5]),
    )
    # Track 2: farther in range (4.0 m) but dead-ahead (+1 deg pan, +27 deg tilt — tiny slew!)
    t2 = Track3D(
        track_id=2, first_t=0.0, last_t=1.0,
        p_first=np.array([4.0, 0.07, 2.15]), p_raw=np.array([4.0, 0.07, 2.15]),
        diam_m=0.10, hits=3, max_travel_m=0.20, vel_est=np.array([0.0, 0.0, 0.2]),
    )

    # From standby (0, +28), must pick t2 (tiny ~1 deg slew) over t1 (26 deg slew), even though t1 is closer in meters!
    pick = select_target_track([t1, t2], True, None, 0.0, 28.0, offset, 0.0, 0.0, now_t=1.0)
    assert pick is not None and pick.track_id == 2

    # Shoot t2 alone (before t1 arrives) -> MUST NOT wipe t2.engaged = False!
    t2.engaged = True
    t2.engaged_t = 1.0
    wait_pick = select_target_track([t2], True, None, 1.0, 27.0, offset, 0.0, 0.0, now_t=1.05)
    assert wait_pick is None
    assert t2.engaged is True

    # Instant t1 appears 50 ms later -> immediately locks t1 on frame #1!
    snap_pick = select_target_track([t2, t1], True, None, 1.0, 27.0, offset, 0.0, 0.0, now_t=1.07)
    assert snap_pick is not None and snap_pick.track_id == 1

    # Only re-engages loitering t2 after cooldown (> 0.85 s)
    re_pick = select_target_track([t2], True, None, 0.0, 28.0, offset, 0.0, 0.0, now_t=2.0)
    assert re_pick is not None and re_pick.track_id == 2
    assert t2.engaged is False


def test_auto_volley_clipper_trims_and_stitches_multi_target():
    """Verify AutoVolleyClipper automatically trims [pre_roll + multi-target volley + post_roll],
    stitches brief gaps between Target #1 & #2 into one clip, and ignores <3-frame glitches."""
    from src.live_turret_tracker import AutoVolleyClipper

    clipper = AutoVolleyClipper(max_ring_frames=300, pre_roll_frames=10, post_roll_s=0.40, min_active_frames=3)
    dt = 1.0 / 60.0

    # 30 idle frames -> nothing emitted
    for i in range(30):
        assert clipper.push(i * dt, (i,), is_active=False, armed=True) is None

    # 2-frame glitch -> ignored after post_roll
    for i in range(30, 32):
        assert clipper.push(i * dt, (i,), is_active=True, armed=True) is None
    for i in range(32, 70):
        assert clipper.push(i * dt, (i,), is_active=False, armed=True) is None

    # Real 2-target volley: Target #1 (f70..80, shot at f78), 100ms gap (f81..86), Target #2 (f87..95, shot at f93)
    emitted = []
    for i in range(70, 140):
        active = (70 <= i <= 80) or (87 <= i <= 95)
        fired = i in (78, 93)
        res = clipper.push(i * dt, (i,), is_active=active, fired_tick=fired, armed=True)
        if res is not None:
            emitted.append(res)

    assert len(emitted) == 1
    clip_frames, shots_n = emitted[0]
    assert shots_n == 2
    # Must include 10-frame pre-roll (starting at f60) through post-roll (~f119)
    assert clip_frames[0][0] == 60
    assert clip_frames[-1][0] >= 119


def test_top_down_ekf_tracker_no_swap_on_crossing_and_ghost_rejection():
    """Verify 3-stage top-down EKF tracker maintains zero ID swaps across a close crossing
    with 1-eye occlusion + rejects injected single-frame close-range ghost blobs."""
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, project_world_to_stereo
    from src.live_turret_tracker import MultiTargetTracker3D, world_to_gimbal_angles

    cfg = StereoRigConfig(
        width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546,
        mount_pitch_deg=28.0, max_epipolar_err_px=18.0,
    )
    rng = np.random.default_rng(7)
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    dt = 1.0 / 60.0

    # Two crossing ballistic throws at ~3.0 m range passing within 0.30 m of each other!
    pA0, vA0 = np.array([2.90, -0.75, 1.55]), np.array([0.1, 3.0, 2.2])
    pB0, vB0 = np.array([3.15,  0.75, 1.65]), np.array([-0.1, -3.0, 2.0])
    id_A = id_B = None
    lead_errs_deg = []

    for k in range(30):
        t = k * dt
        pA = pA0 + vA0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
        pB = pB0 + vB0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
        (ulA, vlA), (urA, vrA) = project_world_to_stereo(pA, cfg)
        (ulB, vlB), (urB, vrB) = project_world_to_stereo(pB, cfg)

        bl_l = [
            Detection2D(ulA + rng.normal(0, 0.8), vlA + rng.normal(0, 0.8), 650.0, 40.0, 29.0),
            Detection2D(ulB + rng.normal(0, 0.8), vlB + rng.normal(0, 0.8), 650.0, 40.0, 29.0),
        ]
        bl_r = [
            Detection2D(urA + rng.normal(0, 0.8), vrA + rng.normal(0, 0.8), 650.0, 40.0, 29.0),
        ]
        # Drop Right eye on target B right during the crossing (k=13..16) to test Stage-3 mono isolation!
        if not (13 <= k <= 16):
            bl_r.append(Detection2D(urB + rng.normal(0, 0.8), vrB + rng.normal(0, 0.8), 650.0, 40.0, 29.0))

        tracks, _ = mgr.update_from_blobs(bl_l, bl_r, t, cfg)
        confirmed = [tr for tr in tracks if tr.hits >= 2 and tr.misses <= 4 and tr.max_travel_m >= 0.04]
        if k == 2:
            assert len(confirmed) == 2
            id_A = min(confirmed, key=lambda tr: float(np.linalg.norm(tr.p_raw - pA))).track_id
            id_B = min(confirmed, key=lambda tr: float(np.linalg.norm(tr.p_raw - pB))).track_id
            assert id_A != id_B
        elif k >= 6:
            by_id = {tr.track_id: tr for tr in confirmed}
            assert id_A in by_id and id_B in by_id
            # Neither track may swap to the other ball's position!
            assert float(np.linalg.norm(by_id[id_A].p_raw - pA)) < 0.25
            assert float(np.linalg.norm(by_id[id_B].p_raw - pB)) < 0.25
            # Measure 100 ms future lead angular error on target A against exact ground truth!
            t_fut = t + 0.100
            pA_fut = pA0 + vA0 * t_fut + np.array([0.0, 0.0, -0.5 * 9.81 * t_fut * t_fut])
            pA_pred = by_id[id_A].predicted_pos(t, lead_s=0.100)
            off = np.array([0.0, 0.0, 0.11])
            pa_t, ta_t = world_to_gimbal_angles(pA_fut, off)
            pa_p, ta_p = world_to_gimbal_angles(pA_pred, off)
            lead_errs_deg.append(math.hypot(pa_p - pa_t, ta_p - ta_t))

    assert float(np.median(lead_errs_deg)) < 0.75, f"Median 100ms lead error too high: {np.median(lead_errs_deg):.2f} deg"


def test_anisotropic_stereo_covariance_and_joseph_ekf_precision():
    """Verify exact analytical stereo Jacobian covariance matches numerical finite differences,
    and Joseph-form DragEKF3D preserves SPD covariance & rejects 1m Mahalanobis outliers."""
    from sim.ballistics_sim import DragEKF3D
    from src.stereo_tracker.stereo import (
        Detection2D,
        StereoRigConfig,
        mono_ray_covariance_world,
        project_world_to_stereo,
        stereo_triangulation_covariance_world,
        triangulate_3d,
    )

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    p = np.array([3.4, -0.65, 1.85], dtype=float)
    sigma_px = 1.2
    cov_ana = stereo_triangulation_covariance_world(p, cfg, sigma_px=sigma_px)

    # Numerical finite-difference Jacobian verification of triangulate_3d!
    (ul, vl), (ur, vr) = project_world_to_stereo(p, cfg)
    eps = 1e-4
    J_num = np.zeros((3, 4), dtype=float)
    base_uv = np.array([ul, vl, ur, vr], dtype=float)
    for col in range(4):
        dp_uv = np.zeros(4); dp_uv[col] = eps
        p_plus = triangulate_3d(Detection2D(base_uv[0]+dp_uv[0], base_uv[1]+dp_uv[1], 100, 50),
                                Detection2D(base_uv[2]+dp_uv[2], base_uv[3]+dp_uv[3], 100, 50), cfg)
        p_minus = triangulate_3d(Detection2D(base_uv[0]-dp_uv[0], base_uv[1]-dp_uv[1], 100, 50),
                                 Detection2D(base_uv[2]-dp_uv[2], base_uv[3]-dp_uv[3], 100, 50), cfg)
        J_num[:, col] = (p_plus - p_minus) / (2.0 * eps)
    cov_num = (sigma_px ** 2) * (J_num @ J_num.T) + np.eye(3) * (0.004 ** 2)
    assert np.allclose(cov_ana, cov_num, atol=1e-6), f"Covariance mismatch:\n{cov_ana}\nvs\n{cov_num}"

    # Mono ray covariance must be strictly SPD with depth variance >> cross-ray variance
    cov_mono = mono_ray_covariance_world(p, "left", cfg)
    eigs_m = np.linalg.eigvalsh(cov_mono)
    assert eigs_m[0] > 0.0 and eigs_m[2] > 100.0 * eigs_m[0]

    # Joseph-form DragEKF3D: stays SPD and rejects a 1.2m ghost outlier cleanly!
    ekf = DragEKF3D(p, np.array([0.0, 2.0, 3.0]), init_kd=0.08)
    for k in range(25):
        ekf.predict(1.0 / 60.0)
        assert ekf.update(ekf.x[:3] + np.array([0.002, -0.001, 0.001]), cov_ana, max_mahalanobis=6.0) is True
        assert np.linalg.eigvalsh(ekf.P).min() > 0.0
    x_before = ekf.x.copy()
    assert ekf.update(ekf.x[:3] + np.array([-1.2, 0.4, 0.0]), cov_ana, max_mahalanobis=6.0) is False
    assert np.allclose(ekf.x, x_before)


def test_arcing_track_retains_monotonic_yz_travel_and_usb_burst_dt_floor():
    """An arcing toss rising +8 cm and falling back through its starting height Z_first must keep
    max_yz_travel_m >= 0.06 (never dropping mid-flight), while a twinkling LED stays < 0.06 m."""
    from src.live_turret_tracker import MultiTargetTracker3D, SilkyGimbalThread
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, Target3D, project_world_to_stereo

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)

    # Realistic ballistic arc moving away in +X, rising +8.5 cm to apex, then falling straight back through Z_first!
    p0 = np.array([1.90, 0.40, 1.20], dtype=float)
    v0 = np.array([2.5, 0.05, 1.30], dtype=float)  # apex at t=0.133s (+8.6 cm), back to Z_first at t=0.265s!
    # Include a 5 ms USB burst timestamp on frame #2 to verify dt_vel floor prevents 3x speed spike!
    ts_phys = [0.000, 0.017, 0.050, 0.100, 0.133, 0.180, 0.230, 0.265, 0.300]
    ts_meas = [0.000, 0.005, 0.050, 0.100, 0.133, 0.180, 0.230, 0.265, 0.300]
    for idx, (tp, tm) in enumerate(zip(ts_phys, ts_meas)):
        p = p0 + v0 * tp + np.array([0.0, 0.0, -0.5 * 9.81 * tp * tp])
        (ul, vl), (ur, vr) = project_world_to_stereo(p, cfg)
        dl = Detection2D(u=ul, v=vl, area_px=180.0, peak_intensity=40.0, diameter_px=15.0)
        dr = Detection2D(u=ur, v=vr, area_px=180.0, peak_intensity=40.0, diameter_px=15.0)
        tg = Target3D(p_world=p, diam_m=0.09, epipolar_err_px=0.0, disparity_px=ul - ur, left=dl, right=dr)
        tracks = mgr.update([tg], tm, left_blobs=[dl], right_blobs=[dr], cfg=cfg)
        assert len(tracks) == 1
        if idx == 1:
            assert tracks[0].speed_mps() < 5.0, f"5ms USB burst inflated speed: {tracks[0].speed_mps()}"
        if idx >= 4:
            # At idx=7 (t=0.265s), |p[2] - p0[2]| < 1 cm, yet max_yz_travel_m MUST stay >= 0.08 m!
            assert tracks[0].max_yz_travel_m >= 0.08, f"Lost monotonic Y/Z travel at step {idx}"

    # Verify independent Pan/Tilt accel & decel configuration & stereo_hits tracking
    g = SilkyGimbalThread(
        onboard_accel_dps2=1800, onboard_accel_pan=2800, onboard_accel_tilt=2000,
        onboard_dec_pan=3600, onboard_dec_tilt=2600,
    )
    assert g.onboard_accel_pan == 2800 and g.onboard_accel_tilt == 2000
    assert g.onboard_dec_pan == 3600 and g.onboard_dec_tilt == 2600
    assert tracks[0].stereo_hits == len(ts_phys)


def test_fire_control_ballistic_intercept_dual_target_heavy_payload():
    """Closed-loop dual-sock simulation with exact heavy-rifle limits (+13.5 deg ceiling!) and
    realistic finite RMD-X6 6:1 acceleration (P3600 / T2600 -> 510 / 346 dps^2 out).
    Verifies the CIWS-style intercept solver + Coincidence Trap hits BOTH falling socks cleanly
    without ever climbing into the +13.5 deg ceiling!"""
    from src.live_turret_tracker import (
        MultiTargetTracker3D,
        select_target_track,
        solve_turret_intercept,
        world_to_gimbal_angles,
    )
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, Target3D, project_world_to_stereo

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    gimbal_off = np.array([0.0, 0.0, 0.26], dtype=float)
    pan_lim = (-56.96, 56.24)
    tilt_lim = (-16.37, 13.51)
    a_pan_eff = (3600 / 6.0) * 0.85   # 510 dps^2 output
    a_tilt_eff = (2600 / 6.0) * 0.80  # 346 dps^2 output

    # Two simultaneous socks tossed upward at ~2.8m range, ~18 deg apart horizontally (realistic room/garage throw)
    pA0, vA0 = np.array([2.60, +0.38, 0.70]), np.array([0.3, +0.04, +2.4])   # Left (+8.5 deg)
    pB0, vB0 = np.array([2.90, -0.50, 0.65]), np.array([0.3, -0.04, +3.3])   # Right (-10 deg, slightly higher arc)

    cur_p, cur_t = 0.0, 7.5
    v_p, v_t = 0.0, 0.0
    cmd_p, cmd_t = 0.0, 7.5
    max_tilt_seen = cur_t
    active_id = None
    hits_scored = {}
    trap_ticks = 0

    dt = 1.0 / 60.0
    for step in range(90):
        t = step * dt
        pA = pA0 + vA0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
        pB = pB0 + vB0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])

        # Advance realistic finite-acceleration servo plant toward (cmd_p, cmd_t)
        for _ in range(4):
            sub_dt = dt / 4.0
            for axis in range(2):
                pos = cur_p if axis == 0 else cur_t
                vel = v_p if axis == 0 else v_t
                tgt = cmd_p if axis == 0 else cmd_t
                acc = a_pan_eff if axis == 0 else a_tilt_eff
                err = tgt - pos
                # Time-optimal bang-bang braking profile
                v_des = math.copysign(min(220.0, math.sqrt(2.0 * acc * abs(err))), err)
                dv = max(-acc * sub_dt, min(acc * sub_dt, v_des - vel))
                vel += dv
                pos += vel * sub_dt
                if axis == 0:
                    cur_p, v_p = pos, vel
                else:
                    cur_t, v_t = pos, vel
                    max_tilt_seen = max(max_tilt_seen, cur_t)

        tgts = []
        for p in (pA, pB):
            proj = project_world_to_stereo(p, cfg)
            if proj is not None and p[2] > -0.6:
                (ul, vl), (ur, vr) = proj
                dl = Detection2D(u=ul, v=vl, area_px=150.0, peak_intensity=40.0, diameter_px=14.0)
                dr = Detection2D(u=ur, v=vr, area_px=150.0, peak_intensity=40.0, diameter_px=14.0)
                tgts.append(Target3D(p_world=p, diam_m=0.09, epipolar_err_px=0.0, disparity_px=ul - ur, left=dl, right=dr))
        tracks = mgr.update(tgts, t, cfg=cfg)
        confirmed = [tr for tr in tracks if tr.hits >= 2 and tr.stereo_hits >= 2 and tr.misses <= 2 and tr.max_travel_m >= 0.06]
        chosen = select_target_track(
            confirmed, True, active_id, cur_p, cur_t, gimbal_off, 0.0, 0.0, t,
            pan_limits=pan_lim, tilt_limits=tilt_lim, a_pan_eff_dps2=a_pan_eff, a_tilt_eff_dps2=a_tilt_eff,
        )
        if chosen is not None:
            active_id = chosen.track_id
            settled = (abs(cmd_p - cur_p) <= 2.5 and abs(cmd_t - cur_t) <= 2.5)
            sol = solve_turret_intercept(
                chosen, t, cur_p, cur_t, gimbal_off, 0.0, 0.0,
                pan_lim, tilt_lim, a_pan_eff, a_tilt_eff, allow_trap=settled,
            )
            if sol["hold_trap"]:
                trap_ticks += 1
            else:
                cmd_p = max(pan_lim[0], min(pan_lim[1], sol["aim_pan"]))
                cmd_t = max(tilt_lim[0], min(tilt_lim[1], sol["aim_tilt"]))
            err_live = math.hypot(cur_p - sol["live_pan"], cur_t - sol["live_tilt"])
            if chosen.hits >= 3 and err_live <= 2.0:
                hits_scored[chosen.track_id] = (round(t * 1000), round(err_live, 2))
                chosen.engaged = True
                chosen.engaged_t = t
                active_id = None

    assert len(hits_scored) == 2, f"Expected BOTH socks hit, got: {hits_scored} (max_tilt={max_tilt_seen:.2f})"
    assert trap_ticks >= 1, "Coincidence trap should engage before firing!"
    assert max_tilt_seen <= tilt_lim[1] + 0.3, f"Tilt climbed into ceiling: {max_tilt_seen:.2f}"


def test_spatial_clutter_map_blocks_blinking_led_keeps_real_targets():
    """Verify SpatialClutterMap surgically suppresses tiny blinking LEDs without creating a 3x3 blind
    crater, NEVER learns while disarmed/soft-parked or from walking people/large socks, and NEVER
    suppresses an active confirmed track flying directly over a muted LED cell."""
    from src.live_turret_tracker import SpatialClutterMap
    from src.stereo_tracker.stereo import Detection2D

    cmap = SpatialClutterMap(1280, 800, cell_px=24, window_s=10.0, suppress_hits=8, cooldown_s=8.0, min_repeat_gap_s=0.30, max_clutter_area_px=1200.0)
    # 1. While Soft-Parked / Disarmed (learn=False), walking in front of cameras NEVER poisons any cell!
    for k in range(12):
        cmap.filter_blobs([Detection2D(u=700.0, v=520.0, area_px=400.0, peak_intensity=45.0)], now_t=k * 0.4, learn=False)
    assert len(cmap.filter_blobs([Detection2D(u=700.0, v=520.0, area_px=400.0, peak_intensity=45.0)], now_t=5.0, learn=True)) == 1

    # 2. Large walking person / sock (area > 1200 px) NEVER poisons the corridor even while armed!
    for k in range(12):
        res = cmap.filter_blobs([Detection2D(u=710.0, v=550.0, area_px=2400.0, peak_intensity=45.0)], now_t=6.0 + k * 0.4, learn=True)
        assert len(res) == 1
    assert len(cmap.filter_blobs([Detection2D(u=710.0, v=550.0, area_px=450.0, peak_intensity=45.0)], now_t=11.0, learn=True)) == 1

    # 3. Genuine stationary blinking LED (area=60, 8 flashes in exact 24x24 cell) -> surgically muted!
    for k in range(8):
        cmap.filter_blobs([Detection2D(u=1230.0, v=50.0, area_px=60.0, peak_intensity=255.0)], now_t=20.0 + k * 0.4, learn=True)
    assert cmap.filter_blobs([Detection2D(u=1230.0, v=50.0, area_px=60.0, peak_intensity=255.0)], now_t=23.5, learn=True) == []
    # Neighboring cell (25 px away) is NOT cratered!
    assert len(cmap.filter_blobs([Detection2D(u=1200.0, v=50.0, area_px=180.0, peak_intensity=45.0)], now_t=23.6, learn=True)) == 1
    # 4. Active confirmed small ball flying straight across that exact muted LED cell STILL passes via protected_pts!
    ball_over_led = Detection2D(u=1230.0, v=50.0, area_px=220.0, peak_intensity=55.0)
    assert len(cmap.filter_blobs([ball_over_led], now_t=23.7, learn=True, protected_pts=[(1226.0, 48.0)])) == 1
    # Large sock flying straight across that exact muted LED cell ALSO passes untouched!
    sock_over_led = Detection2D(u=1230.0, v=50.0, area_px=1600.0, peak_intensity=48.0)
    assert len(cmap.filter_blobs([sock_over_led], now_t=23.8, learn=True)) == 1


def test_detector_suppresses_saturated_point_lights_under_recoil():
    """Verify saturated clipped LEDs (245-255) twinkling/vibrating under tripod recoil produce
    ZERO false blobs, while both a dark sock (val=80) and bright ping-pong ball (val=165) detect cleanly!"""
    import cv2
    from src.stereo_tracker.stereo import StabilizedTemporalDetector

    h, w = 800, 1280
    base = np.full((h, w), 110, dtype=np.uint8)
    # Saturated Christmas tree cluster on far right (250-255 with bright 190 glow around it)
    cv2.circle(base, (1210, 620), 65, 195, -1)
    cv2.circle(base, (1210, 620), 40, 255, -1)
    cv2.circle(base, (1235, 45), 22, 255, -1)

    det = StabilizedTemporalDetector(diff_thresh=7, min_area_px=20.0, lag1=3, lag2=7)
    for k in range(12):
        img = base.copy()
        # Simulate local rotational edge jitter & LED blinking (255 shifting 3px onto 110 wall!)
        if k % 2 == 0:
            cv2.circle(img, (1213, 623), 40, 255, -1)
            cv2.circle(img, (1237, 47), 22, 255, -1)
        blobs = det.detect_all(img)
        assert blobs == [], f"Saturated Christmas tree leaked false blob at frame {k}: {blobs}"

    # Now toss a bright white ping-pong ball (val=165, 18px radius) in the room -> MUST detect!
    hits = 0
    for step in range(6):
        img = base.copy()
        cv2.circle(img, (520 + step * 25, 240 + step * 22), 16, 165, -1)
        blobs = det.detect_all(img)
        if step >= 1:
            assert len(blobs) == 1 and abs(blobs[0].u - (520 + step * 25)) < 8.0
            hits += 1
    assert hits == 5


def test_ceiling_entry_prediction_eliminates_wasted_pan_excursion():
    """Verify a high diagonal toss entering at PAN -18 deg / TILT +33 deg flying leftward toward PAN 0 deg
    predicts the exact ceiling-entry Pan near 0 deg instead of chasing live_pan out to -18 deg and reversing!"""
    from src.live_turret_tracker import MultiTargetTracker3D, solve_turret_intercept
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, Target3D, project_world_to_stereo

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    gimbal_off = np.array([0.0, 0.0, 0.26], dtype=float)

    # Diagonal toss from right (-0.60m Y) moving leftward (+1.3 m/s Y) high above +13.5 deg ceiling
    p0 = np.array([1.85, -0.60, 1.45], dtype=float)
    v0 = np.array([1.10, +1.35, +0.90], dtype=float)
    for k in range(7):
        t = k * (1.0 / 60.0)
        p = p0 + v0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
        (ul, vl), (ur, vr) = project_world_to_stereo(p, cfg)
        dl = Detection2D(u=ul, v=vl, area_px=150.0, peak_intensity=40.0, diameter_px=14.0)
        dr = Detection2D(u=ur, v=vr, area_px=150.0, peak_intensity=40.0, diameter_px=14.0)
        tracks = mgr.update([Target3D(p_world=p, diam_m=0.09, epipolar_err_px=0.0, disparity_px=ul - ur, left=dl, right=dr)], t, cfg=cfg)

    sol = solve_turret_intercept(
        tracks[0], 6 * (1.0 / 60.0), 0.0, 7.5, gimbal_off, 0.0, 0.0,
        (-56.96, 56.24), (-16.37, 13.51), 500.0, 340.0,
    )
    # Target is currently way over at live_pan ~ -13 deg, but will enter +12.0 deg window near PAN ~ 0..+5 deg!
    assert sol["live_pan"] < -11.0 and sol["live_tilt"] > 28.0
    assert abs(sol["aim_pan"]) < 6.0, f"Wasted excursion! Aimed {sol['aim_pan']:.1f} deg instead of ceiling-entry ~0 deg"
    assert 8.5 <= sol["aim_tilt"] <= 12.5, f"Expected calm doorway stage ~+9..11 deg, got {sol['aim_tilt']:.1f}"


def test_rmd_x6_commit_and_trim_gate_protects_braking_zone_without_starving_vernier():
    """Verify the bench-proven RMD-X6 V2 Commit-and-Trim 0xA4 gate:
      1. Settled / low-speed (|v|<=18 dps) -> NEVER starves short 0.4..3 deg vernier snaps.
      2. Early-slew refinement with ample braking runway (Test H) -> ALLOWED cleanly.
      3. Mid-slew inside braking zone or pullback behind cur_pos (Tests B/G) -> LOCKED OUT
         so RMD-X6 V2's onboard trapezoidal planner finishes at ~0.2 deg overshoot!
      4. Instant vernier unlock once |v|<=18 dps (Test I -> 0.08 deg overshoot!).
    """
    from src.live_turret_tracker import rmd_x6_should_send_a4

    a_dec = 3800.0 / 6.0  # 633.3 dps^2

    # 1. Initial command always sends
    assert rmd_x6_should_send_a4(0.0, 0.0, 12.0, None, 1.0, a_dec) is True

    # 2. Short vernier move from settled state (|v|<=18 dps): zero starvation!
    assert rmd_x6_should_send_a4(8.0, 4.0, 9.6, 8.0, 0.070, a_dec) is True
    # Too soon after previous tap (< 65 ms) for tiny 0.5 deg tweak -> don't spam launch
    assert rmd_x6_should_send_a4(8.0, 4.0, 8.5, 8.0, 0.025, a_dec) is False

    # 3. Early slew with ample runway ahead of BOTH old (12 deg) and new (10.5 deg) targets (Test H!)
    # cp=3.0, v=45 dps -> d_stop = 45^2/1266 + 1.35 = 2.95 deg -> safe_runway = 6.07 deg < rem_new(7.5 deg)
    assert rmd_x6_should_send_a4(3.0, 45.0, 10.5, 12.0, 0.080, a_dec) is True

    # 4. Mid-slew INSIDE braking zone (Test G: cp=6.6, v=82 dps, tgt 12->13 deg -> rem=6.4 < safe_runway=13.5) -> LOCKED OUT!
    assert rmd_x6_should_send_a4(6.6, 82.0, 13.0, 12.0, 0.080, a_dec) is False

    # 5. Mid-slew pullback behind cur_pos (Test B: cp=6.7, v=79 dps, tgt=4.9) -> LOCKED OUT (prevents 8.9 deg coast!)
    assert rmd_x6_should_send_a4(6.7, 79.0, 4.9, 12.0, 0.080, a_dec) is False

    # 6. Once onboard planner finishes and |v| drops <= 18 dps (Test I @ t=254ms) -> instant vernier unlock!
    assert rmd_x6_should_send_a4(10.1, 14.0, 13.0, 10.0, 0.250, a_dec) is True

    # 7. Emergency huge track switch (>=10 deg + urgent) still breaks through
    assert rmd_x6_should_send_a4(6.6, 82.0, -15.0, 12.0, 0.090, a_dec, urgent=True) is True

    # 8. Soft-Park urgent command ALWAYS sends immediately
    assert rmd_x6_should_send_a4(7.5, 40.0, 13.5, 7.5, 0.015, a_dec, urgent=True, parking=True) is True

    # 9. Gentle low-speed direction reversal (|v|<=25 dps -> <0.4 deg momentum, prevents wrong-way creeps!)
    assert rmd_x6_should_send_a4(-1.3, -22.0, +1.5, -3.3, 0.055, 5200.0 / 6.0) is True


def test_window_blind_glint_blocked_by_2d_px_travel_and_pan_lead_clamp():
    """Verify stationary 5.7m window-blind glints (<24 px image motion) never pass pixel-travel gate,
    and corrupted close-range velocity spikes can never teleport CMD Pan > 6-10 deg off live_pan."""
    from src.live_turret_tracker import MultiTargetTracker3D, solve_turret_intercept
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, Target3D, project_world_to_stereo

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)

    # 5.7m window-blind glint shimmering 2 px horizontally, followed by a RIGHT-eye-only blink
    # (exact reproducer of 00:45 v1 ID#160 bug where right-eye disparity inflated max_px_travel to 95 px!):
    for k in range(4):
        t = k * (1.0 / 60.0)
        p = np.array([5.70, 1.25 + 0.005 * k, 1.65], dtype=float)
        (ul, vl), (ur, vr) = project_world_to_stereo(p, cfg)
        dl = Detection2D(u=ul, v=vl, area_px=120.0, peak_intensity=60.0, diameter_px=12.0)
        dr = Detection2D(u=ur, v=vr, area_px=120.0, peak_intensity=60.0, diameter_px=12.0)
        if k < 3:
            tracks = mgr.update([Target3D(p_world=p, diam_m=0.06, epipolar_err_px=0.0, disparity_px=ul - ur, left=dl, right=dr)], t, cfg=cfg)
        else:
            # Right-eye-only monocular blink: MUST NOT inflate max_px_travel via stereo disparity!
            tracks = mgr.update([], t, left_blobs=[], right_blobs=[dr], cfg=cfg)
    assert tracks[0].max_px_travel < 5.0, f"Right-eye disparity corrupted max_px_travel: {tracks[0].max_px_travel:.1f}px"

    # Corrupted close-range track (v4 ID#320 style) flying laterally at 5.5 m/s @ 1.7m: aim_pan MUST stay within 6-10 deg of live_pan!
    mgr2 = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    for k in range(5):
        t = k * (1.0 / 60.0)
        p = np.array([1.75 - 1.5 * t, -0.58 + 4.5 * t, 0.55 - 0.5 * 9.81 * t * t], dtype=float)
        proj = project_world_to_stereo(p, cfg)
        if proj is not None:
            (ul, vl), (ur, vr) = proj
            dl = Detection2D(u=ul, v=vl, area_px=200.0, peak_intensity=50.0, diameter_px=16.0)
            dr = Detection2D(u=ur, v=vr, area_px=200.0, peak_intensity=50.0, diameter_px=16.0)
            tracks2 = mgr2.update([Target3D(p_world=p, diam_m=0.09, epipolar_err_px=0.0, disparity_px=ul - ur, left=dl, right=dr)], t, cfg=cfg)
    sol = solve_turret_intercept(
        tracks2[0], 4 * (1.0 / 60.0), -17.5, -1.8, np.array([0.0, 0.0, 0.26]), 0.0, 0.0,
        (-56.96, 56.24), (-16.37, 13.51), 774.0, 397.0, allow_trap=False,
    )
    assert abs(sol["aim_pan"] - sol["live_pan"]) <= 6.05, f"Pan lead teleported: aim={sol['aim_pan']:.1f} vs live={sol['live_pan']:.1f}"


def test_uncatchable_falling_target_never_dives_into_floor():
    """Verify solve_turret_intercept refuses to bury the heavy rifle nose-down at -15..-16 deg
    chasing an already-falling, physically uncatchable target into the floor."""
    from src.live_turret_tracker import MultiTargetTracker3D, solve_turret_intercept
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, Target3D, project_world_to_stereo

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    gimbal_off = np.array([0.0, 0.0, 0.26], dtype=float)
    # Sock falling fast at -4.5 m/s already below 0 deg while barrel is at (+10 deg Pan, +9 deg Tilt)
    p0 = np.array([2.5, -0.45, 0.45], dtype=float)
    v0 = np.array([0.4, 0.0, -4.2], dtype=float)
    for k in range(6):
        t = k * (1.0 / 60.0)
        p = p0 + v0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
        proj = project_world_to_stereo(p, cfg)
        if proj is not None:
            (ul, vl), (ur, vr) = proj
            dl = Detection2D(u=ul, v=vl, area_px=220.0, peak_intensity=45.0, diameter_px=16.0)
            dr = Detection2D(u=ur, v=vr, area_px=220.0, peak_intensity=45.0, diameter_px=16.0)
            tracks = mgr.update([Target3D(p_world=p, diam_m=0.09, epipolar_err_px=0.0, disparity_px=ul - ur, left=dl, right=dr)], t, cfg=cfg)
    sol = solve_turret_intercept(
        tracks[0], 5 * (1.0 / 60.0), +10.0, +9.0, gimbal_off, 0.0, 0.0,
        (-56.96, 56.24), (-16.37, 13.51), 440.0, 310.0, allow_trap=False,
    )
    assert not sol["feasible"], "Target falling past floor from 20 deg away should be infeasible!"
    assert sol["aim_tilt"] >= -1.0, f"Drove into floor on uncatchable target: aim_tilt={sol['aim_tilt']:.1f}"


def test_closed_loop_staggered_double_on_validated_rmd_x6_plant():
    """Full end-to-end closed-loop test on the bench-verified RMD-X6 V2 onboard-trapezoidal plant
    (including mid-slew braking-zone planner-reset coast penalty!) with alternating 9ms/25ms USB jitter
    + 1.0px stereo noise: verifies 2/2 double kill, zero overshoot, zero ceiling slams, and zero floor dives."""
    from src.live_turret_tracker import (
        MultiTargetTracker3D,
        rmd_x6_should_send_a4,
        select_target_track,
        solve_turret_intercept,
    )
    from src.stereo_tracker.stereo import (
        Detection2D,
        StereoRigConfig,
        Target3D,
        project_world_to_stereo,
        triangulate_3d,
    )

    rng = np.random.default_rng(7)
    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    gimbal_off = np.array([0.0, 0.0, 0.26], dtype=float)
    pan_lim, tilt_lim = (-56.96, 56.24), (-16.37, 13.51)
    acc_p, dec_p, acc_t, dec_t = 500.0, 633.3, 366.7, 433.3
    a_pan_eff = (2.0 * acc_p * dec_p) / (acc_p + dec_p)
    a_tilt_eff = (2.0 * acc_t * dec_t) / (acc_t + dec_t)

    # Staggered double: Target #1 at -12 deg, Target #2 at -16 deg 0.40s later (modeled directly on live v13!)
    targets_spec = [
        (0.05, np.array([2.4, -0.54, 1.20]), np.array([1.2, 0.18, 0.3]), 0.09),
        (0.45, np.array([2.8, -0.82, 1.50]), np.array([0.9, 0.20, 1.0]), 0.09),
    ]
    # [pos, vel, v_ref, cmd_pos, cmd_spd, coast_until_t]
    st_p = [0.0, 0.0, 0.0, 0.0, 230.0, -1.0]
    st_t = [7.5, 0.0, 0.0, 7.5, 180.0, -1.0]
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    active_id = None
    tgt_p, tgt_t, ff_p, ff_t = 0.0, 7.5, 0.0, 0.0
    urgent = gentle = False
    ls_p, ls_t, la4_p, la4_t = None, None, -10.0, -10.0
    ev_p = ev_t = 0.0
    pp_prev, pt_prev, pm_t = 0.0, 7.5, 0.0
    hits = {}
    min_tilt = max_tilt = 7.5

    cam_times, tc_c = [], 0.0
    for i in range(120):
        cam_times.append(tc_c)
        tc_c += 0.009 if i % 2 == 0 else 0.025
    ci = 0
    dt_c = 1.0 / 75.0
    t = 0.0
    while t < 1.60:
        cp, ct = st_p[0], st_t[0]
        spd_p = 35.0 if gentle else 230.0
        spd_t = 35.0 if gentle else 180.0
        if rmd_x6_should_send_a4(cp, ev_p, tgt_p, ls_p, t - la4_p, dec_p, urgent=urgent, gentle=gentle):
            # Model real RMD-X6 V2 mid-slew braking-zone corruption: if interrupted inside d_stop, coast 90ms!
            if abs(st_p[1]) > 20.0:
                sgn_v = 1.0 if st_p[1] >= 0.0 else -1.0
                d_s = (st_p[1] ** 2) / (2.0 * dec_p)
                if (tgt_p - cp) * sgn_v <= d_s:
                    st_p[5] = max(st_p[5], t + 0.090)
            st_p[3], st_p[4] = tgt_p, spd_p
            ls_p, la4_p = tgt_p, t
        if rmd_x6_should_send_a4(ct, ev_t, tgt_t, ls_t, t - la4_t, dec_t, urgent=urgent, gentle=gentle):
            if abs(st_t[1]) > 20.0:
                sgn_v = 1.0 if st_t[1] >= 0.0 else -1.0
                d_s = (st_t[1] ** 2) / (2.0 * dec_t)
                if (tgt_t - ct) * sgn_v <= d_s:
                    st_t[5] = max(st_t[5], t + 0.090)
            st_t[3], st_t[4] = tgt_t, spd_t
            ls_t, la4_t = tgt_t, t
        urgent = False
        for _ in range(7):
            sub = dt_c / 7.0
            for arr, aa, ad in ((st_p, acc_p, dec_p), (st_t, acc_t, dec_t)):
                if t < arr[5]:
                    # Ballistic coast when mid-slew braking zone was corrupted!
                    arr[0] += arr[1] * sub
                    continue
                err = arr[3] - arr[0]
                sgn = 1.0 if err >= 0.0 else -1.0
                # Onboard RMD-X6 V2 trapezoidal lookahead profile (calibrated to bench Tests A/F: 0.20 deg OVR, 231ms/87ms!)
                v_trap = sgn * min(arr[4], math.sqrt(1.85 * ad * abs(err)))
                if abs(err) < 0.25:
                    v_trap = max(-arr[4], min(arr[4], 35.0 * err))
                dv = v_trap - arr[2]
                same = (arr[2] * dv > 0.0) and (abs(v_trap) > abs(arr[2]))
                lim = (aa if same else ad) * sub
                arr[2] += max(-lim, min(lim, dv))
                arr[1] += (sub / (0.008 + sub)) * (arr[2] - arr[1])
                arr[0] += arr[1] * sub
        min_tilt = min(min_tilt, st_t[0])
        max_tilt = max(max_tilt, st_t[0])
        dtm = max(0.005, t + dt_c - pm_t)
        ev_p = 0.35 * ev_p + 0.65 * ((st_p[0] - pp_prev) / dtm)
        ev_t = 0.35 * ev_t + 0.65 * ((st_t[0] - pt_prev) / dtm)
        pp_prev, pt_prev, pm_t = st_p[0], st_t[0], t + dt_c

        while ci < len(cam_times) and cam_times[ci] <= t + dt_c:
            t_cap = cam_times[ci]
            t_sh = t_cap - 0.012
            ci += 1
            tgts = []
            for t0_s, p0, v0, diam in targets_spec:
                tau = t_sh - t0_s
                if tau < 0:
                    continue
                pt_w = p0 + v0 * tau + np.array([0.0, 0.0, -0.5 * 9.81 * tau * tau])
                if pt_w[2] < -0.55:
                    continue
                proj = project_world_to_stereo(pt_w, cfg)
                if proj is not None:
                    (ul, vl), (ur, vr) = proj
                    nl, nr = rng.normal(0, 1.0, 2), rng.normal(0, 1.0, 2)
                    dl = Detection2D(u=ul + nl[0], v=vl + nl[1], area_px=300.0, peak_intensity=45.0, diameter_px=18.0)
                    dr = Detection2D(u=ur + nr[0], v=vr + nr[1], area_px=300.0, peak_intensity=45.0, diameter_px=18.0)
                    pw = triangulate_3d(dl, dr, cfg)
                    if pw is not None:
                        tgts.append(Target3D(p_world=pw, diam_m=diam, epipolar_err_px=abs(dl.v - dr.v), disparity_px=dl.u - dr.u, left=dl, right=dr))
            tracks = mgr.update(tgts, t_sh, cfg=cfg)
            confirmed = []
            for tr in tracks:
                if tr.misses > (4 if tr.stereo_hits >= 4 else 2):
                    continue
                if tr.confirmed_once:
                    if tr.speed_mps() <= 11.0:
                        confirmed.append(tr)
                    continue
                if tr.hits < 3 or tr.stereo_hits < 3 or tr.max_travel_m < 0.10 or tr.max_yz_travel_m < 0.08:
                    continue
                tr.confirmed_once = True
                confirmed.append(tr)
            chosen = select_target_track(
                confirmed, True, active_id, st_p[0], st_t[0], gimbal_off, 0.0, 0.0, t_cap,
                pan_limits=pan_lim, tilt_limits=tilt_lim, a_pan_eff_dps2=a_pan_eff, a_tilt_eff_dps2=a_tilt_eff,
                cur_v_pan=ev_p, cur_v_tilt=ev_t,
            )
            if chosen is not None:
                sw = chosen.track_id != active_id
                active_id = chosen.track_id
                settled = abs(ev_p) <= 18.0 and abs(ev_t) <= 18.0 and abs(tgt_p - st_p[0]) <= 1.2 and abs(tgt_t - st_t[0]) <= 1.2
                sol = solve_turret_intercept(
                    chosen, t_cap, st_p[0], st_t[0], gimbal_off, 0.0, 0.0,
                    pan_lim, tilt_lim, a_pan_eff, a_tilt_eff, base_lead_s=0.055,
                    allow_trap=settled, cur_v_pan=ev_p, cur_v_tilt=ev_t,
                )
                if sol["feasible"] and not sol["hold_trap"] and sol["live_tilt"] <= tilt_lim[1]:
                    chosen.last_aim_tilt = sol["aim_tilt"]
                if sol["hold_trap"]:
                    if abs(tgt_p - st_p[0]) > 0.60 or abs(tgt_t - st_t[0]) > 0.60:
                        tgt_p, tgt_t, ff_p, ff_t, gentle = st_p[0], st_t[0], 0.0, 0.0, False
                elif sol["feasible"] or sol["live_tilt"] >= st_t[0] - 2.0:
                    tgt_p, tgt_t, ff_p, ff_t, gentle = sol["aim_pan"], sol["aim_tilt"], sol["ff_vp"], sol["ff_vt"], False
                    if sw or chosen.hits == 3:
                        urgent = True
                err_tot = math.hypot(st_p[0] - sol["live_pan"], st_t[0] - sol["live_tilt"])
                if chosen.hits >= 3 and err_tot <= 1.6:
                    hits[chosen.track_id] = round(err_tot, 2)
                    chosen.engaged = True
                    chosen.engaged_t = t_cap
                    active_id = None
                    tgt_p, tgt_t, ff_p, ff_t, gentle = st_p[0], 7.5, 0.0, 0.0, True
                    urgent = True
        t += dt_c

    assert len(hits) == 2, f"Expected 2/2 double kill on staggered v13 scenario, got {hits}"
    assert min_tilt >= -6.0, f"Unexpected floor dive: min_tilt={min_tilt:.1f}"
    assert max_tilt <= tilt_lim[1] + 0.5, f"Ceiling overshoot: max_tilt={max_tilt:.1f}"


def test_ballistic_parallax_sign_and_fixed_point_lead():
    """Verify 74.5 mm below-axis barrel parallax pitches UP (+Tilt), optical mode is
    bit-identical, and fixed-point flight-time + solenoid latency predicts exact hit point."""
    from sim.ballistics_sim import DragEKF3D
    from src.live_turret_tracker import (
        Track3D,
        compute_ballistic_aim_angles,
        solve_turret_intercept,
        world_to_gimbal_angles,
    )

    gimbal_off = np.array([0.0, 0.0, 0.26], dtype=float)
    # 1. Stationary point at 2.0 m and 3.0 m -> verify exact upward +atan2(0.0745, R) parallax
    for rng_x, exp_par in ((2.0, math.degrees(math.atan2(0.0745, 2.0))), (3.0, math.degrees(math.atan2(0.0745, 3.0)))):
        p_stat = np.array([rng_x, 0.0, 0.26], dtype=float)
        tr_s = Track3D(
            track_id=1, first_t=0.0, last_t=1.0,
            p_first=p_stat.copy(), p_raw=p_stat.copy(),
            diam_m=0.04, hits=5, stereo_hits=5, vel_est=np.zeros(3),
        )
        p_opt, t_opt, _, tb0, par0, _ = compute_ballistic_aim_angles(
            tr_s, 1.0, 0.0, gimbal_off, 2.1, -0.1,
        )
        p_ref, t_ref = world_to_gimbal_angles(p_stat, gimbal_off, 2.1, -0.1)
        assert abs(p_opt - p_ref) < 1e-12 and abs(t_opt - t_ref) < 1e-12
        assert tb0 == 0.0 and par0 == 0.0

        p_bal, t_bal, r_bal, tb_s, par_deg, _ = compute_ballistic_aim_angles(
            tr_s, 1.0, 0.0, gimbal_off, 2.1, -0.1,
            cam_to_barrel_dz_m=0.0745, bb_mps=88.0, fire_latency_s=0.022,
        )
        assert abs(p_bal - p_opt) < 1e-9
        assert abs(par_deg - exp_par) < 0.01
        assert abs((t_bal - t_opt) - exp_par) < 0.01, f"Parallax must pitch UP (+{exp_par:.2f} deg), got {t_bal - t_opt:+.2f}"
        assert abs(tb_s - (0.022 + rng_x / 88.0)) < 1e-4

    # 2. Fast laterally + vertically moving ping-pong ball at 2.8 m: verify lead shifts aim AHEAD!
    p0 = np.array([2.80, -0.40, 0.65], dtype=float)
    v0 = np.array([0.0, 3.5, -2.5], dtype=float)
    tr_m = Track3D(
        track_id=2, first_t=0.0, last_t=1.0,
        p_first=p0.copy(), p_raw=p0.copy(),
        diam_m=0.04, hits=6, stereo_hits=6, vel_est=v0.copy(),
        ekf=DragEKF3D(p0, v0, init_kd=0.0),
    )
    p_now, t_now, _, _, _, _ = compute_ballistic_aim_angles(tr_m, 1.0, 0.0, gimbal_off)
    p_lead, t_lead, r_hit, tb_m, par_m, p_hit = compute_ballistic_aim_angles(
        tr_m, 1.0, 0.0, gimbal_off,
        cam_to_barrel_dz_m=0.0745, bb_mps=88.0, fire_latency_s=0.022,
    )
    # Moving +Y (left) at 3.5 m/s over ~54 ms -> +19 cm left -> Pan MUST lead LEFT (+3.8 deg)!
    assert 0.050 <= tb_m <= 0.060
    assert (p_lead - p_now) > 3.0, f"Expected strong +Pan ballistic lead, got {p_lead - p_now:+.2f} deg"
    # Verify solve_turret_intercept integrates ballistic offset cleanly
    sol = solve_turret_intercept(
        tr_m, 1.0, p_lead, t_lead, gimbal_off, 0.0, 0.0,
        (-56.96, 56.24), (-16.37, 13.51), 500.0, 360.0,
        allow_trap=True, cam_to_barrel_dz_m=0.0745, bb_mps=88.0, fire_latency_s=0.022,
    )
    assert sol["hold_trap"] is True
    assert abs(sol["parallax_deg"] - par_m) < 0.05
    assert abs(sol["t_ballistic_s"] - tb_m) < 1e-4


def test_high_inward_diagonal_toss_no_pan_fling_or_ceiling_slam():
    """Exact reproduction of garage 23:08 v1/v3/v4/v6: high-right inward diagonal toss entering
    above +13.5 deg ceiling at Pan -17 deg and dropping through (-3 deg, +3..+6 deg).
    Verifies zero -15 deg Pan fling, zero +12.5 deg ceiling-rafter slam, and fast mid-air lock!"""
    from src.live_turret_tracker import (
        MultiTargetTracker3D,
        rmd_x6_should_send_a4,
        solve_turret_intercept,
    )
    from src.stereo_tracker.stereo import (
        Detection2D,
        StereoRigConfig,
        Target3D,
        project_world_to_stereo,
        triangulate_3d,
    )

    rng = np.random.default_rng(19)
    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    gimbal_off = np.array([0.0, 0.0, 0.26], dtype=float)
    pan_lim, tilt_lim = (-56.96, 56.24), (-16.37, 13.51)
    acc_p, dec_p, acc_t, dec_t = 3600.0 / 6.0, 4400.0 / 6.0, 3000.0 / 6.0, 3600.0 / 6.0
    a_pan_eff = (2.0 * acc_p * dec_p) / (acc_p + dec_p)
    a_tilt_eff = (2.0 * acc_t * dec_t) / (acc_t + dec_t)

    # High-right inward toss: enters at ~2.2 m, Pan -18 deg, Tilt +31 deg, flying toward (-3 deg, +4 deg)
    p0 = np.array([2.15, -0.70, 1.55], dtype=float)
    v0 = np.array([1.85, +1.05, +0.35], dtype=float)

    st_p = [0.0, 0.0, 0.0, 0.0, 230.0, -1.0]
    st_t = [7.5, 0.0, 0.0, 7.5, 180.0, -1.0]
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    tgt_p, tgt_t = 0.0, 7.5
    ls_p = ls_t = None
    la4_p = la4_t = -10.0
    ev_p = ev_t = 0.0
    pp_prev, pt_prev, pm_t = 0.0, 7.5, 0.0
    min_pan = 0.0
    max_tilt = 7.5
    lock_info = None
    first_seen_t = None

    dt_c = 1.0 / 60.0
    for step in range(55):
        t = step * dt_c
        pt_w = p0 + v0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
        proj = project_world_to_stereo(pt_w, cfg)
        tgts = []
        if proj is not None and pt_w[2] > -0.4:
            (ul, vl), (ur, vr) = proj
            nl, nr = rng.normal(0, 0.7, 2), rng.normal(0, 0.7, 2)
            dl = Detection2D(u=ul + nl[0], v=vl + nl[1], area_px=120.0, peak_intensity=65.0, diameter_px=12.0)
            dr = Detection2D(u=ur + nr[0], v=vr + nr[1], area_px=120.0, peak_intensity=65.0, diameter_px=12.0)
            pw = triangulate_3d(dl, dr, cfg)
            if pw is not None:
                tgts.append(Target3D(p_world=pw, diam_m=0.04, epipolar_err_px=abs(dl.v - dr.v), disparity_px=dl.u - dr.u, left=dl, right=dr))
        tracks = mgr.update(tgts, t, cfg=cfg)
        tr = tracks[0] if tracks and tracks[0].hits >= 3 else None
        urgent = False
        if tr is not None:
            if first_seen_t is None:
                first_seen_t = t
            settled = abs(ev_p) <= 18.0 and abs(ev_t) <= 18.0 and abs(tgt_p - st_p[0]) <= 1.2 and abs(tgt_t - st_t[0]) <= 1.2
            sol = solve_turret_intercept(
                tr, t, st_p[0], st_t[0], gimbal_off, 0.0, 0.0,
                pan_lim, tilt_lim, a_pan_eff, a_tilt_eff,
                base_lead_s=0.055, allow_trap=settled,
                cur_v_pan=ev_p, cur_v_tilt=ev_t,
                cam_to_barrel_dz_m=0.0745, bb_mps=115.0, fire_latency_s=0.024,
            )
            if sol["feasible"] and not sol["hold_trap"] and sol["live_tilt"] <= tilt_lim[1]:
                tr.last_aim_tilt = sol["aim_tilt"]
            if sol["hold_trap"]:
                if abs(tgt_p - st_p[0]) > 0.60 or abs(tgt_t - st_t[0]) > 0.60:
                    tgt_p, tgt_t = st_p[0], st_t[0]
            elif sol["feasible"] or sol["live_tilt"] >= st_t[0] - 2.0:
                tgt_p, tgt_t = sol["aim_pan"], sol["aim_tilt"]
                urgent = (tr.hits == 4)
            err_tot = math.hypot(st_p[0] - sol["live_pan"], st_t[0] - sol["live_tilt"])
            if lock_info is None and tr.hits >= 4 and err_tot <= 1.35:
                lock_info = ((t - first_seen_t) * 1000.0, st_p[0], st_t[0], err_tot)

        if rmd_x6_should_send_a4(st_p[0], ev_p, tgt_p, ls_p, t - la4_p, dec_p, urgent=urgent):
            st_p[3] = tgt_p
            ls_p, la4_p = tgt_p, t
        if rmd_x6_should_send_a4(st_t[0], ev_t, tgt_t, ls_t, t - la4_t, dec_t, urgent=urgent):
            st_t[3] = tgt_t
            ls_t, la4_t = tgt_t, t
        for _ in range(7):
            sub = dt_c / 7.0
            for arr, aa, ad in ((st_p, acc_p, dec_p), (st_t, acc_t, dec_t)):
                err = arr[3] - arr[0]
                sgn = 1.0 if err >= 0.0 else -1.0
                v_trap = sgn * min(arr[4], math.sqrt(1.85 * ad * abs(err)))
                if abs(err) < 0.25:
                    v_trap = max(-arr[4], min(arr[4], 35.0 * err))
                dv = v_trap - arr[2]
                same = (arr[2] * dv > 0.0) and (abs(v_trap) > abs(arr[2]))
                lim = (aa if same else ad) * sub
                arr[2] += max(-lim, min(lim, dv))
                arr[1] += (sub / (0.008 + sub)) * (arr[2] - arr[1])
                arr[0] += arr[1] * sub
        min_pan = min(min_pan, st_p[0])
        max_tilt = max(max_tilt, st_t[0])
        ev_p = 0.35 * ev_p + 0.65 * ((st_p[0] - pp_prev) / dt_c)
        ev_t = 0.35 * ev_t + 0.65 * ((st_t[0] - pt_prev) / dt_c)
        pp_prev, pt_prev = st_p[0], st_t[0]

    assert lock_info is not None, f"Failed to lock high-right inward toss (min_pan={min_pan:.1f}, max_tilt={max_tilt:.1f})"
    lock_ms, lp, lt, lerr = lock_info
    assert min_pan >= -9.5, f"Wrong-way outward Pan fling! min_pan={min_pan:.1f} deg"
    assert max_tilt <= 10.2, f"Wasted ceiling-rafter climb! max_tilt={max_tilt:.1f} deg"
    assert lock_ms <= 450.0, f"Lock too late: {lock_ms:.0f} ms (tilt={lt:+.1f} deg)"
    assert lt >= 0.0, f"Locked down at floor instead of mid-air: tilt={lt:+.1f} deg"


def test_modular_hud_and_cli_helpers():
    """Verify extracted HUD renderer, CLI parser, and track confirmation helper run cleanly."""
    from src.live_turret_tracker import build_arg_parser, confirm_projectile_tracks
    from src.turret_control.hud import brighten_elp, draw_elp_reticle, render_live_dashboard

    ap = build_arg_parser()
    args = ap.parse_args(["--no-motors", "--hz", "60"])
    assert args.no_motors is True
    assert args.hz == 60

    dark = np.full((360, 640, 3), 25, dtype=np.uint8)
    lifted = brighten_elp(dark)
    assert float(lifted.mean()) > float(dark.mean())

    ret_img = draw_elp_reticle(
        dark, locked=True, fired=True, has_aim=True,
        info_top="TEST", info_bot="BOT", parallax_deg=1.4, is_live_pulse=True,
    )
    assert ret_img.shape == (360, 640, 3)

    gl = np.full((800, 1280), 80, dtype=np.uint8)
    gst = {
        "connected": True, "armed": False, "parking": False, "pan_deg": 0.0, "tilt_deg": 7.5,
        "hz": 55.0, "iq": (0.0, 0.0), "temp": (25, 25), "fault": None,
    }
    dash = render_live_dashboard(
        last_gl=gl, last_gr=gl, last_bl_l=[], last_bl_r=[], last_tgts=[], last_tracks=[],
        elp_frame=dark, elp_fps=60.0, gst=gst, fps=60, last_skew=0.1, diff_thresh=7,
        trigger_on=True, multi_mode=False, small_ball_only=False, live_fire=False,
        pico_connected=False, solenoid_muted=False, deadman_held=False, deadman_age_s=99.0,
        pulse_ms=45, live_pulses=0, virtual_shots=0, last_lock_ms=None, last_shot_err=None,
        last_aim=None, last_live_aim=None, last_parallax_deg=0.0, last_ballistic_ms=0.0,
        fire_err_deg=1.6, fired_now=False, last_fire_was_live=False, clip_badge="",
        pan_trim_deg=0.0, tilt_trim_deg=0.0, active_track_id=None, standby_tilt_deg=7.5, recording=False,
    )
    assert dash.shape == (760, 1280, 3)
    assert confirm_projectile_tracks([], 1.0, np.zeros(3), 0.0, 0.0, 13.5) == []
