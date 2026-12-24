"""Stereo projection/triangulation, stabilized temporal detection, shadow & contrast tests."""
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




def test_stereo_projection_and_triangulation_roundtrip():
    cfg = StereoRigConfig(f_px=1333.3, baseline_m=0.560, mount_pitch_deg=25.0)
    for true_p in [
        np.array([10.0, 0.0, 4.5]),
        np.array([14.0, -3.2, 6.8]),
        np.array([8.5, 2.1, 3.1]),
    ]:
        proj = project_world_to_stereo(true_p, cfg)
        assert proj is not None
        (ul, vl), (ur, vr) = proj
        est = triangulate_3d(Detection2D(ul, vl, 50, 200), Detection2D(ur, vr, 50, 200), cfg)
        assert est is not None
        assert np.linalg.norm(est - true_p) < 1e-6


def test_stereo_rejects_epipolar_mismatch():
    cfg = StereoRigConfig(max_epipolar_err_px=3.0)
    bad = triangulate_3d(Detection2D(700, 400, 30, 200), Detection2D(640, 415, 30, 200), cfg)
    assert bad is None


def test_stabilized_temporal_detector_survives_tripod_earthquake_and_lamp():
    """Verify StabilizedTemporalDetector rejects +-18px shake & 16px slip with ceiling lamp & blinds,
    while catching a moving object crossing right across the ceiling lamp."""
    import cv2
    from src.stereo_tracker.stereo import StabilizedTemporalDetector

    h, w = 800, 1280
    base = np.full((h, w), 115, dtype=np.uint8)
    # Bright ceiling lamp right in upper middle (255)
    cv2.circle(base, (640, 320), 55, 255, -1)
    cv2.GaussianBlur(base, (15, 15), 0, dst=base)
    # High-contrast horizontal window blinds along bottom half (40 / 210 stripes)
    for y in range(520, 760, 16):
        cv2.rectangle(base, (180, y), (1100, y + 7), 40, -1)
        cv2.rectangle(base, (180, y + 8), (1100, y + 15), 210, -1)

    def render(dx: float, dy: float, target: tuple[int, int, int] | None = None) -> np.ndarray:
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        img = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if target is not None:
            cx, cy, val = target
            cv2.circle(img, (cx, cy), 22, val, -1)
        return img

    det = StabilizedTemporalDetector(diff_thresh=10, min_area_px=20.0, lag1=2, lag2=4)
    # Prime 5 static frames
    for _ in range(5):
        assert det.detect_all(render(0.0, 0.0)) == []

    # 1. Violent tripod recoil (+-18 px) followed by permanent 16 px slip -> ZERO false blobs!
    shake_seq = [(4.0, -2.0), (-9.0, 5.0), (-18.0, -9.0), (-11.0, 6.0), (-16.0, -1.0), (-16.0, 0.0), (-16.0, 0.0)]
    for dx, dy in shake_seq:
        blobs = det.detect_all(render(dx, dy))
        assert blobs == [], f"False blobs during tripod shake/slip ({dx}, {dy}): {blobs}"

    # 2. Dark object (val=80) crossing right over the bright ceiling lamp (255) while slipped -16 px!
    hits = 0
    for step in range(8):
        tx = 500 + step * 35
        ty = 260 + step * 18
        blobs = det.detect_all(render(-16.0, 0.0, target=(tx, ty, 80)))
        if step >= 1:
            assert len(blobs) >= 1, f"Missed target at step {step} ({tx}, {ty})"
            assert abs(blobs[0].u - tx) < 8.0 and abs(blobs[0].v - ty) < 8.0
            hits += 1
    assert hits == 7


def test_monocular_ray_continuation_exact_roundtrip_and_bridge():
    """Verify backproject_mono_3d is exact inverse of project_world_to_stereo and bridges 1-eye drops."""
    from src.stereo_tracker.stereo import (
        Detection2D,
        StereoRigConfig,
        Target3D,
        backproject_mono_3d,
        project_world_to_stereo,
        world_z_cam,
    )
    from src.live_turret_tracker import MultiTargetTracker3D

    cfg = StereoRigConfig(width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546, mount_pitch_deg=28.0)
    p_true = np.array([1.85, 0.22, 0.78], dtype=float)
    (ul, vl), (ur, vr) = project_world_to_stereo(p_true, cfg)
    zc = world_z_cam(p_true, cfg)
    assert np.allclose(backproject_mono_3d(ul, vl, zc, "left", cfg), p_true, atol=1e-9)
    assert np.allclose(backproject_mono_3d(ur, vr, zc, "right", cfg), p_true, atol=1e-9)

    # Simulate sock tracked in stereo for 2 frames, then Right eye goes blind for 10 frames!
    tr_mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    for k in range(12):
        t = k * (1.0 / 60.0)
        p = np.array([1.50, 0.15, 0.90 - 0.05 * k - 0.5 * 9.81 * t * t])
        proj = project_world_to_stereo(p, cfg)
        assert proj is not None
        (u_l, v_l), (u_r, v_r) = proj
        dl = Detection2D(u=u_l, v=v_l, area_px=120.0, peak_intensity=30.0, diameter_px=12.0)
        dr = Detection2D(u=u_r, v=v_r, area_px=120.0, peak_intensity=30.0, diameter_px=12.0)
        if k < 2:
            tgts = [Target3D(p_world=p, diam_m=0.06, epipolar_err_px=0.0, disparity_px=u_l - u_r, left=dl, right=dr)]
            tracks = tr_mgr.update(tgts, t, left_blobs=[dl], right_blobs=[dr], cfg=cfg)
        else:
            # Right eye completely blind (dark wall!) -> Left eye MUST keep track alive and accurate!
            tracks = tr_mgr.update([], t, left_blobs=[dl], right_blobs=[], cfg=cfg)
        assert len(tracks) == 1
        assert tracks[0].misses == 0
        assert float(np.linalg.norm(tracks[0].p_raw - p)) < 0.06
    assert tracks[0].hits == 12


def test_recoil_epipolar_and_multitarget_mono_blob_isolation():
    """Verify recoil dynamic epipolar matching and that monocular continuation never steals
    another track's 2D blob when two targets cross close together."""
    from src.stereo_tracker.stereo import (
        Detection2D,
        StereoRigConfig,
        Target3D,
        match_stereo_targets,
        project_world_to_stereo,
    )
    from src.live_turret_tracker import MultiTargetTracker3D

    cfg = StereoRigConfig(
        width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546,
        mount_pitch_deg=28.0, max_epipolar_err_px=18.0,
    )
    # 22 px epipolar flex: rejected when steady (18 px), accepted during active recoil (28 px)!
    dl = Detection2D(u=780.0, v=300.0, area_px=400.0, peak_intensity=35.0, diameter_px=22.5)
    dr = Detection2D(u=630.0, v=322.0, area_px=380.0, peak_intensity=35.0, diameter_px=22.0)
    assert match_stereo_targets([dl], [dr], cfg, min_diam_m=0.012, max_diam_m=0.95) == []
    tgts_recoil = match_stereo_targets(
        [dl], [dr], cfg, min_diam_m=0.012, max_diam_m=0.95, max_epipolar_err_px=28.0,
    )
    assert len(tgts_recoil) == 1

    # Two tracks near each other: Track 1 matches in stereo, Track 2 loses BOTH eyes ->
    # Track 2 MUST miss rather than stealing Track 1's already-used 2D blob!
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    p1 = np.array([3.6, 0.10, 1.80])
    p2 = np.array([3.6, 0.25, 1.85])
    for k in range(2):
        t = k * (1.0 / 60.0)
        (ul1, vl1), (ur1, vr1) = project_world_to_stereo(p1 + np.array([0, 0, -0.04 * k]), cfg)
        (ul2, vl2), (ur2, vr2) = project_world_to_stereo(p2 + np.array([0, 0, -0.04 * k]), cfg)
        b1l = Detection2D(ul1, vl1, 300, 30, 19.5)
        b1r = Detection2D(ur1, vr1, 300, 30, 19.5)
        b2l = Detection2D(ul2, vl2, 300, 30, 19.5)
        b2r = Detection2D(ur2, vr2, 300, 30, 19.5)
        tg1 = Target3D(p1 + np.array([0, 0, -0.04 * k]), 0.08, 0.0, ul1 - ur1, b1l, b1r)
        tg2 = Target3D(p2 + np.array([0, 0, -0.04 * k]), 0.08, 0.0, ul2 - ur2, b2l, b2r)
        mgr.update([tg1, tg2], t, left_blobs=[b1l, b2l], right_blobs=[b1r, b2r], cfg=cfg)

    # Frame 3: only Track 1's blobs exist (Track 2 vanished) -> Track 2 MUST NOT steal b1l/b1r!
    (ul1, vl1), (ur1, vr1) = project_world_to_stereo(p1 + np.array([0, 0, -0.08]), cfg)
    b1l = Detection2D(ul1, vl1, 300, 30, 19.5)
    b1r = Detection2D(ur1, vr1, 300, 30, 19.5)
    tg1 = Target3D(p1 + np.array([0, 0, -0.08]), 0.08, 0.0, ul1 - ur1, b1l, b1r)
    tracks = mgr.update([tg1], 2.0 / 60.0, left_blobs=[b1l], right_blobs=[b1r], cfg=cfg)
    by_id = {tr.track_id: tr for tr in tracks}
    assert by_id[1].misses == 0
    assert by_id[2].misses == 1


def test_global_monotonic_matcher_eliminates_same_height_ghost():
    """Exact reproduction of volley_184752: two socks at the EXACT same height where the
    bogus cross-match ghost has BETTER (0 px) epipolar error than the true matches (1.5 px).
    Global max-cardinality monotonic matcher MUST recover BOTH real 2.5m targets and ZERO ghost."""
    from src.stereo_tracker.stereo import (
        Detection2D,
        StereoRigConfig,
        match_stereo_targets,
        project_world_to_stereo,
    )

    cfg = StereoRigConfig(
        width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546,
        mount_pitch_deg=28.0, max_epipolar_err_px=18.0,
    )
    p_left = np.array([2.50, 0.35, 1.85])
    p_right = np.array([2.50, -0.35, 1.85])
    (ul1, vl1), (ur1, vr1) = project_world_to_stereo(p_left, cfg)
    (ul2, vl2), (ur2, vr2) = project_world_to_stereo(p_right, cfg)

    # Deliberately give the bogus cross-match (L_right, R_left) 0.0 px epipolar error
    # while true matches have 1.5 px epipolar error — greedy matcher would FAIL here!
    b_l1 = Detection2D(ul1, vl1 - 0.75, area_px=900.0, peak_intensity=40.0, diameter_px=34.0)
    b_r1 = Detection2D(ur1, vr1 + 0.75, area_px=900.0, peak_intensity=40.0, diameter_px=34.0)
    b_l2 = Detection2D(ul2, vl2 + 0.75, area_px=900.0, peak_intensity=40.0, diameter_px=34.0)
    b_r2 = Detection2D(ur2, vr2 - 0.75, area_px=900.0, peak_intensity=40.0, diameter_px=34.0)

    tgts = match_stereo_targets(
        [b_l1, b_l2], [b_r1, b_r2], cfg,
        min_diam_m=0.012, max_diam_m=0.95, min_range_m=0.55, max_area_ratio=12.0,
    )
    assert len(tgts) == 2
    xs = sorted(float(t.p_world[0]) for t in tgts)
    ys = sorted(float(t.p_world[1]) for t in tgts)
    assert all(abs(x - 2.50) < 0.03 for x in xs), f"Ghost depth crept in: {xs}"
    assert abs(ys[0] - (-0.35)) < 0.03 and abs(ys[1] - 0.35) < 0.03

    # 3 targets simultaneously at the exact same height -> all 3 recovered cleanly!
    pts3 = [np.array([3.2, 0.55, 2.0]), np.array([3.2, 0.0, 2.0]), np.array([3.2, -0.55, 2.0])]
    ls, rs = [], []
    for idx_p, pt in enumerate(pts3):
        (ul, vl), (ur, vr) = project_world_to_stereo(pt, cfg)
        ls.append(Detection2D(ul, vl + (0.6 if idx_p % 2 else -0.6), 600.0, 35.0, 28.0))
        rs.append(Detection2D(ur, vr - (0.6 if idx_p % 2 else -0.6), 600.0, 35.0, 28.0))
    tgts3 = match_stereo_targets(ls, rs, cfg, min_diam_m=0.012, max_diam_m=0.95, min_range_m=0.55, max_area_ratio=12.0)
    assert len(tgts3) == 3
    assert all(abs(t.p_world[0] - 3.2) < 0.05 for t in tgts3)

    # Partial 1-eye occlusion (2 blobs in Left, only Left-sock in Right — exact volley_184752 f18 case!):
    # Even when ghost (L_right, R_left) has 1.5 px tighter v-error, real 2.5m (L_left, R_left) MUST win!
    tgts_occ = match_stereo_targets(
        [b_l1, b_l2], [b_r1], cfg,
        min_diam_m=0.012, max_diam_m=0.95, min_range_m=0.55, max_area_ratio=12.0,
    )
    assert len(tgts_occ) == 1
    assert abs(float(tgts_occ[0].p_world[0]) - 2.50) < 0.05, f"Partial-occlusion ghost won: {tgts_occ[0].p_world}"


def test_penumbra_shadow_rejection_preserves_dark_and_bright_balls():
    """Verify StabilizedTemporalDetector rejects moving diffuse garage-door shadows
    while keeping 100% detection of dark, bright, and motion-blurred solid balls."""
    import cv2
    from src.stereo_tracker.stereo import StabilizedTemporalDetector
    from src.live_turret_tracker import rmd_x6_should_send_a4

    h, w = 800, 1280
    base = np.full((h, w), 175, dtype=np.uint8)
    # Add horizontal garage door seam
    cv2.line(base, (0, 560), (w - 1, 560), 110, 3)

    det = StabilizedTemporalDetector(diff_thresh=7, min_area_px=20.0, lag1=3, lag2=7, reject_shadows=True)
    for _ in range(9):
        assert det.detect_all(base.copy()) == []

    # Move simultaneously: (1) crisp dark ball @ x=620, (2) crisp bright ball @ x=860,
    # and (3) realistic diffuse penumbra shadow (sigma=10px, peak=-32) @ x=320!
    ball_hits = 0
    shadow_hits = 0
    for step in range(8):
        img = base.astype(np.float32)
        sy = 460 + step * 24
        # Diffuse shadow on garage door (smooth Gaussian penumbra, peak -32)
        sh_layer = np.zeros((h, w), dtype=np.float32)
        cv2.circle(sh_layer, (320 + step * 10, sy), 22, 32.0, -1)
        sh_layer = cv2.GaussianBlur(sh_layer, (41, 41), 10.0)
        sh_layer *= 32.0 / max(1.0, float(sh_layer.max()))
        img = np.clip(img - sh_layer, 0, 255)
        # Solid dark ball (radius 9 px, peak -50) & bright white ball (radius 8 px, peak +55)
        cv2.circle(img, (620, 300 + step * 26), 9, 125.0, -1)
        cv2.circle(img, (860, 300 + step * 26), 8, 230.0, -1)

        blobs = det.detect_all(img.astype(np.uint8))
        if step >= 1:
            for b in blobs:
                if abs(b.u - (320 + step * 10)) < 60:
                    shadow_hits += 1
                elif abs(b.u - 620) < 25 or abs(b.u - 860) < 25:
                    ball_hits += 1
    assert shadow_hits == 0, f"Diffuse garage shadow leaked through ({shadow_hits} hits)!"
    assert ball_hits == 14, f"Expected all 14 real ball detections (7 dark + 7 bright), got {ball_hits}"

    # Verify stale-target Pan lockout fix (F27->F29: +14.5 deg -> +3.4 deg aborts after 75 ms,
    # while small 2.5 deg mid-slew braking-zone interrupts stay strictly locked out!)
    assert rmd_x6_should_send_a4(
        cur_pos_deg=2.6, cur_vel_dps=85.0, target_deg=3.4, last_sent_deg=14.5,
        dt_since_a4_s=0.080, a_dec_out_dps2=633.0, urgent=False,
    ) is True
    assert rmd_x6_should_send_a4(
        cur_pos_deg=7.5, cur_vel_dps=95.0, target_deg=10.0, last_sent_deg=12.0,
        dt_since_a4_s=0.090, a_dec_out_dps2=633.0, urgent=False,
    ) is False


def test_depth_fence_prevents_ball_shadow_cross_match_ghost():
    """Exact reproduction of garage 22:28 F47: when a real foreground ball (2.65 m)
    momentarily drops out of the hazy right eye while its garage-door shadow (4.2 m)
    remains visible in both eyes, matching up to 12 m FIRST lets (L_shadow, R_shadow)
    claim each other and get retired by max_range_m=3.75 — preventing a fake 1.95 m
    (L_ball, R_shadow) cross-match ghost AND allowing clean Stage-3 mono tracking."""
    from src.live_turret_tracker import MultiTargetTracker3D
    from src.stereo_tracker.stereo import Detection2D, StereoRigConfig, project_world_to_stereo

    cfg = StereoRigConfig(
        width_px=1280, height_px=800, f_px=1031.4, baseline_m=0.546,
        mount_pitch_deg=28.0, max_epipolar_err_px=18.0,
    )
    mgr = MultiTargetTracker3D(gate_m=0.55, max_age_s=0.35, use_ekf=True)
    p_ball = np.array([2.65, 0.35, 1.35], dtype=float)
    p_shad = np.array([4.20, 0.85, 2.15], dtype=float)
    (ul_b, vl_b), (ur_b, vr_b) = project_world_to_stereo(p_ball, cfg)
    (ul_s, vl_s), (ur_s, vr_s) = project_world_to_stereo(p_shad, cfg)
    # Place shadow near same epipolar band as ball (within 10 px vertically)
    vl_s = vl_b + 8.0
    vr_s = vl_s + 0.5

    # Frame 1 & 2: both eyes see ball + shadow (15 px/frame = ~2.4 m/s) -> shadow retired (> 3.75 m)!
    for k in range(2):
        bl_l = [
            Detection2D(ul_b, vl_b + 15 * k, 420.0, 75.0, 23.0),
            Detection2D(ul_s, vl_s + 15 * k, 900.0, 30.0, 34.0),
        ]
        bl_r = [
            Detection2D(ur_b, vr_b + 15 * k, 380.0, 55.0, 22.0),
            Detection2D(ur_s, vr_s + 15 * k, 880.0, 28.0, 33.5),
        ]
        tracks, tgts = mgr.update_from_blobs(
            bl_l, bl_r, k / 60.0, cfg, max_range_m=3.75, max_area_ratio=4.5,
        )
        assert len(tgts) == 1
        assert abs(float(tgts[0].p_world[0]) - 2.65) < 0.05
        assert len(tracks) == 1

    # Frame 3: Right eye drops the ball, leaving Left=[Ball, Shadow], Right=[Shadow]!
    # MUST NOT spawn a fake ~1.95 m (L_ball, R_shadow) ghost; MUST keep Ball tracked @ ~2.65 m via Stage-3!
    bl_l3 = [
        Detection2D(ul_b, vl_b + 30.0, 420.0, 75.0, 23.0),
        Detection2D(ul_s, vl_s + 30.0, 900.0, 30.0, 34.0),
    ]
    bl_r3 = [
        Detection2D(ur_s, vr_s + 30.0, 880.0, 28.0, 33.5),
    ]
    tracks3, tgts3 = mgr.update_from_blobs(
        bl_l3, bl_r3, 2 / 60.0, cfg, max_range_m=3.75, max_area_ratio=4.5,
    )
    assert len(tgts3) == 0, f"Fake ball-shadow cross-match leaked through: {tgts3}"
    assert len(tracks3) == 1
    assert tracks3[0].misses == 0
    assert abs(float(tracks3[0].p_raw[0]) - 2.65) < 0.15


def test_stereo_eye_contrast_auto_match():
    """Verify compute_eye_contrast_match boosts a light-bulb-dimmed OV9281 eye to match
    the brighter eye without touching already-matched eyes."""
    from src.live_turret_tracker import compute_eye_contrast_match

    base = np.tile(np.linspace(0, 1, 1280, dtype=np.float32), (800, 1))
    gl = np.clip(65.0 + 130.0 * base, 0, 255).astype(np.uint8)
    gr_dim = np.clip(95.0 + 35.0 * base, 0, 255).astype(np.uint8)
    g_l, g_r = compute_eye_contrast_match(gl, gr_dim, max_gain=2.4)
    assert g_l == (1.0, 0.0)
    assert g_r[0] >= 2.0
    # Matched pair should stay untouched (1.0x)
    g_l2, g_r2 = compute_eye_contrast_match(gl, gl.copy(), max_gain=2.4)
    assert g_l2 == (1.0, 0.0) and g_r2 == (1.0, 0.0)


def test_saturated_white_pingpong_passes_while_vibrating_ceiling_bulb_suppressed():
    """Verify clipped-white (255) fast-moving ping-pong balls detect 100% while a vibrating
    +-10 px overhead garage light flare produces ZERO false blobs."""
    import cv2
    from src.stereo_tracker.stereo import StabilizedTemporalDetector

    h, w = 800, 1280
    base = np.full((h, w), 68, dtype=np.uint8)
    cv2.circle(base, (1080, 110), 48, 255, -1)

    det = StabilizedTemporalDetector(diff_thresh=9, min_area_px=16.0, lag1=3, lag2=7)
    for k in range(10):
        img = base.copy()
        # Simulate +-8 px vibrating bulb flare edge around the stationary 255 ceiling bulb
        dx = 8 if (k % 2 == 0) else -6
        dy = 6 if (k % 3 == 0) else -5
        cv2.circle(img, (1080 + dx, 110 + dy), 52, 220, -1)
        cv2.circle(img, (1080, 110), 48, 255, -1)
        blobs = det.detect_all(img)
        assert blobs == [], f"Vibrating ceiling bulb leaked false blob at frame {k}: {blobs}"

    # Fast clipped-white (255) ping-pong ball (11 px radius) moving 28 px/frame -> MUST detect 6/6!
    hits = 0
    for step in range(7):
        img = base.copy()
        cx, cy = 460 + step * 24, 220 + step * 26
        cv2.circle(img, (cx, cy), 11, 255, -1)
        blobs = det.detect_all(img)
        if step >= 1:
            assert len(blobs) == 1, f"Missed 255-white ping-pong ball at step {step}: {blobs}"
            assert abs(blobs[0].u - cx) < 6.0 and abs(blobs[0].v - cy) < 6.0
            hits += 1
    assert hits == 6
