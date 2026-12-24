"""Multi-target 3D stereo track management, clutter suppression, and eye contrast matching."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from sim.ballistics_sim import DragEKF3D
from src.stereo_tracker.stereo import (
    Detection2D,
    StereoRigConfig,
    Target3D,
    backproject_mono_at_x,
    match_stereo_targets,
    mono_ray_covariance_world,
    project_world_to_stereo,
    stereo_triangulation_covariance_world,
    triangulate_3d,
    world_z_cam,
)


class SpatialClutterMap:
    """
    EO/IR Radar-style Persistent Micro-Clutter Map:
    Tracks a tight 24x24 px grid per camera and ONLY learns/mutes small stationary periodic
    blinks (area <= 1200 px, >= 8 distinct flashes over 10 s, exact single cell — NO 3x3 crater!).
      - Walking people / large objects (area > 1200 px) NEVER poison or get blocked by the map.
      - Learning pauses completely while DISARMED / SOFT-PARKING / lifting to Standby, and clears on ARM!
      - Any blob near an active confirmed 3D track's projected position (`protected_pts`) ALWAYS passes!
    """

    def __init__(
        self,
        width_px: int = 1280,
        height_px: int = 800,
        cell_px: int = 24,
        window_s: float = 10.0,
        suppress_hits: int = 8,
        cooldown_s: float = 8.0,
        min_repeat_gap_s: float = 0.30,
        max_clutter_area_px: float = 1200.0,
        protect_radius_px: float = 42.0,
    ):
        self.cell_px = int(cell_px)
        self.cols = max(1, (int(width_px) + self.cell_px - 1) // self.cell_px)
        self.rows = max(1, (int(height_px) + self.cell_px - 1) // self.cell_px)
        self.window_s = float(window_s)
        self.suppress_hits = int(suppress_hits)
        self.cooldown_s = float(cooldown_s)
        self.min_repeat_gap_s = float(min_repeat_gap_s)
        self.max_clutter_area_px = float(max_clutter_area_px)
        self.protect_radius_px = float(protect_radius_px)
        self._hits: dict[tuple[int, int], list[float]] = {}
        self._blocked_until: dict[tuple[int, int], float] = {}

    def reset(self) -> None:
        self._hits.clear()
        self._blocked_until.clear()

    def filter_blobs(
        self,
        blobs: list[Detection2D],
        now_t: float,
        learn: bool = True,
        protected_pts: Optional[list[tuple[float, float]]] = None,
    ) -> list[Detection2D]:
        out: list[Detection2D] = []
        r2_prot = self.protect_radius_px * self.protect_radius_px
        for b in blobs:
            # Active confirmed tracks & large objects (people/large foreground objects) NEVER poison or get muted!
            if protected_pts:
                is_prot = False
                for pu, pv in protected_pts:
                    du = b.u - pu
                    dv = b.v - pv
                    if (du * du + dv * dv) <= r2_prot:
                        is_prot = True
                        break
                if is_prot:
                    out.append(b)
                    continue

            if b.area_px > self.max_clutter_area_px:
                out.append(b)
                continue

            key = (
                max(0, min(self.cols - 1, int(b.u // self.cell_px))),
                max(0, min(self.rows - 1, int(b.v // self.cell_px))),
            )
            if learn:
                hist = self._hits.get(key)
                if hist is None:
                    hist = [now_t]
                    self._hits[key] = hist
                else:
                    if (now_t - hist[-1]) >= self.min_repeat_gap_s:
                        hist.append(now_t)
                    cutoff = now_t - self.window_s
                    while hist and hist[0] < cutoff:
                        hist.pop(0)

                if len(hist) >= self.suppress_hits:
                    # Surgical single-cell mute ONLY (never carve a 3x3 crater across the flight corridor!)
                    self._blocked_until[key] = max(self._blocked_until.get(key, 0.0), now_t + self.cooldown_s)

            if self._blocked_until.get(key, 0.0) > now_t:
                continue
            out.append(b)
        return out


@dataclass
class Track3D:
    track_id: int
    first_t: float
    last_t: float
    p_first: np.ndarray
    p_raw: np.ndarray
    diam_m: float
    hits: int = 1
    stereo_hits: int = 1
    misses: int = 0
    mono_streak: int = 0
    max_travel_m: float = 0.0
    max_yz_travel_m: float = 0.0
    first_uv: Optional[tuple[float, float]] = None
    max_px_travel: float = 0.0
    path_len_m: float = 0.0
    history: list[tuple[float, np.ndarray]] = field(default_factory=list)
    ekf: Optional[DragEKF3D] = None
    vel_est: np.ndarray = field(default_factory=lambda: np.zeros(3))
    engaged: bool = False
    engaged_t: float = -1e9
    lock_start_t: Optional[float] = None
    last_fire_t: float = -1e9
    confirmed_once: bool = False
    infeasible_streak: int = 0
    last_aim_tilt: Optional[float] = None

    def predicted_pos(self, now_t: float, lead_s: float = 0.0, max_dt_s: float = 0.14) -> np.ndarray:
        dt = max(0.0, (now_t - self.last_t) + lead_s)
        dt = min(dt, float(max_dt_s))  # Cap extrapolation window strictly at max_dt_s
        if self.ekf is not None:
            p = self.ekf.x[:3].copy()
            v = self.ekf.x[3:6].copy()
            spd = float(np.linalg.norm(v))
            if spd > 15.0:
                v = v * (15.0 / spd)
            kd = float(np.clip(self.ekf.x[6], 0.0, 0.6))
            n_steps = 4 if dt > 0.16 else 2
            h = dt / n_steps
            for _ in range(n_steps):
                a = np.array([0.0, 0.0, -9.81]) - kd * float(np.linalg.norm(v)) * v
                p = p + v * h + 0.5 * a * (h * h)
                v = v + a * h
            # Never extrapolate unphysically far from measured 3D point (scales with max_dt_s)
            delta = p - self.p_raw
            dnorm = float(np.linalg.norm(delta))
            max_delta = max(0.45, 7.0 * float(max_dt_s))
            if dnorm > max_delta:
                p = self.p_raw + delta * (max_delta / dnorm)
            return p
        v_clamped = self.vel_est.copy()
        spd = float(np.linalg.norm(v_clamped))
        if spd > 12.0:
            v_clamped = v_clamped * (12.0 / spd)
        return self.p_raw + v_clamped * dt

    def speed_mps(self) -> float:
        if self.ekf is not None:
            return float(np.linalg.norm(self.ekf.x[3:6]))
        return float(np.linalg.norm(self.vel_est))


class MultiTargetTracker3D:
    """
    3-Stage Top-Down -> Bottom-Up -> Monocular 3D Multi-Target Tracker with Anisotropic Stereo DragEKF3D:
      Stage 1: Project confirmed tracks (hits >= 2) into Left & Right rectified eyes FIRST to claim
               their exact stereo pairs (eliminates same-height ghost cross-matches & ID swaps!).
      Stage 2: Run global maximum-cardinality monotonic stereo matching on remaining unmatched blobs
               and associate via Hungarian assignment + kinematic velocity/Mahalanobis gating.
      Stage 3: Bridge remaining single-eye confirmed tracks via ray-aligned anisotropic monocular EKF.
    """

    def __init__(self, gate_m: float = 0.55, max_age_s: float = 0.30, use_ekf: bool = True):
        self.gate_m = gate_m
        self.max_age_s = max_age_s
        self.use_ekf = use_ekf
        self._next_id = 1
        self.tracks: list[Track3D] = []

    def reset(self) -> None:
        self.tracks.clear()

    @staticmethod
    def _project_unbounded(p_world: np.ndarray, cfg: StereoRigConfig) -> Optional[tuple[float, float, float]]:
        """Project 3D world point to (u_L, u_R, v) even if one eye sits outside frame borders."""
        z_c = world_z_cam(p_world, cfg)
        if not (0.45 <= z_c <= 12.0):
            return None
        pitch = math.radians(cfg.mount_pitch_deg)
        up_cam = -p_world[0] * math.sin(pitch) + p_world[2] * math.cos(pitch)
        x_cam_mid = -p_world[1]
        y_cam_mid = -up_cam
        ul_p = cfg.cx + cfg.f_px * (x_cam_mid + 0.5 * cfg.baseline_m) / z_c
        ur_p = cfg.cx + cfg.f_px * (x_cam_mid - 0.5 * cfg.baseline_m) / z_c
        v_p = cfg.cy + cfg.f_px * (y_cam_mid / z_c)
        return ul_p, ur_p, v_p

    @staticmethod
    def _build_init_P(R_cov: np.ndarray, dt: float) -> np.ndarray:
        """Build physically scaled 7x7 initial EKF covariance from 2-frame finite-difference noise."""
        P = np.zeros((7, 7), dtype=float)
        P[0:3, 0:3] = R_cov
        dt_eff = max(0.012, dt)
        # Velocity error from (p2 - p1)/dt has covariance ~ 2 * R_cov / dt^2 (anisotropic along ray!)
        P_v = (2.0 / (dt_eff * dt_eff)) * R_cov
        eigvals, eigvecs = np.linalg.eigh(0.5 * (P_v + P_v.T))
        eigvals = np.clip(eigvals, 1.2 ** 2, 5.5 ** 2)
        P[3:6, 3:6] = (eigvecs * eigvals) @ eigvecs.T
        P[6, 6] = 0.12 ** 2
        return 0.5 * (P + P.T)

    def _apply_measurement(
        self,
        tr: Track3D,
        p_meas: np.ndarray,
        now_t: float,
        diam_m: Optional[float],
        R_cov: np.ndarray,
        max_mahalanobis: Optional[float] = 6.5,
        is_stereo: bool = True,
        uv: Optional[tuple[float, float]] = None,
    ) -> bool:
        dt = now_t - tr.last_t
        if dt > 0.002:
            # Clamp finite-difference dt floor to 14 ms so 5 ms macOS USB pair-burst jitter
            # never inflates initial Hit #2 velocity by 3x!
            dt_vel = max(0.014, dt)
            v_inst = (p_meas - tr.p_raw) / dt_vel
            spd_inst = float(np.linalg.norm(v_inst))
            # Reject unphysical single-step depth teleports (> 18 m/s) on tentative tracks
            if len(tr.history) <= 1 and spd_inst > 18.0:
                return False
            if spd_inst > 14.0:
                v_inst = v_inst * (14.0 / spd_inst)
            if len(tr.history) <= 1:
                # Hit #2: initialize velocity to 100% of measured v_inst with exact anisotropic covariance!
                tr.vel_est = v_inst.copy()
                if self.use_ekf and tr.ekf is None and spd_inst > 0.6:
                    init_P = self._build_init_P(R_cov, dt_vel)
                    tr.ekf = DragEKF3D(p_meas, v_inst, init_kd=0.10, init_P=init_P)
            else:
                if self.use_ekf and tr.ekf is not None:
                    # Predict on a snapshot before committing so a rejected outlier leaves EKF clean
                    ekf_snap_x = tr.ekf.x.copy()
                    ekf_snap_P = tr.ekf.P.copy()
                    tr.ekf.predict(dt)
                    ok = tr.ekf.update(p_meas, R_cov, max_mahalanobis=max_mahalanobis)
                    if not ok:
                        tr.ekf.x = ekf_snap_x
                        tr.ekf.P = ekf_snap_P
                        return False
                    tr.vel_est = tr.ekf.x[3:6].copy()
                else:
                    tr.vel_est = 0.50 * tr.vel_est + 0.50 * v_inst
                    if self.use_ekf and spd_inst > 0.6:
                        init_P = self._build_init_P(R_cov, dt_vel)
                        tr.ekf = DragEKF3D(p_meas, tr.vel_est, init_kd=0.10, init_P=init_P)
        step_m = float(np.linalg.norm(p_meas - tr.p_raw))
        tr.path_len_m += step_m
        tr.p_raw = p_meas.copy()
        tr.max_travel_m = max(tr.max_travel_m, float(np.linalg.norm(tr.p_raw - tr.p_first)))
        tr.max_yz_travel_m = max(
            tr.max_yz_travel_m,
            math.hypot(float(tr.p_raw[1] - tr.p_first[1]), float(tr.p_raw[2] - tr.p_first[2])),
        )
        if uv is not None:
            if tr.first_uv is None:
                tr.first_uv = (float(uv[0]), float(uv[1]))
            else:
                tr.max_px_travel = max(
                    tr.max_px_travel,
                    math.hypot(float(uv[0]) - tr.first_uv[0], float(uv[1]) - tr.first_uv[1]),
                )
        if diam_m is not None:
            tr.diam_m = 0.7 * tr.diam_m + 0.3 * diam_m
        tr.last_t = now_t
        tr.hits += 1
        if is_stereo:
            tr.stereo_hits += 1
        tr.misses = 0
        tr.history.append((now_t, p_meas.copy()))
        if len(tr.history) > 12:
            tr.history.pop(0)
        return True

    def _associate_3d_hungarian(
        self,
        unmatched_tracks: list[int],
        detections: list[Target3D],
        now_t: float,
        cfg: Optional[StereoRigConfig],
    ) -> list[tuple[int, int, np.ndarray]]:
        """Global optimal 3D track-to-detection assignment using anisotropic Mahalanobis + Euclidean gating."""
        if not unmatched_tracks or not detections:
            return []
        big = 1e6
        cost_mat = np.full((len(unmatched_tracks), len(detections)), big, dtype=float)
        cov_cache: dict[int, np.ndarray] = {}
        for di, det in enumerate(detections):
            if cfg is not None:
                cov_cache[di] = stereo_triangulation_covariance_world(det.p_world, cfg, sigma_px=1.3)
            else:
                cov_cache[di] = np.diag([0.08**2, 0.025**2, 0.025**2])

        for r_idx, ti in enumerate(unmatched_tracks):
            tr = self.tracks[ti]
            p_pred = tr.predicted_pos(now_t, lead_s=0.0)
            dt = max(0.0, now_t - tr.last_t)
            for di, det in enumerate(detections):
                dist = float(np.linalg.norm(det.p_world - p_pred))
                if dist > self.gate_m:
                    continue
                if len(tr.history) <= 1 and dt > 0.002:
                    if float(np.linalg.norm(det.p_world - tr.p_raw)) / dt > 18.0:
                        continue
                # Weight tight angular match heavily alongside Euclidean 3D distance
                R_cov = cov_cache[di]
                if tr.ekf is not None:
                    # Approximate predicted position covariance at now_t
                    S_approx = tr.ekf.P[0:3, 0:3] + (dt * dt) * tr.ekf.P[3:6, 3:6] + R_cov
                    y = det.p_world - p_pred
                    d2 = float(y @ np.linalg.solve(S_approx, y))
                    if d2 > 6.5 * 6.5:
                        continue
                    cost_mat[r_idx, di] = math.sqrt(max(0.0, d2)) + 2.0 * dist
                else:
                    cost_mat[r_idx, di] = dist

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        assigned: list[tuple[int, int, np.ndarray]] = []
        for r_idx, di in zip(row_ind, col_ind):
            if cost_mat[r_idx, di] < big * 0.5:
                assigned.append((unmatched_tracks[r_idx], int(di), cov_cache[int(di)]))
        return assigned

    def _run_monocular_stage(
        self,
        now_t: float,
        matched_t: set[int],
        used_left_ids: set[int],
        used_right_ids: set[int],
        left_blobs: Optional[list[Detection2D]],
        right_blobs: Optional[list[Detection2D]],
        cfg: Optional[StereoRigConfig],
    ) -> None:
        if cfg is None or (not left_blobs and not right_blobs):
            return
        for ti, tr in enumerate(self.tracks):
            if ti in matched_t or tr.hits < 2 or tr.mono_streak >= 22:
                continue
            # Never monocular-bridge a stationary unconfirmed glint (< 12 px stereo travel)!
            if (not tr.confirmed_once) and tr.first_uv is not None and tr.max_px_travel < 12.0:
                continue
            p_pred = tr.predicted_pos(now_t, lead_s=0.0)
            proj_u = self._project_unbounded(p_pred, cfg)
            if proj_u is None:
                continue
            ul_p, ur_p, v_p = proj_u

            best_side: Optional[str] = None
            best_blob: Optional[Detection2D] = None
            best_dist = 140.0
            if left_blobs and 0 <= ul_p < cfg.width_px and 0 <= v_p < cfg.height_px:
                for bl in left_blobs:
                    if id(bl) in used_left_ids:
                        continue
                    dpx = math.hypot(bl.u - ul_p, bl.v - v_p)
                    if dpx < best_dist:
                        best_dist = dpx
                        best_side = "left"
                        best_blob = bl
            if right_blobs and 0 <= ur_p < cfg.width_px and 0 <= v_p < cfg.height_px:
                for br in right_blobs:
                    if id(br) in used_right_ids:
                        continue
                    dpx = math.hypot(br.u - ur_p, br.v - v_p)
                    if dpx < best_dist:
                        best_dist = dpx
                        best_side = "right"
                        best_blob = br

            if best_blob is not None and best_side is not None:
                p_mono = backproject_mono_at_x(best_blob.u, best_blob.v, float(p_pred[0]), best_side, cfg)
                if p_mono is None:
                    continue
                R_mono = mono_ray_covariance_world(p_mono, best_side, cfg, sigma_px=1.6, sigma_depth_m=0.45)
                # NEVER pass right-eye or monocular uv into max_px_travel (prevents stereo disparity
                # from masquerading as 90-250 px of real 2D motion on stationary window/fan glints!)
                if self._apply_measurement(
                    tr, p_mono, now_t, None, R_mono, max_mahalanobis=6.0, is_stereo=False,
                    uv=None,
                ):
                    if best_side == "left":
                        used_left_ids.add(id(best_blob))
                    else:
                        used_right_ids.add(id(best_blob))
                    tr.mono_streak += 1
                    matched_t.add(ti)

    def update_from_blobs(
        self,
        left_blobs: list[Detection2D],
        right_blobs: list[Detection2D],
        now_t: float,
        cfg: StereoRigConfig,
        *,
        min_diam_m: float = 0.012,
        max_diam_m: float = 0.95,
        min_range_m: float = 0.50,
        max_range_m: float = 12.0,
        max_area_ratio: float = 12.0,
        max_epipolar_err_px: Optional[float] = None,
    ) -> tuple[list[Track3D], list[Target3D]]:
        """
        Full 3-Stage Top-Down EKF-Guided -> Bottom-Up Global Monotonic -> Monocular update.
        Returns (active_tracks, all_3d_targets_this_frame).
        """
        self.tracks = [tr for tr in self.tracks if (now_t - tr.last_t) <= self.max_age_s]
        epi_lim = cfg.max_epipolar_err_px if max_epipolar_err_px is None else float(max_epipolar_err_px)

        matched_t: set[int] = set()
        used_l_idx: set[int] = set()
        used_r_idx: set[int] = set()
        used_left_ids: set[int] = set()
        used_right_ids: set[int] = set()
        all_targets: list[Target3D] = []

        # === STAGE 1: Top-Down EKF-Guided Stereo Matching for Confirmed Tracks (hits >= 2) ===
        if left_blobs and right_blobs:
            stage1_cands: list[tuple[float, int, int, int, Target3D, np.ndarray]] = []
            for ti, tr in enumerate(self.tracks):
                if tr.hits < 2:
                    continue
                p_pred = tr.predicted_pos(now_t, lead_s=0.0)
                proj = project_world_to_stereo(p_pred, cfg)
                if proj is None:
                    continue
                (ul_p, v_p), (ur_p, _) = proj
                gate_px = min(140.0, 85.0 + 25.0 * tr.misses)
                dt = max(0.0, now_t - tr.last_t)

                l_near = [
                    (li, bl, math.hypot(bl.u - ul_p, bl.v - v_p))
                    for li, bl in enumerate(left_blobs)
                    if math.hypot(bl.u - ul_p, bl.v - v_p) <= gate_px
                ]
                r_near = [
                    (rj, br, math.hypot(br.u - ur_p, br.v - v_p))
                    for rj, br in enumerate(right_blobs)
                    if math.hypot(br.u - ur_p, br.v - v_p) <= gate_px
                ]
                for li, bl, dl_px in l_near:
                    for rj, br, dr_px in r_near:
                        epi_err = abs(bl.v - br.v)
                        if epi_err > epi_lim:
                            continue
                        disp = bl.u - br.u
                        if disp < cfg.min_disparity_px or disp > cfg.max_disparity_px:
                            continue
                        area_ratio = max(bl.area_px, br.area_px) / max(1.0, min(bl.area_px, br.area_px))
                        if area_ratio > max_area_ratio:
                            continue
                        p_w = triangulate_3d(bl, br, cfg, max_epipolar_err_px=epi_lim)
                        if p_w is None:
                            continue
                        rng = float(np.linalg.norm(p_w))
                        if rng < min_range_m or rng > max_range_m:
                            continue
                        if float(np.linalg.norm(p_w - p_pred)) > self.gate_m:
                            continue
                        z_c = (cfg.f_px * cfg.baseline_m) / disp
                        avg_d = 0.5 * (
                            (bl.diameter_px if bl.diameter_px > 0 else 2.0 * math.sqrt(bl.area_px / math.pi))
                            + (br.diameter_px if br.diameter_px > 0 else 2.0 * math.sqrt(br.area_px / math.pi))
                        )
                        diam_m = (avg_d * z_c) / cfg.f_px
                        if diam_m < min_diam_m or diam_m > max_diam_m:
                            continue
                        R_cov = stereo_triangulation_covariance_world(p_w, cfg, sigma_px=1.3)
                        if tr.ekf is not None:
                            S_approx = tr.ekf.P[0:3, 0:3] + (dt * dt) * tr.ekf.P[3:6, 3:6] + R_cov
                            y = p_w - p_pred
                            if float(y @ np.linalg.solve(S_approx, y)) > 6.5 * 6.5:
                                continue
                        cost = dl_px + dr_px + 0.5 * epi_err
                        tgt = Target3D(
                            p_world=p_w, diam_m=diam_m, epipolar_err_px=epi_err,
                            disparity_px=disp, left=bl, right=br,
                        )
                        stage1_cands.append((cost, ti, li, rj, tgt, R_cov))

            stage1_cands.sort(key=lambda item: item[0])
            for _, ti, li, rj, tgt, R_cov in stage1_cands:
                if ti in matched_t or li in used_l_idx or rj in used_r_idx:
                    continue
                tr = self.tracks[ti]
                if self._apply_measurement(
                    tr, tgt.p_world, now_t, tgt.diam_m, R_cov, max_mahalanobis=6.5,
                    uv=(tgt.left.u, tgt.left.v),
                ):
                    tr.mono_streak = 0
                    matched_t.add(ti)
                    used_l_idx.add(li)
                    used_r_idx.add(rj)
                    used_left_ids.add(id(tgt.left))
                    used_right_ids.add(id(tgt.right))
                    all_targets.append(tgt)

        # === STAGE 2: Global Maximum-Cardinality Monotonic Matching on Remaining Blobs ===
        # Match up to full physical scene depth (12 m) FIRST so background wall/door shadows
        # claim their own true stereo mates instead of leaving an orphaned right-eye shadow free
        # to cross-match a foreground ball at a fake close depth! Then enforce `max_range_m` and
        # retire out-of-range background blobs from Stage-3 monocular continuation too.
        rem_l = [bl for li, bl in enumerate(left_blobs) if li not in used_l_idx]
        rem_r = [br for rj, br in enumerate(right_blobs) if rj not in used_r_idx]
        raw_new_tgts = match_stereo_targets(
            rem_l, rem_r, cfg,
            min_diam_m=min_diam_m, max_diam_m=max_diam_m,
            min_range_m=min_range_m, max_range_m=max(12.0, float(max_range_m)),
            max_area_ratio=max_area_ratio, max_epipolar_err_px=epi_lim,
            enforce_monotonic=True,
        )
        new_tgts: list[Target3D] = []
        for det in raw_new_tgts:
            if float(np.linalg.norm(det.p_world)) > float(max_range_m):
                used_left_ids.add(id(det.left))
                used_right_ids.add(id(det.right))
            else:
                new_tgts.append(det)
        all_targets.extend(new_tgts)

        unmatched_tracks = [ti for ti in range(len(self.tracks)) if ti not in matched_t]
        matched_d: set[int] = set()
        for ti, di, R_cov in self._associate_3d_hungarian(unmatched_tracks, new_tgts, now_t, cfg):
            tr = self.tracks[ti]
            det = new_tgts[di]
            if self._apply_measurement(
                tr, det.p_world, now_t, det.diam_m, R_cov, max_mahalanobis=6.5,
                uv=(det.left.u, det.left.v),
            ):
                tr.mono_streak = 0
                matched_t.add(ti)
                matched_d.add(di)
                used_left_ids.add(id(det.left))
                used_right_ids.add(id(det.right))

        # === STAGE 3: Single-Eye Monocular Ray Continuation on Remaining Confirmed Tracks ===
        self._run_monocular_stage(now_t, matched_t, used_left_ids, used_right_ids, left_blobs, right_blobs, cfg)

        for ti, tr in enumerate(self.tracks):
            if ti not in matched_t:
                tr.misses += 1

        # Spawn tentative tracks for genuinely new bottom-up stereo targets
        for di, det in enumerate(new_tgts):
            if di in matched_d:
                continue
            tr = Track3D(
                track_id=self._next_id,
                first_t=now_t,
                last_t=now_t,
                p_first=det.p_world.copy(),
                p_raw=det.p_world.copy(),
                diam_m=det.diam_m,
                first_uv=(det.left.u, det.left.v),
                history=[(now_t, det.p_world.copy())],
            )
            self._next_id += 1
            self.tracks.append(tr)

        return self.tracks, all_targets

    def update(
        self,
        detections: list[Target3D],
        now_t: float,
        left_blobs: Optional[list[Detection2D]] = None,
        right_blobs: Optional[list[Detection2D]] = None,
        cfg: Optional[StereoRigConfig] = None,
    ) -> list[Track3D]:
        """Update tracker from pre-triangulated Target3D detections + optional raw 2D blobs for mono bridge."""
        self.tracks = [tr for tr in self.tracks if (now_t - tr.last_t) <= self.max_age_s]

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        used_left_ids: set[int] = set()
        used_right_ids: set[int] = set()

        all_t_idx = list(range(len(self.tracks)))
        for ti, di, R_cov in self._associate_3d_hungarian(all_t_idx, detections, now_t, cfg):
            tr = self.tracks[ti]
            det = detections[di]
            if self._apply_measurement(
                tr, det.p_world, now_t, det.diam_m, R_cov, max_mahalanobis=6.5,
                uv=(det.left.u, det.left.v),
            ):
                tr.mono_streak = 0
                matched_t.add(ti)
                matched_d.add(di)
                used_left_ids.add(id(det.left))
                used_right_ids.add(id(det.right))

        self._run_monocular_stage(now_t, matched_t, used_left_ids, used_right_ids, left_blobs, right_blobs, cfg)

        for ti, tr in enumerate(self.tracks):
            if ti not in matched_t:
                tr.misses += 1

        for di, det in enumerate(detections):
            if di in matched_d:
                continue
            tr = Track3D(
                track_id=self._next_id,
                first_t=now_t,
                last_t=now_t,
                p_first=det.p_world.copy(),
                p_raw=det.p_world.copy(),
                diam_m=det.diam_m,
                first_uv=(det.left.u, det.left.v),
                history=[(now_t, det.p_world.copy())],
            )
            self._next_id += 1
            self.tracks.append(tr)

        return self.tracks




def compute_eye_contrast_match(
    gl: np.ndarray,
    gr: np.ndarray,
    max_gain: float = 2.4,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Compute locked linear (alpha, beta) tone-match pairs for (Left, Right) stereo grayscale
    frames so if one OV9281 eye had its internal analog gain crushed by a bare overhead bulb
    during startup AE, its contrast span matches the brighter eye cleanly with ZERO flicker!
    """
    sub_l = gl[::4, ::4].astype(np.float32)
    sub_r = gr[::4, ::4].astype(np.float32)
    p10_l, p50_l, p90_l = (float(x) for x in np.percentile(sub_l, [10, 50, 90]))
    p10_r, p50_r, p90_r = (float(x) for x in np.percentile(sub_r, [10, 50, 90]))
    span_l = max(8.0, p90_l - p10_l)
    span_r = max(8.0, p90_r - p10_r)
    gain_l = (1.0, 0.0)
    gain_r = (1.0, 0.0)
    if span_r < 0.72 * span_l:
        a = min(float(max_gain), span_l / span_r)
        b = p50_l - a * p50_r
        gain_r = (a, b)
    elif span_l < 0.72 * span_r:
        a = min(float(max_gain), span_r / span_l)
        b = p50_r - a * p50_l
        gain_l = (a, b)
    return gain_l, gain_r


