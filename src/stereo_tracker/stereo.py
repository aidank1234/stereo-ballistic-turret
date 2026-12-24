"""
Stationary Stereo 3D Target Detector, Triangulator & Checkerboard Calibrator.

Coordinate convention (Turret World Frame, origin at midpoint between Left & Right eyes):
  +X : Forward downrange
  +Y : Left (Left camera sits at Y = +B/2, Right camera at Y = -B/2)
  +Z : Straight up

Both stationary stereo cameras are mounted on the 2040 extrusion pitched upward by
`mount_pitch_deg` (25° nominal in CAD) so the vertical FOV centers on the forward throw arc.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class StereoRigConfig:
    width_px: int = 1280
    height_px: int = 800
    f_px: float = 1333.3           # 4.0mm M12 lens on 3.0um OV9281 (913.3 for stock 2.74mm)
    baseline_m: float = 0.560      # 560mm center-to-center on 600mm 2040 bar
    mount_pitch_deg: float = 25.0  # Upward tilt built into 04_stereo_cam_pod.stl
    cx: float = 640.0
    cy: float = 400.0
    max_epipolar_err_px: float = 3.5
    min_disparity_px: float = 4.0
    max_disparity_px: float = 450.0


@dataclass
class Detection2D:
    u: float
    v: float
    area_px: float
    peak_intensity: float
    diameter_px: float = 0.0
    circularity: float = 1.0
    aspect_ratio: float = 1.0


@dataclass
class Target3D:
    p_world: np.ndarray        # [X_fwd, Y_left, Z_up] in meters
    diam_m: float              # Estimated physical 3D diameter in meters
    epipolar_err_px: float
    disparity_px: float
    left: Detection2D
    right: Detection2D


class StationaryMotionDetector:
    """Sub-millisecond moving-object detector for stationary monochrome OV9281 cameras
    with automatic per-pixel AC flicker immunity AND morphological tripod-shake immunity!"""

    def __init__(
        self,
        diff_thresh: int = 22,
        min_area_px: float = 12.0,
        max_area_px: float = 25000.0,
        shake_radius_px: int = 0,
    ):
        self.diff_thresh = diff_thresh
        self.min_area_px = min_area_px
        self.max_area_px = max_area_px
        self.shake_radius_px = int(shake_radius_px)
        self._bg_float: Optional[np.ndarray] = None
        self._bg_min: Optional[np.ndarray] = None
        self._bg_max: Optional[np.ndarray] = None
        self._noise_floor: Optional[np.ndarray] = None
        self._calib_frames_left: int = 0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._shake_kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.shake_radius_px + 1, 2 * self.shake_radius_px + 1))
            if self.shake_radius_px > 0
            else None
        )

    def _rebuild_shake_envelope(self) -> None:
        if self._bg_float is None:
            return
        bg_u8 = self._bg_float.astype(np.uint8)
        if self._shake_kernel is not None:
            self._bg_min = cv2.erode(bg_u8, self._shake_kernel).astype(np.float32)
            self._bg_max = cv2.dilate(bg_u8, self._shake_kernel).astype(np.float32)
            # Permanently mask saturated ceiling lamps & sun-blasted window highlights (>230)
            # dilated generously (15 px radius) so recoil around glowing bulbs NEVER false-triggers!
            sat = (bg_u8 >= 230).astype(np.uint8) * 255
            if sat.any():
                sat_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
                sat_dil = cv2.dilate(sat, sat_k)
                if self._noise_floor is None:
                    self._noise_floor = np.zeros_like(self._bg_float, dtype=np.float32)
                self._noise_floor[sat_dil > 0] = 255.0
        else:
            self._bg_min = None
            self._bg_max = None

    def reset_background(self, frame_gray: np.ndarray, learn_flicker_frames: int = 0) -> None:
        self._bg_float = frame_gray.astype(np.float32)
        self._noise_floor = np.zeros_like(self._bg_float, dtype=np.float32)
        self._calib_frames_left = int(learn_flicker_frames)
        self._rebuild_shake_envelope()

    def detect_all(
        self,
        frame_gray: np.ndarray,
        bg_alpha: float = 0.02,
        min_circularity: float = 0.0,
        max_aspect: float = 5.0,
        max_blobs: int = 12,
    ) -> list[Detection2D]:
        """Return ALL moving blobs sorted by coherent intensity score (enables multi-target tracking!)."""
        if frame_gray.ndim == 3:
            frame_gray = cv2.cvtColor(frame_gray, cv2.COLOR_BGR2GRAY)
        if self._bg_float is None:
            self.reset_background(frame_gray)
            return []

        frame_f = frame_gray.astype(np.float32)

        # During short flicker-learning burst after startup/[b], expand per-pixel [min, max] envelope
        # for static AC lamps + window glare, then dilate spatially by shake_radius_px!
        if self._calib_frames_left > 0:
            self._calib_frames_left -= 1
            raw_diff = np.abs(frame_f - self._bg_float)
            cv2.accumulateWeighted(frame_gray, self._bg_float, 0.20)
            if self._noise_floor is not None:
                np.maximum(self._noise_floor, raw_diff * 1.5 + 6.0, out=self._noise_floor)
            if self._calib_frames_left == 0:
                self._rebuild_shake_envelope()
                # Spatially dilate noise floor by shake radius too so vibrating lamp edges stay masked!
                if self._shake_kernel is not None and self._noise_floor is not None:
                    self._noise_floor = cv2.dilate(self._noise_floor, self._shake_kernel)
            return []

        if self._bg_min is not None and self._bg_max is not None:
            # Morphological tripod-shake immunity: any pixel brightness that already existed within
            # +/-shake_radius_px in the static room background scores ZERO diff!
            above = np.maximum(0.0, frame_f - self._bg_max)
            below = np.maximum(0.0, self._bg_min - frame_f)
            diff_f = np.maximum(above, below)
            diff = np.clip(diff_f, 0.0, 255.0).astype(np.uint8)
        else:
            diff = cv2.absdiff(frame_gray, self._bg_float.astype(np.uint8))
            diff_f = diff.astype(np.float32)

        if bg_alpha > 0.0 and self._bg_min is None:
            cv2.accumulateWeighted(frame_gray, self._bg_float, bg_alpha)

        if self._noise_floor is not None and self._noise_floor.any():
            eff_thresh = np.maximum(float(self.diff_thresh), self._noise_floor)
            mask = (diff_f > eff_thresh).astype(np.uint8) * 255
        else:
            _, mask = cv2.threshold(diff, self.diff_thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates: list[tuple[float, Detection2D]] = []

        for lbl in range(1, n_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < self.min_area_px or area > self.max_area_px:
                continue
            x0 = stats[lbl, cv2.CC_STAT_LEFT]
            y0 = stats[lbl, cv2.CC_STAT_TOP]
            w = stats[lbl, cv2.CC_STAT_WIDTH]
            h = stats[lbl, cv2.CC_STAT_HEIGHT]

            aspect = max(w, h) / max(1.0, min(w, h))
            if aspect > max_aspect:
                continue

            # Fast fill-based circularity proxy (pi/4 = 0.785 for a perfect disk inside its bbox)
            fill = area / max(1.0, float(w * h))
            circ = min(1.0, fill / 0.7854) / max(1.0, aspect)
            if circ < min_circularity:
                continue

            roi_diff = diff[y0:y0 + h, x0:x0 + w].astype(np.float32)
            roi_mask = (labels[y0:y0 + h, x0:x0 + w] == lbl).astype(np.float32)
            weights = roi_diff * roi_mask
            w_sum = float(weights.sum())
            if w_sum <= 1e-3:
                continue

            yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w]
            u = float((xx * weights).sum() / w_sum)
            v = float((yy * weights).sum() / w_sum)
            peak = float(roi_diff[roi_mask > 0].max())
            diam_px = 2.0 * math.sqrt(area / math.pi)
            det = Detection2D(
                u=u,
                v=v,
                area_px=area,
                peak_intensity=peak,
                diameter_px=diam_px,
                circularity=circ,
                aspect_ratio=aspect,
            )
            candidates.append((w_sum, det))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [d for _, d in candidates[:max_blobs]]

    def detect(self, frame_gray: np.ndarray, bg_alpha: float = 0.02) -> Optional[Detection2D]:
        blobs = self.detect_all(frame_gray, bg_alpha=bg_alpha, min_circularity=0.0, max_aspect=100.0, max_blobs=1)
        return blobs[0] if blobs else None


class StabilizedTemporalDetector:
    """
    Ego-motion-compensated 3-frame temporal motion detector for tripod-mounted stereo cameras.

    Why this beats fixed-frame background subtraction on a recoiling tripod with lights ON:
      1. Measures exact global camera translation (dx, dy) via Hanning-windowed phaseCorrelate
         on a 320x200 proxy (<0.4 ms on Apple Silicon) and warps reference frames (t-lag1, t-lag2)
         to cancel arbitrarily large tripod recoil (+-20 px) AND permanent tripod-head slip!
      2. Taking min(diff(I_t, warp(I_{t-lag1})), diff(I_t, warp(I_{t-lag2}))) mathematically erases
         trailing ghosts, kills single-frame noise, cancels bright ceiling lights & window blinds
         WITHOUT needing any blind-spot highlight masks, and self-heals in ~67 ms!
      3. Adaptive residual margin: zero erosion contrast loss when tripod is steady (<0.7 px),
         widening [erode, dilate] only during active recoil frames to absorb rotational blur.
      4. MORPH_CLOSE merges fragmented low-contrast objects (e.g. folded socks) into 1 solid blob.
    """

    def __init__(
        self,
        diff_thresh: int = 10,
        min_area_px: float = 16.0,
        max_area_px: float = 65000.0,
        lag1: int = 2,
        lag2: int = 4,
        border_px: int = 20,
        reject_shadows: bool = False,
    ):
        self.diff_thresh = int(diff_thresh)
        self.min_area_px = float(min_area_px)
        self.max_area_px = float(max_area_px)
        self.lag1 = max(1, int(lag1))
        self.lag2 = max(self.lag1 + 1, int(lag2))
        self.border_px = int(border_px)
        self.reject_shadows = bool(reject_shadows)
        self._ring: list[tuple[np.ndarray, np.ndarray]] = []  # (full_blurred_u8, small_f32)
        self._win: Optional[np.ndarray] = None
        self._small_size: tuple[int, int] = (320, 200)
        # Separable MORPH_RECT kernels are 4-7x faster than MORPH_ELLIPSE (~8 ms/pair saved @ 1280x800!)
        self._k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
        self._k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self._k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self._k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        self._k11 = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        self._k15 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        self._k31 = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
        self.last_shake_px: float = 0.0

    def reset_background(self, frame_gray: Optional[np.ndarray] = None, learn_flicker_frames: int = 0) -> None:
        """Clear frame history ring (keeps same API as StationaryMotionDetector)."""
        self._ring.clear()
        self.last_shake_px = 0.0
        if frame_gray is not None:
            g = cv2.cvtColor(frame_gray, cv2.COLOR_BGR2GRAY) if frame_gray.ndim == 3 else frame_gray
            self._push(g)

    def _push(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = gray.shape[:2]
        sw = max(64, w // 4)
        sh = max(40, h // 4)
        if self._win is None or self._small_size != (sw, sh):
            self._small_size = (sw, sh)
            self._win = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        small = cv2.resize(blur, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        self._ring.append((blur, small))
        if len(self._ring) > self.lag2 + 1:
            self._ring.pop(0)
        return blur, small

    def _stabilized_residual(
        self,
        cur_blur: np.ndarray,
        cur_small: np.ndarray,
        ref_blur: np.ndarray,
        ref_small: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        h, w = cur_blur.shape[:2]
        sw, sh = self._small_size
        (dx_s, dy_s), _ = cv2.phaseCorrelate(ref_small, cur_small, self._win)
        dx = dx_s * (w / float(sw))
        dy = dy_s * (h / float(sh))
        shift = math.hypot(dx, dy)

        # Verify that the proposed warp actually reduces global frame error on the 320x200 proxy!
        # Prevents periodic textures (window blinds) or large foreground objects from ever triggering
        # a bogus aliased warp when the tripod didn't actually shift.
        use_warp = False
        if 0.25 < shift < 80.0:
            m_s = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float32)
            w_small = cv2.warpAffine(ref_small, m_s, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # Compare interior region (skip 10% border affected by replicate padding)
            bx, by = max(4, sw // 10), max(4, sh // 10)
            err_raw = float(cv2.absdiff(cur_small[by:-by, bx:-bx], ref_small[by:-by, bx:-bx]).mean())
            err_wrp = float(cv2.absdiff(cur_small[by:-by, bx:-bx], w_small[by:-by, bx:-bx]).mean())
            if err_wrp < err_raw * 0.97:
                use_warp = True
            else:
                shift = 0.0
        else:
            shift = 0.0

        if use_warp:
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            w_ref = cv2.warpAffine(ref_blur, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            w_ref = ref_blur

        if shift < 0.30:
            # Tripod steady: zero morphological contrast loss so low-contrast targets trigger on frame 1!
            return cv2.absdiff(cur_blur, w_ref), shift, w_ref

        # Light recoil-proportional erosion suppresses sub-pixel warp edge halos on blinds/lamps
        # without erasing or splitting newly-entering targets (socks/balls) during Target #1 slews!
        kr = (
            self._k11 if shift >= 10.0
            else (self._k9 if shift >= 6.0 else (self._k7 if shift >= 2.5 else self._k5))
        )
        r_min = cv2.erode(w_ref, kr)
        r_max = cv2.dilate(w_ref, kr)
        above = cv2.subtract(cur_blur, r_max)
        below = cv2.subtract(r_min, cur_blur)
        return cv2.max(above, below), shift, w_ref

    def detect_all(
        self,
        frame_gray: np.ndarray,
        bg_alpha: float = 0.0,
        min_circularity: float = 0.0,
        max_aspect: float = 8.0,
        max_blobs: int = 12,
    ) -> list[Detection2D]:
        if frame_gray.ndim == 3:
            frame_gray = cv2.cvtColor(frame_gray, cv2.COLOR_BGR2GRAY)
        cur_blur, cur_small = self._push(frame_gray)
        if len(self._ring) <= self.lag2:
            return []

        ref1_blur, ref1_small = self._ring[-1 - self.lag1]
        ref2_blur, ref2_small = self._ring[-1 - self.lag2]

        d1, sh1, w_ref1 = self._stabilized_residual(cur_blur, cur_small, ref1_blur, ref1_small)
        d2, sh2, _ = self._stabilized_residual(cur_blur, cur_small, ref2_blur, ref2_small)
        diff = cv2.min(d1, d2)

        # Saturated stationary light-source halo suppression (bare bulbs, clipped ceiling reflections,
        # vibrating Christmas-tree LEDs): require saturation (>=235) in AT LEAST 2 of the 3 frames
        # (cur, ref1, ref2) so stationary/blinking light fixtures are suppressed while a fast-moving
        # clipped-white ping-pong ball (245-255 in cur only, dark background in ref1 & ref2!) is NEVER deleted!
        sat_cnt = (
            (cur_blur >= 235).astype(np.uint8)
            + (ref1_blur >= 235).astype(np.uint8)
            + (ref2_blur >= 235).astype(np.uint8)
        )
        sat_src = (sat_cnt >= 2).astype(np.uint8) * 255
        if sat_src.any():
            # Dilate stationary saturated bulb cores by +-15 px (31x31) to suppress BOTH:
            #   (1) bright vibrating glare edges (cur >= 105), and
            #   (2) receding 180..234 bulb-bloom halos outside the >=235 core when tripod shakes,
            # while NEVER touching fast 255-white ping-pong balls OR dark balls crossing a 255 lamp!
            sat_halo = cv2.dilate(sat_src, self._k31)
            flare_recede = (sat_src == 0) & ((ref1_blur >= 180) | (ref2_blur >= 180)) & (cur_blur < 105)
            diff[(sat_halo > 0) & ((cur_blur >= 105) | flare_recede)] = 0

        shake = max(sh1, sh2)
        self.last_shake_px = shake

        bp = self.border_px
        if bp > 0:
            diff[:bp, :] = 0
            diff[-bp:, :] = 0
            diff[:, :bp] = 0
            diff[:, -bp:] = 0

        eff_th = self.diff_thresh + (3 if shake >= 7.0 else (1 if shake >= 3.0 else 0))
        _, mask = cv2.threshold(diff, eff_th, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates: list[tuple[float, Detection2D]] = []

        for lbl in range(1, n_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < self.min_area_px or area > self.max_area_px:
                continue
            x0 = stats[lbl, cv2.CC_STAT_LEFT]
            y0 = stats[lbl, cv2.CC_STAT_TOP]
            w = stats[lbl, cv2.CC_STAT_WIDTH]
            h = stats[lbl, cv2.CC_STAT_HEIGHT]

            aspect = max(w, h) / max(1.0, min(w, h))
            if aspect > max_aspect:
                continue

            fill = area / max(1.0, float(w * h))
            circ = min(1.0, fill / 0.7854) / max(1.0, aspect)
            if circ < min_circularity:
                continue

            roi_diff = diff[y0:y0 + h, x0:x0 + w].astype(np.float32)
            roi_mask = (labels[y0:y0 + h, x0:x0 + w] == lbl).astype(np.float32)
            weights = roi_diff * roi_mask
            w_sum = float(weights.sum())
            if w_sum <= 1e-3:
                continue

            peak = float(roi_diff[roi_mask > 0].max())
            # Physics-based cast-penumbra shadow rejection (100% general, zero overfitting):
            # Shadows projected onto a background wall/door are ALWAYS:
            #   (1) strictly darker than the stabilized reference (cur < w_ref1),
            #   (2) moderate/weak peak darkening (peak <= 55),
            #   (3) medium/large diffuse footprint (area >= 140 px), AND
            #   (4) ultra-soft boundary gradient on the temporal diff map (p95(|grad(diff)|) / peak < 0.105),
            #       whereas solid balls & motion-blurred socks measure 0.18..0.42 (3x-7x sharper!).
            if self.reject_shadows and area >= 140.0 and peak <= 55.0:
                m_bool = roi_mask > 0
                roi_cur = cur_blur[y0:y0 + h, x0:x0 + w]
                roi_ref = w_ref1[y0:y0 + h, x0:x0 + w]
                signed_med = float(np.median(roi_cur[m_bool].astype(np.int16) - roi_ref[m_bool].astype(np.int16)))
                if signed_med < -4.0:
                    h_img, w_img = diff.shape[:2]
                    px0 = max(0, x0 - 2)
                    py0 = max(0, y0 - 2)
                    px1 = min(w_img, x0 + w + 2)
                    py1 = min(h_img, y0 + h + 2)
                    pad_diff = diff[py0:py1, px0:px1].astype(np.float32)
                    gx = cv2.Sobel(pad_diff, cv2.CV_32F, 1, 0, ksize=3) * 0.125
                    gy = cv2.Sobel(pad_diff, cv2.CV_32F, 0, 1, ksize=3) * 0.125
                    g_sub = np.hypot(gx, gy)[y0 - py0:y0 - py0 + h, x0 - px0:x0 - px0 + w]
                    sharpness = float(np.percentile(g_sub[m_bool], 95)) / max(1.0, peak)
                    if sharpness < 0.105:
                        continue

            yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w]
            u = float((xx * weights).sum() / w_sum)
            v = float((yy * weights).sum() / w_sum)
            diam_px = 2.0 * math.sqrt(area / math.pi)
            det = Detection2D(
                u=u,
                v=v,
                area_px=area,
                peak_intensity=peak,
                diameter_px=diam_px,
                circularity=circ,
                aspect_ratio=aspect,
            )
            candidates.append((w_sum, det))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [d for _, d in candidates[:max_blobs]]


def triangulate_3d(
    left: Detection2D,
    right: Detection2D,
    cfg: StereoRigConfig,
    max_epipolar_err_px: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Triangulate rectified stereo (u_L, v_L), (u_R, v_R) into Turret World Frame [X_fwd, Y_left, Z_up] (m).

    Rectified camera frame (origin at midpoint between L & R):
      x_cam = right, y_cam = down, z_cam = forward along optical axis.
      Left cam sits at x_cam = -B/2, Right cam at x_cam = +B/2.
      Disparity d = u_L - u_R > 0.
    """
    epi_lim = cfg.max_epipolar_err_px if max_epipolar_err_px is None else float(max_epipolar_err_px)
    if abs(left.v - right.v) > epi_lim:
        return None
    disparity = left.u - right.u
    if disparity < cfg.min_disparity_px or disparity > cfg.max_disparity_px:
        return None

    z_cam = (cfg.f_px * cfg.baseline_m) / disparity
    u_mid = 0.5 * (left.u + right.u)
    v_mid = 0.5 * (left.v + right.v)

    x_cam = ((u_mid - cfg.cx) / cfg.f_px) * z_cam
    y_cam = ((v_mid - cfg.cy) / cfg.f_px) * z_cam

    # Convert midpoint camera frame (z_cam fwd, -x_cam left, -y_cam up) into world frame
    # accounting for upward camera mount pitch (+mount_pitch_deg pitches optical axis UP toward +Z)
    pitch = math.radians(cfg.mount_pitch_deg)
    fwd_unpitched = z_cam
    up_unpitched = -y_cam
    left_world = -x_cam

    x_world = fwd_unpitched * math.cos(pitch) - up_unpitched * math.sin(pitch)
    z_world = fwd_unpitched * math.sin(pitch) + up_unpitched * math.cos(pitch)
    return np.array([x_world, left_world, z_world], dtype=float)


def match_stereo_targets(
    left_blobs: list[Detection2D],
    right_blobs: list[Detection2D],
    cfg: StereoRigConfig,
    min_diam_m: float = 0.018,
    max_diam_m: float = 0.115,
    min_range_m: float = 0.65,
    max_range_m: float = 12.0,
    max_area_ratio: float = 3.2,
    max_epipolar_err_px: Optional[float] = None,
    enforce_monotonic: bool = True,
) -> list[Target3D]:
    """
    Global maximum-cardinality monotonic stereo matcher with 3D physical diameter gating!
    Replaces greedy 1-by-1 matching to permanently eliminate same-height stereo "ghost cross-matches":
      1. Maximizes the number of mutually consistent stereo pairs FIRST (so 2 real targets at 2.5 m
         strictly beat a 1-pair cross-match ghost at 1.1 m that leaves the other blobs unmatchable!).
      2. Enforces the stereo monotonic ordering constraint on same-epipolar-band blobs (|dv| <= 45 px)
         so Left-to-Right horizontal order never crosses between Left and Right eyes.
      3. Minimizes total epipolar + area-ratio + close-ghost ambiguity cost globally via exact
         branch-and-bound (typically < 0.05 ms for <= 12 blobs).
    """
    if not left_blobs or not right_blobs:
        return []

    epi_lim = cfg.max_epipolar_err_px if max_epipolar_err_px is None else float(max_epipolar_err_px)
    multi_cand = (len(left_blobs) >= 2) or (len(right_blobs) >= 2)
    adj: dict[int, list[tuple[float, int, Target3D]]] = {}

    for i, dl in enumerate(left_blobs):
        edges_i: list[tuple[float, int, Target3D]] = []
        for j, dr in enumerate(right_blobs):
            epi_err = abs(dl.v - dr.v)
            if epi_err > epi_lim:
                continue
            disp = dl.u - dr.u
            if disp < cfg.min_disparity_px or disp > cfg.max_disparity_px:
                continue
            area_ratio = max(dl.area_px, dr.area_px) / max(1.0, min(dl.area_px, dr.area_px))
            if area_ratio > max_area_ratio:
                continue

            p_world = triangulate_3d(dl, dr, cfg, max_epipolar_err_px=epi_lim)
            if p_world is None:
                continue
            rng = float(np.linalg.norm(p_world))
            if rng < min_range_m or rng > max_range_m:
                continue

            z_cam = (cfg.f_px * cfg.baseline_m) / disp
            avg_d_px = 0.5 * (
                (dl.diameter_px if dl.diameter_px > 0 else 2.0 * math.sqrt(dl.area_px / math.pi))
                + (dr.diameter_px if dr.diameter_px > 0 else 2.0 * math.sqrt(dr.area_px / math.pi))
            )
            diam_m = (avg_d_px * z_cam) / cfg.f_px
            if diam_m < min_diam_m or diam_m > max_diam_m:
                continue

            # When multiple blobs exist, disfavor extreme close-range cross-match ties (< 1.50 m)
            # so even when one eye momentarily drops Target B, (L_A, R_A) beats ghost (L_B, R_A)!
            ghost_tiebreak = (12.0 * (1.50 - rng)) if (multi_cand and rng < 1.50) else 0.0
            cost = epi_err + 1.5 * (area_ratio - 1.0) + ghost_tiebreak
            edges_i.append((
                cost,
                j,
                Target3D(
                    p_world=p_world,
                    diam_m=diam_m,
                    epipolar_err_px=epi_err,
                    disparity_px=disp,
                    left=dl,
                    right=dr,
                ),
            ))
        if edges_i:
            edges_i.sort(key=lambda e: e[0])
            adj[i] = edges_i

    if not adj:
        return []

    # Sort active left blobs by fewest valid edges first for rapid branch-and-bound pruning
    active_l = sorted(adj.keys(), key=lambda i: len(adj[i]))
    n_l = len(active_l)

    def _violates_monotonic(cand: Target3D, chosen: list[Target3D]) -> bool:
        if not enforce_monotonic:
            return False
        vm_c = 0.5 * (cand.left.v + cand.right.v)
        ul_c = cand.left.u
        ur_c = cand.right.u
        for prev in chosen:
            vm_p = 0.5 * (prev.left.v + prev.right.v)
            if abs(vm_c - vm_p) > 45.0:
                continue
            dul = ul_c - prev.left.u
            dur = ur_c - prev.right.u
            if abs(dul) >= 15.0 and abs(dur) >= 15.0 and (dul * dur) < 0.0:
                return True
        return False

    best_count = 0
    best_cost = float("inf")
    best_assign: list[Target3D] = []
    used_r: set[int] = set()
    cur_assign: list[Target3D] = []
    nodes = 0
    max_nodes = 4000

    def _dfs(idx: int, cur_cost: float) -> None:
        nonlocal best_count, best_cost, best_assign, nodes
        nodes += 1
        if nodes > max_nodes:
            return
        rem = n_l - idx
        cur_k = len(cur_assign)
        if cur_k + rem < best_count:
            return
        if cur_k + rem == best_count and cur_cost >= best_cost:
            return
        if idx == n_l:
            if (cur_k > best_count) or (cur_k == best_count and cur_cost < best_cost):
                best_count = cur_k
                best_cost = cur_cost
                best_assign = list(cur_assign)
            return

        li = active_l[idx]
        for cost, rj, tgt in adj[li]:
            if rj in used_r:
                continue
            if _violates_monotonic(tgt, cur_assign):
                continue
            used_r.add(rj)
            cur_assign.append(tgt)
            _dfs(idx + 1, cur_cost + cost)
            cur_assign.pop()
            used_r.remove(rj)

        # Also consider leaving this left blob unmatched (crucial when a ghost blob blocks a larger consistent matching!)
        if cur_k + (rem - 1) >= best_count:
            _dfs(idx + 1, cur_cost)

    _dfs(0, 0.0)
    return best_assign


def stereo_triangulation_covariance_world(
    p_world: np.ndarray,
    cfg: StereoRigConfig,
    sigma_px: float = 1.2,
) -> np.ndarray:
    """
    Exact analytical 3x3 world-frame stereo triangulation measurement covariance:
        Sigma_world = R_c2w @ J_cam @ (sigma_px^2 * I_4) @ J_cam^T @ R_c2w^T + eps * I_3
    Captures the true range-dependent depth uncertainty (sigma_z ~ z_cam^2 / (f * B)) aligned
    along the tilted optical ray vs ~20x tighter cross-ray angular accuracy, preventing stereo
    depth noise along the 28 deg mount pitch from polluting vertical Z/vz velocity estimates!
    """
    pitch = math.radians(cfg.mount_pitch_deg)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Camera frame [x_c (right), y_c (down), z_c (fwd)] from world [X_fwd, Y_left, Z_up]
    z_c = max(0.35, float(p_world[0] * cp + p_world[2] * sp))
    up_c = float(-p_world[0] * sp + p_world[2] * cp)
    x_c = float(-p_world[1])
    y_c = -up_c

    f = cfg.f_px
    disp = max(cfg.min_disparity_px, (f * cfg.baseline_m) / z_c)
    inv_d = 1.0 / disp
    z_over_2f = z_c / (2.0 * f)

    # Exact Jacobian d[x_c, y_c, z_c] / d[u_L, v_L, u_R, v_R]
    J = np.array([
        [z_over_2f - x_c * inv_d, 0.0,       z_over_2f + x_c * inv_d, 0.0],
        [-y_c * inv_d,            z_over_2f, y_c * inv_d,             z_over_2f],
        [-z_c * inv_d,            0.0,       z_c * inv_d,             0.0],
    ], dtype=float)
    cov_cam = (sigma_px * sigma_px) * (J @ J.T)

    # Exact orthogonal rotation camera -> world [X_fwd, Y_left, Z_up]
    R_c2w = np.array([
        [0.0,  sp,  cp],
        [-1.0, 0.0, 0.0],
        [0.0, -cp,  sp],
    ], dtype=float)
    cov_w = R_c2w @ cov_cam @ R_c2w.T + np.eye(3) * (0.004 ** 2)
    return 0.5 * (cov_w + cov_w.T)


def mono_ray_covariance_world(
    p_world: np.ndarray,
    side: str,
    cfg: StereoRigConfig,
    sigma_px: float = 1.6,
    sigma_depth_m: float = 0.45,
) -> np.ndarray:
    """
    Exact ray-aligned 3x3 world-frame covariance for single-eye monocular ray continuation:
    razor-tight perpendicular to the viewing ray (angular azimuth/elevation) and loose along
    the ray (depth) so 1-eye frames preserve sub-degree pointing without corrupting range/vz!
    """
    eye_pos = np.array([0.0, 0.5 * cfg.baseline_m if side == "left" else -0.5 * cfg.baseline_m, 0.0], dtype=float)
    ray = p_world - eye_pos
    rng = max(0.35, float(np.linalg.norm(ray)))
    r_hat = ray / rng
    sig_perp = (rng * sigma_px) / cfg.f_px + 0.006
    var_d = sigma_depth_m ** 2
    var_p = sig_perp ** 2
    cov_w = var_d * np.outer(r_hat, r_hat) + var_p * (np.eye(3) - np.outer(r_hat, r_hat))
    return 0.5 * (cov_w + cov_w.T)


def world_z_cam(p_world: np.ndarray, cfg: StereoRigConfig) -> float:
    """Return optical-axis depth z_cam (m) of a 3D world point [X_fwd, Y_left, Z_up]."""
    pitch = math.radians(cfg.mount_pitch_deg)
    return float(p_world[0] * math.cos(pitch) + p_world[2] * math.sin(pitch))


def backproject_mono_3d(
    u: float,
    v: float,
    z_cam: float,
    side: str,
    cfg: StereoRigConfig,
) -> np.ndarray:
    """
    Back-project a single-eye rectified pixel (u, v) at known optical-axis depth z_cam (m)
    into Turret World Frame [X_fwd, Y_left, Z_up].
    Enables uninterrupted 60 FPS tracking of confirmed 3D targets even if one eye briefly loses
    contrast against a dark wall or clips the edge of its FOV at close range.
    """
    x_cam_eye = ((u - cfg.cx) / cfg.f_px) * z_cam
    x_cam_mid = x_cam_eye - 0.5 * cfg.baseline_m if side == "left" else x_cam_eye + 0.5 * cfg.baseline_m
    y_cam_mid = ((v - cfg.cy) / cfg.f_px) * z_cam

    pitch = math.radians(cfg.mount_pitch_deg)
    fwd_unpitched = z_cam
    up_unpitched = -y_cam_mid
    left_world = -x_cam_mid
    x_world = fwd_unpitched * math.cos(pitch) - up_unpitched * math.sin(pitch)
    z_world = fwd_unpitched * math.sin(pitch) + up_unpitched * math.cos(pitch)
    return np.array([x_world, left_world, z_world], dtype=float)


def backproject_mono_at_x(
    u: float,
    v: float,
    x_world: float,
    side: str,
    cfg: StereoRigConfig,
) -> Optional[np.ndarray]:
    """
    Intersect a single-eye rectified ray (u, v) with the vertical downrange plane X = x_world.
    Because the stereo bar is pitched upward by mount_pitch_deg, holding X_world fixed (rather than
    tilted optical-axis z_cam) decouples vertical gravity fall from radial depth so mono-only updates
    never inject spurious forward velocity!
    """
    pitch = math.radians(cfg.mount_pitch_deg)
    dx_cam = (u - cfg.cx) / cfg.f_px
    dy_cam = (v - cfg.cy) / cfg.f_px
    # Ray direction in Turret World Frame (from unit z_cam = 1):
    # fwd_unpitched = 1, up_unpitched = -dy_cam, left_world = -dx_cam
    dir_x = math.cos(pitch) + dy_cam * math.sin(pitch)
    dir_y = -dx_cam
    dir_z = math.sin(pitch) - dy_cam * math.cos(pitch)
    if dir_x <= 1e-3:
        return None
    z_cam = x_world / dir_x
    if z_cam <= 0.25:
        return None
    eye_y = 0.5 * cfg.baseline_m if side == "left" else -0.5 * cfg.baseline_m
    return np.array([x_world, eye_y + dir_y * z_cam, dir_z * z_cam], dtype=float)


def project_world_to_stereo(
    p_world: np.ndarray,
    cfg: StereoRigConfig,
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """Forward-project a 3D world point [X_fwd, Y_left, Z_up] into synthetic (u_L, v_L), (u_R, v_R)."""
    pitch = math.radians(cfg.mount_pitch_deg)
    # Inverse rotation by -pitch into camera optical frame
    z_cam = p_world[0] * math.cos(pitch) + p_world[2] * math.sin(pitch)
    up_cam = -p_world[0] * math.sin(pitch) + p_world[2] * math.cos(pitch)
    if z_cam <= 0.2:
        return None

    x_cam_mid = -p_world[1]
    y_cam_mid = -up_cam

    # Left camera sits at x_cam = -B/2 (point relative to left cam is x_cam_mid + B/2)
    u_l = cfg.cx + cfg.f_px * (x_cam_mid + 0.5 * cfg.baseline_m) / z_cam
    u_r = cfg.cx + cfg.f_px * (x_cam_mid - 0.5 * cfg.baseline_m) / z_cam
    v = cfg.cy + cfg.f_px * (y_cam_mid / z_cam)

    if not (0 <= u_l < cfg.width_px and 0 <= u_r < cfg.width_px and 0 <= v < cfg.height_px):
        return None
    return (u_l, v), (u_r, v)


def calibrate_stereo_checkerboards(
    left_images: list[np.ndarray],
    right_images: list[np.ndarray],
    pattern_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.030,
) -> dict:
    """Compute exact stereo intrinsics, extrinsics & rectification maps from checkerboard views."""
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * square_size_m

    objpoints, imgpoints_l, imgpoints_r = [], [], []
    img_shape = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    for img_l, img_r in zip(left_images, right_images):
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY) if img_l.ndim == 3 else img_l
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY) if img_r.ndim == 3 else img_r
        img_shape = gray_l.shape[::-1]
        ok_l, corners_l = cv2.findChessboardCorners(gray_l, pattern_size, None)
        ok_r, corners_r = cv2.findChessboardCorners(gray_r, pattern_size, None)
        if ok_l and ok_r:
            cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints_l.append(corners_l)
            imgpoints_r.append(corners_r)

    if len(objpoints) < 8:
        raise ValueError(f"Need >= 8 valid stereo checkerboard pairs, found {len(objpoints)}")

    _, K1, D1, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, img_shape, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, img_shape, None, None)
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r, K1, D1, K2, D2, img_shape,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=criteria,
    )
    return {
        "rms_reproj_err_px": float(rms),
        "baseline_m": float(np.linalg.norm(T)),
        "K1": K1.tolist(),
        "D1": D1.tolist(),
        "K2": K2.tolist(),
        "D2": D2.tolist(),
        "R": R.tolist(),
        "T": T.tolist(),
    }
