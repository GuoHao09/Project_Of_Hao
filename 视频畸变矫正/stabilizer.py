"""Static-background camera shake stabilization (lock-to-reference, single-pass homography composition)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

STABILIZE_MOTION_MODES = {
    "rigid": "旋转 + 平移 (推荐，三脚架振动，严格保持物理比例尺)",
    "translation": "仅 XY 平移 (轻微平行抖动，最稳健)",
    "homography": "全透视 8-DOF (较大幅度云台俯仰/偏航晃动)",
}

STABILIZE_REF_MODES = {
    "calib_or_start": "优先标定参考画面 (无则用导出起始帧)",
    "start_frame": "导出起始帧",
    "first_frame": "实验视频第 0 帧",
}

STABILIZE_ROI_MODES = {
    "auto_outside": "自动排除标定流动区域 (免框选)",
    "custom_rois": "手动框选静止背景区 (抗大面积碎屑流，推荐)",
}


@dataclass
class StabilizeFrameResult:
    """Estimated motion from current frame to reference frame (x_ref ~ M @ x_cur)."""

    M: np.ndarray
    dx_px: float
    dy_px: float
    rot_deg: float
    scale: float
    inliers: int
    reproj_rmse_px: float
    method: str
    fallback: bool = False


def make_identity_result() -> StabilizeFrameResult:
    """Return exact identity stabilization result (used for the reference frame itself)."""
    return StabilizeFrameResult(
        M=np.eye(3, dtype=np.float64),
        dx_px=0.0,
        dy_px=0.0,
        rot_deg=0.0,
        scale=1.0,
        inliers=0,
        reproj_rmse_px=0.0,
        method="identity",
        fallback=False,
    )


def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _fit_kabsch_rigid_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean rigid fit (pure rotation + translation, scale == 1.0) mapping src -> dst."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    h_cov = (src - src_mean).T @ (dst - dst_mean)
    u, _s, vt = np.linalg.svd(h_cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = dst_mean - r @ src_mean
    m = np.eye(3, dtype=np.float64)
    m[:2, :2] = r
    m[:2, 2] = t
    return m


def _project_points_2d(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts, ones]) @ m.T
    w = hom[:, 2:3]
    safe_w = np.where(np.abs(w) > 1e-9, w, 1.0)
    return hom[:, :2] / safe_w


class FrameStabilizer:
    """Tracks static background features against a fixed reference frame to remove camera shake."""

    def __init__(
        self,
        ref_bgr: np.ndarray,
        motion: str = "rigid",
        roi_mode: str = "auto_outside",
        exclude_polygons: Optional[Sequence[Sequence[Sequence[float]]]] = None,
        custom_rois: Optional[Sequence[Sequence[float]]] = None,
        max_shift_px: float = 120.0,
        max_track_width: int = 1600,
    ):
        if motion not in STABILIZE_MOTION_MODES:
            raise ValueError(f"未知稳像运动模型: {motion}")
        if roi_mode not in STABILIZE_ROI_MODES:
            raise ValueError(f"未知静止区域模式: {roi_mode}")

        self.motion = motion
        self.roi_mode = roi_mode
        self.max_shift_px = max(10.0, float(max_shift_px))
        self.warnings: list[str] = []

        ref_gray_full = _to_gray(ref_bgr)
        self.full_h, self.full_w = ref_gray_full.shape[:2]

        scale_track = min(1.0, float(max_track_width) / float(max(self.full_w, self.full_h)))
        if scale_track < 1.0:
            self.tw = max(64, int(round(self.full_w * scale_track)))
            self.th = max(64, int(round(self.full_h * scale_track)))
            self._ref_gray = cv2.resize(ref_gray_full, (self.tw, self.th), interpolation=cv2.INTER_AREA)
        else:
            self.tw, self.th = self.full_w, self.full_h
            self._ref_gray = ref_gray_full.copy()

        self._sx = self.tw / float(self.full_w)
        self._sy = self.th / float(self.full_h)
        self._s_mat = np.diag([self._sx, self._sy, 1.0])
        self._s_inv = np.diag([1.0 / self._sx, 1.0 / self._sy, 1.0])
        self._max_shift_scaled = self.max_shift_px * max(self._sx, self._sy)
        self._last_valid_M_scaled = np.eye(3, dtype=np.float64)

        self._static_mask = self._build_static_mask(roi_mode, exclude_polygons, custom_rois)
        self._ref_pts = self._detect_ref_corners(self._ref_gray, self._static_mask)

        self._orb = cv2.ORB_create(nfeatures=1200)
        self._ref_orb_kp, self._ref_orb_des = self._orb.detectAndCompute(self._ref_gray, self._static_mask)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        if len(self._ref_pts) < 6 and (self._ref_orb_des is None or len(self._ref_orb_kp) < 6):
            self.warnings.append("提示：静止参考区纹理特征较少，稳像可能自动回退或降级。")

    def _build_static_mask(
        self,
        roi_mode: str,
        exclude_polygons: Optional[Sequence[Sequence[Sequence[float]]]],
        custom_rois: Optional[Sequence[Sequence[float]]],
    ) -> np.ndarray:
        mask = np.zeros((self.th, self.tw), dtype=np.uint8)
        if roi_mode == "custom_rois":
            valid_boxes = 0
            if custom_rois:
                for roi in custom_rois:
                    if len(roi) != 4:
                        continue
                    x0, y0, x1, y1 = (float(v) for v in roi)
                    x_lo = max(0, min(self.tw - 1, int(round(min(x0, x1) * self._sx))))
                    x_hi = max(0, min(self.tw, int(round(max(x0, x1) * self._sx))))
                    y_lo = max(0, min(self.th - 1, int(round(min(y0, y1) * self._sy))))
                    y_hi = max(0, min(self.th, int(round(max(y0, y1) * self._sy))))
                    if x_hi - x_lo >= 4 and y_hi - y_lo >= 4:
                        mask[y_lo:y_hi, x_lo:x_hi] = 255
                        valid_boxes += 1
            if valid_boxes == 0:
                self.warnings.append("提示：未框选有效静止背景区，已临时回退为全画面背景跟踪。")
                mask.fill(255)
        else:
            mask.fill(255)
            if exclude_polygons:
                excl = np.zeros((self.th, self.tw), dtype=np.uint8)
                has_poly = False
                for poly in exclude_polygons:
                    if not poly or len(poly) < 3:
                        continue
                    pts = np.array([[p[0] * self._sx, p[1] * self._sy] for p in poly], dtype=np.int32)
                    cv2.fillPoly(excl, [pts], 255)
                    has_poly = True
                if has_poly:
                    k_pad = max(8, int(round(0.012 * max(self.tw, self.th))))
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_pad + 1, 2 * k_pad + 1))
                    excl = cv2.dilate(excl, kernel)
                    mask[excl > 0] = 0

        white = int(np.count_nonzero(mask))
        if white < 200 or white < int(0.03 * self.tw * self.th):
            self.warnings.append("提示：可用静止背景面积过小 (<3%)，已自动放宽为全画面背景跟踪。")
            mask.fill(255)
        return mask

    @staticmethod
    def _detect_ref_corners(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=450,
            qualityLevel=0.01,
            minDistance=10,
            mask=mask,
            blockSize=7,
        )
        if pts is None or len(pts) < 12:
            pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=450,
                qualityLevel=0.002,
                minDistance=8,
                mask=mask,
                blockSize=7,
            )
        if pts is None or len(pts) == 0:
            return np.empty((0, 1, 2), dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03)
        cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), criteria)
        return pts.astype(np.float32)

    def reset_temporal_hint(self) -> None:
        self._last_valid_M_scaled = np.eye(3, dtype=np.float64)

    def _fit_model(
        self, cur_pts: np.ndarray, ref_pts: np.ndarray
    ) -> Optional[tuple[np.ndarray, int, float]]:
        """Fit scaled transform cur -> ref; returns (M_scaled, inlier_count, rmse_scaled) or None."""
        n = len(cur_pts)
        cur = cur_pts.reshape(-1, 2).astype(np.float64)
        ref = ref_pts.reshape(-1, 2).astype(np.float64)

        if self.motion == "translation":
            if n < 4:
                return None
            diff = ref - cur
            med = np.median(diff, axis=0)
            dists = np.linalg.norm(diff - med, axis=1)
            inliers = dists <= 2.0
            inlier_cnt = int(np.count_nonzero(inliers))
            if inlier_cnt < 4:
                return None
            shift = diff[inliers].mean(axis=0)
            m = np.eye(3, dtype=np.float64)
            m[0, 2] = float(shift[0])
            m[1, 2] = float(shift[1])
            err = np.linalg.norm((cur[inliers] + shift) - ref[inliers], axis=1)
            rmse = float(np.sqrt(np.mean(err ** 2)))
        elif self.motion == "rigid":
            if n < 5:
                return None
            aff, inl = cv2.estimateAffinePartial2D(
                cur,
                ref,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=2000,
                confidence=0.995,
            )
            if aff is None or inl is None:
                return None
            inliers = inl.ravel() > 0
            inlier_cnt = int(np.count_nonzero(inliers))
            if inlier_cnt < 5:
                return None
            sx_est = float(math.hypot(aff[0, 0], aff[1, 0]))
            if not (0.90 <= sx_est <= 1.10):
                return None
            m = _fit_kabsch_rigid_2d(cur[inliers], ref[inliers])
            proj = _project_points_2d(m, cur[inliers])
            err = np.linalg.norm(proj - ref[inliers], axis=1)
            rmse = float(np.sqrt(np.mean(err ** 2)))
        else:  # homography
            if n < 10:
                return None
            hom, inl = cv2.findHomography(
                cur,
                ref,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=2000,
                confidence=0.995,
            )
            if hom is None or inl is None:
                return None
            inliers = inl.ravel() > 0
            inlier_cnt = int(np.count_nonzero(inliers))
            if inlier_cnt < 10:
                return None
            m = hom.astype(np.float64)
            if abs(m[2, 2]) < 1e-9:
                return None
            m /= m[2, 2]
            det2 = float(np.linalg.det(m[:2, :2]))
            if not (0.5 <= det2 <= 2.0):
                return None
            corners = np.array([[0.0, 0.0, 1.0], [self.tw, 0.0, 1.0], [self.tw, self.th, 1.0], [0.0, self.th, 1.0]])
            w_corners = (corners @ m.T)[:, 2]
            if not bool(np.all(w_corners > 0.2)):
                return None
            proj = _project_points_2d(m, cur[inliers])
            err = np.linalg.norm(proj - ref[inliers], axis=1)
            rmse = float(np.sqrt(np.mean(err ** 2)))

        # Sanity guards: bounded rotation & center displacement
        try:
            m_inv = np.linalg.inv(m)
        except np.linalg.LinAlgError:
            return None
        center = np.array([[self.tw / 2.0, self.th / 2.0]], dtype=np.float64)
        c_proj = _project_points_2d(m_inv, center)[0]
        c_shift = float(np.linalg.norm(c_proj - center[0]))
        rot_deg = abs(math.degrees(math.atan2(m_inv[1, 0], m_inv[0, 0])))
        if not math.isfinite(c_shift) or not math.isfinite(rot_deg):
            return None
        if c_shift > self._max_shift_scaled or rot_deg > 20.0:
            return None
        return m, inlier_cnt, rmse

    def _run_lk_stage(
        self, cur_gray: np.ndarray, hint_m_scaled: Optional[np.ndarray]
    ) -> Optional[tuple[np.ndarray, int, float]]:
        if len(self._ref_pts) < 4:
            return None
        use_init = hint_m_scaled is not None and not np.allclose(hint_m_scaled, np.eye(3))
        if use_init:
            try:
                m_inv = np.linalg.inv(hint_m_scaled)
                init_pts = cv2.perspectiveTransform(self._ref_pts, m_inv).astype(np.float32)
                flags = cv2.OPTFLOW_USE_INITIAL_FLOW
            except Exception:
                init_pts = None
                flags = 0
        else:
            init_pts = None
            flags = 0

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(
            self._ref_gray,
            cur_gray,
            self._ref_pts,
            init_pts,
            winSize=(21, 21),
            maxLevel=4,
            criteria=criteria,
            flags=flags,
        )
        if p1 is None or st1 is None:
            return None
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
            cur_gray,
            self._ref_gray,
            p1,
            None,
            winSize=(21, 21),
            maxLevel=4,
            criteria=criteria,
        )
        if p0_back is None or st2 is None:
            return None

        fb_err = np.linalg.norm((p0_back - self._ref_pts).reshape(-1, 2), axis=1)
        px = p1[:, 0, 0]
        py = p1[:, 0, 1]
        valid = (
            (st1.ravel() == 1)
            & (st2.ravel() == 1)
            & (fb_err < 1.5)
            & (px >= 0.0)
            & (px < self.tw)
            & (py >= 0.0)
            & (py < self.th)
        )
        if int(np.count_nonzero(valid)) < 4:
            return None
        return self._fit_model(p1[valid].reshape(-1, 2), self._ref_pts[valid].reshape(-1, 2))

    def _run_orb_stage(self, cur_gray: np.ndarray) -> Optional[tuple[np.ndarray, int, float]]:
        if self._ref_orb_des is None or len(self._ref_orb_kp) < 6:
            return None
        kp_cur, des_cur = self._orb.detectAndCompute(cur_gray, None)
        if des_cur is None or len(kp_cur) < 6:
            return None
        matches = self._bf.knnMatch(des_cur, self._ref_orb_des, k=2)
        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 6:
            return None
        cur_pts = np.array([kp_cur[m.queryIdx].pt for m in good], dtype=np.float64)
        ref_pts = np.array([self._ref_orb_kp[m.trainIdx].pt for m in good], dtype=np.float64)
        return self._fit_model(cur_pts, ref_pts)

    def _build_result(
        self,
        m_scaled: np.ndarray,
        inliers: int,
        rmse_scaled: float,
        method: str,
        fallback: bool,
    ) -> StabilizeFrameResult:
        m_full = self._s_inv @ m_scaled @ self._s_mat
        if abs(m_full[2, 2]) > 1e-9:
            m_full = m_full / m_full[2, 2]
        m_inv = np.linalg.inv(m_full)
        center = np.array([[self.full_w / 2.0, self.full_h / 2.0]], dtype=np.float64)
        c_proj = _project_points_2d(m_inv, center)[0]
        dx_px = float(c_proj[0] - center[0, 0])
        dy_px = float(c_proj[1] - center[0, 1])
        rot_deg = float(math.degrees(math.atan2(m_inv[1, 0], m_inv[0, 0])))
        if self.motion in ("rigid", "translation"):
            scale = 1.0
        else:
            scale = float(math.sqrt(max(1e-9, abs(np.linalg.det(m_full[:2, :2])))))
        rmse_full = float(rmse_scaled / max(1e-6, 0.5 * (self._sx + self._sy)))
        return StabilizeFrameResult(
            M=m_full,
            dx_px=dx_px,
            dy_px=dy_px,
            rot_deg=rot_deg,
            scale=scale,
            inliers=inliers,
            reproj_rmse_px=rmse_full,
            method=method,
            fallback=fallback,
        )

    def estimate(self, cur_bgr: np.ndarray, use_temporal_hint: bool = True) -> StabilizeFrameResult:
        """Estimate transform M mapping current frame pixels to reference frame pixels."""
        cur_gray_full = _to_gray(cur_bgr)
        if cur_gray_full.shape[:2] != (self.full_h, self.full_w):
            raise ValueError(
                f"待稳像帧分辨率 ({cur_gray_full.shape[1]}×{cur_gray_full.shape[0]}) "
                f"与参考帧 ({self.full_w}×{self.full_h}) 不一致。"
            )
        if (self.tw, self.th) != (self.full_w, self.full_h):
            cur_gray = cv2.resize(cur_gray_full, (self.tw, self.th), interpolation=cv2.INTER_AREA)
        else:
            cur_gray = cur_gray_full

        # Stage 1: Pyramidal LK optical flow with optional temporal hint
        hint = self._last_valid_M_scaled if use_temporal_hint else None
        lk_res = self._run_lk_stage(cur_gray, hint)
        if lk_res is not None:
            m_s, inl, rmse = lk_res
            self._last_valid_M_scaled = m_s
            return self._build_result(m_s, inl, rmse, "lk", fallback=False)

        # Stage 2: ORB feature matching for large shake jumps, then LK sub-pixel refinement
        orb_res = self._run_orb_stage(cur_gray)
        if orb_res is not None:
            m_orb, inl_orb, rmse_orb = orb_res
            refined = self._run_lk_stage(cur_gray, m_orb)
            if refined is not None:
                m_s, inl, rmse = refined
                self._last_valid_M_scaled = m_s
                return self._build_result(m_s, inl, rmse, "orb+lk", fallback=False)
            self._last_valid_M_scaled = m_orb
            return self._build_result(m_orb, inl_orb, rmse_orb, "orb", fallback=False)

        # Fallback: reuse last valid transform
        return self._build_result(self._last_valid_M_scaled, 0, 0.0, "fallback", fallback=True)
