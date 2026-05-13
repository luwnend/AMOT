import math

import cv2
import numpy as np

from lib.tracking_utils.motion_moe_types import GlobalMotionCue, LocalResidualCue


class MotionMoEFlow(object):
    """Sparse LK optical-flow cues for Motion-Source MoE."""

    def __init__(self, opt=None):
        self.lk_max_corners = int(getattr(opt, "motion_moe_lk_max_corners", 1200))
        self.lk_quality_level = float(getattr(opt, "motion_moe_lk_quality_level", 0.01))
        self.lk_min_distance = float(getattr(opt, "motion_moe_lk_min_distance", 4.0))
        self.min_global_points = int(getattr(opt, "motion_moe_min_global_points", 24))
        self.ransac_reproj = float(getattr(opt, "motion_moe_ransac_reproj", 4.0))
        self.tau_reproj = float(getattr(opt, "motion_moe_reproj_tau", 4.0))
        self.exclude_foreground = bool(getattr(opt, "motion_moe_exclude_foreground", True))
        self.foreground_dilation = int(getattr(opt, "motion_moe_foreground_dilation", 8))
        self.local_patch_scale = float(getattr(opt, "motion_moe_local_patch_scale", 0.25))
        self.local_max_corners = int(getattr(opt, "motion_moe_local_max_corners", 80))
        self.residual_mag_norm = float(getattr(opt, "motion_moe_residual_mag_norm", 10.0))

    def prepare(self, prev_img, curr_img, prev_boxes=None, curr_boxes=None):
        prev_gray = self.to_gray(prev_img)
        curr_gray = self.to_gray(curr_img)
        cue, points = self.estimate_global(prev_gray, curr_gray, prev_boxes, curr_boxes)
        return {
            "prev_gray": prev_gray,
            "curr_gray": curr_gray,
            "global_cue": cue,
            "global_points": points,
        }

    def estimate_global(self, prev_gray, curr_gray, prev_boxes=None, curr_boxes=None):
        if prev_gray is None or curr_gray is None:
            return GlobalMotionCue(reason="missing_image"), {}
        mask = self.foreground_mask(prev_gray.shape, prev_boxes, curr_boxes)
        pts0 = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.lk_max_corners,
            qualityLevel=self.lk_quality_level,
            minDistance=self.lk_min_distance,
            mask=mask,
        )
        if pts0 is None or len(pts0) < self.min_global_points:
            return GlobalMotionCue(
                reason="too_few_global_points",
                inlier_count=0,
            ), {}
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None)
        if pts1 is None or status is None:
            return GlobalMotionCue(reason="lk_failed"), {}
        pts0 = pts0.reshape(-1, 2)
        pts1 = pts1.reshape(-1, 2)
        valid = status.reshape(-1) > 0
        valid &= np.isfinite(pts0).all(axis=1) & np.isfinite(pts1).all(axis=1)
        h, w = prev_gray.shape[:2]
        valid &= (pts1[:, 0] >= 0) & (pts1[:, 0] < w) & (pts1[:, 1] >= 0) & (pts1[:, 1] < h)
        pts0_v = pts0[valid]
        pts1_v = pts1[valid]
        if len(pts0_v) < self.min_global_points:
            return GlobalMotionCue(reason="too_few_valid_lk_points"), {
                "prev_points": pts0_v,
                "curr_points": pts1_v,
            }
        affine, inliers = cv2.estimateAffinePartial2D(
            pts0_v,
            pts1_v,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj,
            maxIters=2000,
            confidence=0.99,
        )
        if affine is None or not np.isfinite(affine).all():
            return GlobalMotionCue(reason="affine_ransac_failed"), {
                "prev_points": pts0_v,
                "curr_points": pts1_v,
            }
        inlier_mask = inliers.reshape(-1).astype(bool) if inliers is not None else np.ones((len(pts0_v),), dtype=bool)
        inlier_count = int(inlier_mask.sum())
        if inlier_count <= 0:
            return GlobalMotionCue(reason="no_affine_inliers"), {
                "prev_points": pts0_v,
                "curr_points": pts1_v,
            }
        projected = self.apply_affine_points(pts0_v, affine)
        residual = np.linalg.norm(projected - pts1_v, axis=1)
        reproj = float(np.mean(residual[inlier_mask])) if np.any(inlier_mask) else float(np.mean(residual))
        inlier_ratio = float(inlier_count) / float(max(len(pts0_v), 1))
        coverage = self.spatial_coverage(pts0_v[inlier_mask], prev_gray.shape)
        disp = pts1_v[inlier_mask] - pts0_v[inlier_mask]
        magnitude = float(np.median(np.linalg.norm(disp, axis=1))) if len(disp) else 0.0
        confidence = (
            0.35 * self.clip01(inlier_ratio) +
            0.25 * self.clip01(float(inlier_count) / 80.0) +
            0.25 * self.clip01(coverage) +
            0.15 * math.exp(-max(reproj, 0.0) / max(self.tau_reproj, 1e-6))
        )
        cue = GlobalMotionCue(
            affine_matrix=np.asarray(affine, dtype=float),
            valid=True,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            reprojection_error=reproj,
            spatial_coverage=coverage,
            global_motion_magnitude=magnitude,
            global_confidence=self.clip01(confidence),
            reason="ok",
        )
        return cue, {
            "prev_points": pts0_v,
            "curr_points": pts1_v,
            "inlier_mask": inlier_mask,
        }

    def estimate_local(self, prev_gray, curr_gray, tlwh, global_cue, track_id=-1):
        if prev_gray is None or curr_gray is None:
            return LocalResidualCue(track_id=track_id, reason="missing_image")
        if global_cue is None or global_cue.affine_matrix is None:
            return LocalResidualCue(track_id=track_id, reason="missing_global_affine")
        x, y, w, h = np.asarray(tlwh, dtype=float)
        if w <= 1 or h <= 1:
            return LocalResidualCue(track_id=track_id, reason="invalid_box")
        H, W = prev_gray.shape[:2]
        pad_x = max(2.0, self.local_patch_scale * w)
        pad_y = max(2.0, self.local_patch_scale * h)
        x1 = int(max(0, math.floor(x - pad_x)))
        y1 = int(max(0, math.floor(y - pad_y)))
        x2 = int(min(W - 1, math.ceil(x + w + pad_x)))
        y2 = int(min(H - 1, math.ceil(y + h + pad_y)))
        if x2 <= x1 or y2 <= y1:
            return LocalResidualCue(track_id=track_id, reason="empty_local_roi")
        mask = np.zeros(prev_gray.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
        pts0 = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.local_max_corners,
            qualityLevel=self.lk_quality_level,
            minDistance=max(2.0, self.lk_min_distance * 0.5),
            mask=mask,
        )
        if pts0 is None or len(pts0) < 2:
            return LocalResidualCue(track_id=track_id, reason="too_few_local_points")
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None)
        if pts1 is None or status is None:
            return LocalResidualCue(track_id=track_id, reason="local_lk_failed")
        pts0 = pts0.reshape(-1, 2)
        pts1 = pts1.reshape(-1, 2)
        valid = status.reshape(-1) > 0
        valid &= np.isfinite(pts0).all(axis=1) & np.isfinite(pts1).all(axis=1)
        valid &= (pts1[:, 0] >= 0) & (pts1[:, 0] < W) & (pts1[:, 1] >= 0) & (pts1[:, 1] < H)
        pts0_v = pts0[valid]
        pts1_v = pts1[valid]
        valid_count = int(len(pts0_v))
        if valid_count < 2:
            return LocalResidualCue(
                track_id=track_id,
                valid_point_count=valid_count,
                valid_ratio=float(valid_count) / float(max(len(pts0), 1)),
                reason="too_few_valid_local_points",
            )
        global_pred = self.apply_affine_points(pts0_v, global_cue.affine_matrix)
        residual = pts1_v - global_pred
        median = np.median(residual, axis=0)
        mag = float(np.linalg.norm(median))
        consistency = self.direction_consistency(residual, median)
        valid_ratio = float(valid_count) / float(max(len(pts0), 1))
        confidence = (
            0.35 * self.clip01(float(valid_count) / 10.0) +
            0.30 * self.clip01(consistency) +
            0.20 * self.clip01(mag / max(self.residual_mag_norm, 1e-6)) +
            0.15 * self.clip01(valid_ratio)
        )
        return LocalResidualCue(
            track_id=track_id,
            residual_dx=float(median[0]),
            residual_dy=float(median[1]),
            residual_magnitude=mag,
            direction_consistency=consistency,
            valid_point_count=valid_count,
            valid_ratio=valid_ratio,
            local_confidence=self.clip01(confidence),
            valid=True,
            reason="ok",
        )

    def foreground_mask(self, image_shape, prev_boxes=None, curr_boxes=None):
        if not self.exclude_foreground:
            return None
        h, w = image_shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        for box in list(prev_boxes or []) + list(curr_boxes or []):
            x, y, bw, bh = np.asarray(box, dtype=float)
            pad = float(self.foreground_dilation)
            x1 = int(max(0, math.floor(x - pad)))
            y1 = int(max(0, math.floor(y - pad)))
            x2 = int(min(w - 1, math.ceil(x + bw + pad)))
            y2 = int(min(h - 1, math.ceil(y + bh + pad)))
            if x2 > x1 and y2 > y1:
                cv2.rectangle(mask, (x1, y1), (x2, y2), 0, thickness=-1)
        return mask

    @staticmethod
    def to_gray(img):
        if img is None:
            return None
        arr = np.asarray(img)
        if arr.ndim == 2:
            return arr.astype(np.uint8, copy=False)
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def apply_affine_points(points, affine):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        A = np.asarray(affine, dtype=float)
        return pts.dot(A[:, :2].T) + A[:, 2]

    @staticmethod
    def spatial_coverage(points, image_shape, rows=4, cols=4):
        if points is None or len(points) == 0:
            return 0.0
        h, w = image_shape[:2]
        pts = np.asarray(points, dtype=float)
        xs = np.clip((pts[:, 0] / max(float(w), 1.0) * cols).astype(int), 0, cols - 1)
        ys = np.clip((pts[:, 1] / max(float(h), 1.0) * rows).astype(int), 0, rows - 1)
        return float(len(set((int(y), int(x)) for x, y in zip(xs, ys)))) / float(rows * cols)

    @staticmethod
    def direction_consistency(residual, median):
        vectors = np.asarray(residual, dtype=float).reshape(-1, 2)
        med = np.asarray(median, dtype=float).reshape(2)
        med_norm = float(np.linalg.norm(med))
        if med_norm < 1e-6 or vectors.size == 0:
            return 0.0
        norms = np.linalg.norm(vectors, axis=1)
        valid = norms > 1e-6
        if not np.any(valid):
            return 0.0
        cos = vectors[valid].dot(med / med_norm) / norms[valid]
        cos = np.clip(cos, -1.0, 1.0)
        return float(np.mean(np.maximum(cos, 0.0)))

    @staticmethod
    def clip01(value):
        return max(0.0, min(1.0, float(value)))
