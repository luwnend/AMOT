import numpy as np


class GeometryMotionPrior(object):
    """Project previous-frame track boxes into the current frame with depth+pose.

    Geo-AMOT v1 uses bottom-center as the primary anchor and bottom strip median
    as the default depth statistic. Bbox center is only a fallback. The module is
    intentionally conservative: numerical or reliability failures mark the prior
    invalid and leave the caller on the original AMOT/Kalman path.
    """

    def __init__(self, opt, cache_reader):
        self.opt = opt
        self.cache_reader = cache_reader
        self.lambda_base = getattr(opt, "geo_lambda", 0.7)
        self.min_conf = getattr(opt, "geo_min_conf", 0.2)
        self.bottom_strip_ratio = getattr(opt, "geo_bottom_strip_ratio", 0.2)
        self.min_depth_valid_ratio = getattr(opt, "geo_min_depth_valid_ratio", 0.3)
        self.center_patch_ratio = getattr(opt, "geo_center_patch_ratio", 0.2)
        self.depth_ema_alpha = getattr(opt, "geo_depth_ema_alpha", 0.7)
        self.max_reproj_dist = getattr(opt, "geo_max_reproj_dist", 250.0)
        self.max_scale_change = getattr(opt, "geo_max_scale_change", 1.8)
        self.strict_quality_gate = getattr(opt, "geo_strict_quality_gate", False)
        self.pose_hard_min_inliers = getattr(opt, "geo_hard_min_inliers", 0.0)
        self.pose_hard_min_inlier_ratio = getattr(opt, "geo_hard_min_inlier_ratio", 0.0)
        self.pose_hard_min_grid_coverage = getattr(opt, "geo_hard_min_grid_coverage", 0.0)
        self.max_geo_kf_center_dist = getattr(opt, "geo_max_kf_center_dist", 0.0)
        self.max_geo_area_ratio = getattr(opt, "geo_max_area_ratio", 0.0)
        self.adaptive_gate = getattr(opt, "geo_adaptive_gate", False)
        self.adaptive_min_pose_quality = getattr(opt, "geo_adaptive_min_pose_quality", 0.15)
        self.adaptive_high_pose_quality = getattr(opt, "geo_adaptive_high_pose_quality", 0.7)
        self.adaptive_min_lambda = getattr(opt, "geo_adaptive_min_lambda", 0.15)

    def apply(self, tracks, seq_name, prev_frame_id, curr_frame_id, image_shape):
        if not tracks or not self.cache_reader or not self.cache_reader.enabled():
            self._invalidate(tracks)
            return

        packet = self.cache_reader.get_frame_packet(seq_name, prev_frame_id, curr_frame_id, image_shape)
        if not packet["valid"]:
            self._invalidate(tracks)
            return
        if self.strict_quality_gate and not self._packet_quality_ok(packet):
            self._invalidate(tracks)
            return

        for track in tracks:
            self._predict_track(track, packet, image_shape)

    def _invalidate(self, tracks):
        for track in tracks:
            track.geo_tlwh = None
            track.geo_conf = 0.0
            track.geo_valid = False
            track.prior_tlwh = None
            track.prior_source = "kf"

    def _predict_track(self, track, packet, image_shape):
        track.geo_tlwh = None
        track.geo_conf = 0.0
        track.geo_valid = False
        track.prior_tlwh = track.tlwh.copy()
        track.prior_source = "kf"

        tlwh = track.tlwh.copy()
        depth, depth_rel = self._sample_depth(packet["depth_prev"], tlwh)
        depth_source = "bottom"
        if depth is None:
            depth, depth_rel = self._sample_center_depth(packet["depth_prev"], tlwh)
            depth_source = "center"
        if depth is None and hasattr(track, "geo_depth_ema"):
            depth = track.geo_depth_ema
            depth_rel = 0.25
            depth_source = "ema"
        if depth is None or depth <= 1e-6:
            return

        anchor = self._bottom_center(tlwh)
        projected = self._project_anchor(anchor, depth, packet["K"], packet["T_prev_to_curr"])
        if projected is None:
            return

        u_new, v_new, z_new = projected
        if z_new <= 1e-6:
            return
        if not self._in_reasonable_image_range(u_new, v_new, image_shape):
            return

        old_anchor = np.asarray(anchor, dtype=float)
        new_anchor = np.asarray([u_new, v_new], dtype=float)
        motion = np.linalg.norm(new_anchor - old_anchor)
        if motion > self.max_reproj_dist:
            return

        scale = np.clip(depth / z_new, 1.0 / self.max_scale_change, self.max_scale_change)
        geo_w = max(1.0, tlwh[2] * scale)
        geo_h = max(1.0, tlwh[3] * scale)
        geo_tlwh = np.asarray([u_new - geo_w * 0.5, v_new - geo_h, geo_w, geo_h], dtype=float)

        if not np.all(np.isfinite(geo_tlwh)):
            return
        if not self._geo_box_sane(geo_tlwh, tlwh, image_shape):
            return

        pose_rel = packet["pose_quality"] * packet["intrinsic_quality"]
        if self.adaptive_gate:
            pose_rel = self._adaptive_pose_quality(packet) * packet["intrinsic_quality"]
            if pose_rel < self.adaptive_min_pose_quality:
                return
            denom = max(self.adaptive_high_pose_quality - self.adaptive_min_pose_quality, 1e-6)
            pose_weight = np.clip((pose_rel - self.adaptive_min_pose_quality) / denom, 0.0, 1.0)
            lambda_eff = self.adaptive_min_lambda + (self.lambda_base - self.adaptive_min_lambda) * pose_weight
            conf = float(np.clip(lambda_eff * depth_rel, 0.0, 1.0))
        else:
            conf = float(np.clip(self.lambda_base * depth_rel * pose_rel, 0.0, 1.0))
        if conf < self.min_conf:
            return

        if depth_source in ("bottom", "center"):
            if hasattr(track, "geo_depth_ema"):
                track.geo_depth_ema = self.depth_ema_alpha * track.geo_depth_ema + (1.0 - self.depth_ema_alpha) * depth
            else:
                track.geo_depth_ema = depth

        kf_tlwh = track.tlwh.copy()
        prior_tlwh = conf * geo_tlwh + (1.0 - conf) * kf_tlwh

        track.geo_tlwh = geo_tlwh
        track.geo_conf = conf
        track.geo_valid = True
        track.prior_tlwh = prior_tlwh
        track.prior_source = "geo"

    def _sample_depth(self, depth_map, tlwh):
        if depth_map is None or depth_map.ndim != 2:
            return None, 0.0
        height, width = depth_map.shape[:2]
        x, y, w, h = tlwh
        x1 = int(np.floor(x + 0.25 * w))
        x2 = int(np.ceil(x + 0.75 * w))
        y1 = int(np.floor(y + (1.0 - self.bottom_strip_ratio) * h))
        y2 = int(np.ceil(y + h))
        return self._median_depth(depth_map, x1, y1, x2, y2, width, height)

    def _sample_center_depth(self, depth_map, tlwh):
        if depth_map is None or depth_map.ndim != 2:
            return None, 0.0
        height, width = depth_map.shape[:2]
        x, y, w, h = tlwh
        patch_w = max(2.0, w * self.center_patch_ratio)
        patch_h = max(2.0, h * self.center_patch_ratio)
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        x1 = int(np.floor(cx - 0.5 * patch_w))
        x2 = int(np.ceil(cx + 0.5 * patch_w))
        y1 = int(np.floor(cy - 0.5 * patch_h))
        y2 = int(np.ceil(cy + 0.5 * patch_h))
        return self._median_depth(depth_map, x1, y1, x2, y2, width, height)

    def _median_depth(self, depth_map, x1, y1, x2, y2, width, height):
        x1 = int(np.clip(x1, 0, width - 1))
        x2 = int(np.clip(x2, x1 + 1, width))
        y1 = int(np.clip(y1, 0, height - 1))
        y2 = int(np.clip(y2, y1 + 1, height))
        patch = depth_map[y1:y2, x1:x2]
        if patch.size == 0:
            return None, 0.0
        valid = patch[np.isfinite(patch) & (patch > 1e-6)]
        valid_ratio = float(valid.size) / float(patch.size)
        if valid.size == 0 or valid_ratio < self.min_depth_valid_ratio:
            return None, 0.0
        return float(np.median(valid)), float(np.clip(valid_ratio, 0.0, 1.0))

    @staticmethod
    def _bottom_center(tlwh):
        x, y, w, h = tlwh
        return np.asarray([x + 0.5 * w, y + h], dtype=float)

    @staticmethod
    def _project_anchor(anchor, depth, K, T_prev_to_curr):
        try:
            K_inv = np.linalg.inv(K)
            uv1 = np.asarray([anchor[0], anchor[1], 1.0], dtype=float)
            point_prev = depth * K_inv.dot(uv1)
            point_prev_h = np.r_[point_prev, 1.0]
            point_curr = T_prev_to_curr.dot(point_prev_h)[:3]
            if not np.all(np.isfinite(point_curr)) or point_curr[2] <= 1e-6:
                return None
            uvw = K.dot(point_curr)
            if abs(uvw[2]) <= 1e-9:
                return None
            return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2]), float(point_curr[2])
        except Exception:
            return None

    def _in_reasonable_image_range(self, u, v, image_shape):
        height, width = image_shape[:2]
        margin = self.max_reproj_dist
        return -margin <= u <= width + margin and -margin <= v <= height + margin

    def _packet_quality_ok(self, packet):
        metadata = packet.get("pose_metadata") or {}
        if self.pose_hard_min_inliers > 0 and float(metadata.get("n_inliers", 0.0)) < self.pose_hard_min_inliers:
            return False
        if self.pose_hard_min_inlier_ratio > 0 and float(metadata.get("inlier_ratio", 0.0)) < self.pose_hard_min_inlier_ratio:
            return False
        if self.pose_hard_min_grid_coverage > 0:
            grid_prev = float(metadata.get("grid_coverage_prev", 0.0))
            grid_curr = float(metadata.get("grid_coverage_curr", 0.0))
            if min(grid_prev, grid_curr) < self.pose_hard_min_grid_coverage:
                return False
        return True

    def _adaptive_pose_quality(self, packet):
        metadata = packet.get("pose_metadata") or {}
        if metadata and metadata.get("success", False):
            n_inliers = float(metadata.get("n_inliers", 0.0))
            inlier_ratio = float(metadata.get("inlier_ratio", 0.0))
            inlier_quality = n_inliers / float(max(getattr(self.cache_reader, "pose_quality_inliers", 80.0), 1e-6))
            ratio_quality = inlier_ratio / float(max(getattr(self.cache_reader, "pose_quality_inlier_ratio", 0.03), 1e-6))
            grid_prev = float(metadata.get("inlier_grid_coverage_prev", metadata.get("grid_coverage_prev", 1.0)))
            grid_curr = float(metadata.get("inlier_grid_coverage_curr", metadata.get("grid_coverage_curr", 1.0)))
            grid_quality = np.clip(min(grid_prev, grid_curr) / 0.5, 0.0, 1.0)
            dynamic_overlap = metadata.get(
                "inlier_dynamic_overlap_either",
                metadata.get("dynamic_overlap_either", None),
            )
            dynamic_quality = 1.0
            if dynamic_overlap is not None:
                dynamic_quality = 1.0 - np.clip(float(dynamic_overlap), 0.0, 1.0)
            return float(np.clip(min(inlier_quality, ratio_quality, grid_quality, dynamic_quality), 0.0, 1.0))
        return float(np.clip(packet.get("pose_quality", 0.0), 0.0, 1.0))

    def _geo_box_sane(self, geo_tlwh, kf_tlwh, image_shape):
        height, width = image_shape[:2]
        x, y, w, h = geo_tlwh
        if w <= 0 or h <= 0:
            return False
        if x + w < 0 or y + h < 0 or x > width or y > height:
            return False
        if self.max_geo_kf_center_dist > 0:
            geo_center = np.asarray([x + 0.5 * w, y + 0.5 * h], dtype=float)
            kf_center = np.asarray([kf_tlwh[0] + 0.5 * kf_tlwh[2], kf_tlwh[1] + 0.5 * kf_tlwh[3]], dtype=float)
            if np.linalg.norm(geo_center - kf_center) > self.max_geo_kf_center_dist:
                return False
        if self.max_geo_area_ratio > 0:
            geo_area = max(w * h, 1e-6)
            kf_area = max(kf_tlwh[2] * kf_tlwh[3], 1e-6)
            ratio = max(geo_area / kf_area, kf_area / geo_area)
            if ratio > self.max_geo_area_ratio:
                return False
        return True
