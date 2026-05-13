import math

import cv2
import numpy as np


def mask_array(mask, length):
    if mask is None:
        return np.zeros((length,), dtype=bool)
    arr = np.asarray(mask).reshape(-1)
    if arr.size != length:
        return np.zeros((length,), dtype=bool)
    return arr > 0


def grid_coverage(points, image_shape, rows=3, cols=3):
    if points is None or len(points) == 0:
        return 0.0
    height, width = image_shape[:2]
    pts = np.asarray(points, dtype=float)
    xs = np.clip((pts[:, 0] / max(float(width), 1.0) * cols).astype(int), 0, cols - 1)
    ys = np.clip((pts[:, 1] / max(float(height), 1.0) * rows).astype(int), 0, rows - 1)
    occupied = set((int(y), int(x)) for x, y in zip(xs, ys))
    return float(len(occupied)) / float(rows * cols)


def grid_entropy(points, image_shape, rows=3, cols=3):
    if points is None or len(points) == 0:
        return 0.0
    height, width = image_shape[:2]
    pts = np.asarray(points, dtype=float)
    xs = np.clip((pts[:, 0] / max(float(width), 1.0) * cols).astype(int), 0, cols - 1)
    ys = np.clip((pts[:, 1] / max(float(height), 1.0) * rows).astype(int), 0, rows - 1)
    counts = np.zeros((rows, cols), dtype=float)
    for x, y in zip(xs, ys):
        counts[int(y), int(x)] += 1.0
    probs = counts.reshape(-1)
    probs = probs[probs > 0] / max(float(probs.sum()), 1.0)
    if probs.size == 0:
        return 0.0
    return float(-(probs * np.log(probs)).sum() / math.log(rows * cols))


def summarize_residuals(values, inliers=None):
    if values is None or len(values) == 0:
        return 0.0, 0.0, 0.0
    vals = np.asarray(values, dtype=float).reshape(-1)
    if inliers is not None and np.asarray(inliers).size == vals.size and np.any(inliers):
        vals = vals[np.asarray(inliers, dtype=bool)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    return float(np.median(vals)), float(np.percentile(vals, 90)), float(np.mean(vals))


def affine_residual(A, pts_prev, pts_curr):
    projected = pts_prev.dot(A[:, :2].T) + A[:, 2]
    return np.linalg.norm(projected - pts_curr, axis=1)


def homography_residual(H, pts_prev, pts_curr):
    projected = cv2.perspectiveTransform(pts_prev.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    return np.linalg.norm(projected - pts_curr, axis=1)


def quality_score(inlier_ratio, coverage, residual_p90, residual_scale, sane=True):
    if not sane:
        return 0.0
    residual_term = 1.0 / (1.0 + max(float(residual_p90), 0.0) / max(float(residual_scale), 1e-6))
    return float(inlier_ratio) * float(coverage) * residual_term


def tlwh_to_corners(tlwh):
    x, y, w, h = np.asarray(tlwh, dtype=float)
    return np.asarray([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def corners_to_tlwh(corners):
    pts = np.asarray(corners, dtype=float)
    x1, y1 = np.min(pts, axis=0)
    x2, y2 = np.max(pts, axis=0)
    return np.asarray([x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)], dtype=float)


def transform_tlwh_affine(tlwh, A):
    corners = tlwh_to_corners(tlwh)
    warped = corners.dot(A[:, :2].T) + A[:, 2]
    return corners_to_tlwh(warped)


def transform_tlwh_homography(tlwh, H):
    corners = tlwh_to_corners(tlwh).reshape(-1, 1, 2).astype(np.float64)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    return corners_to_tlwh(warped)


class FlowMotionExperts(object):
    """Rule-based 2D motion experts for Flow-MoE-AMOT v1.

    The module estimates global 2D motion once per frame pair, then optionally
    adds a local residual-flow correction per track. It never uses depth or
    learned parameters.
    """

    def __init__(self, opt=None):
        self.opt = opt
        self.downscale = max(1, int(getattr(opt, "flow_moe_downscale", 2)))
        self.lk_max_corners = int(getattr(opt, "flow_moe_lk_max_corners", 1200))
        self.lk_quality_level = float(getattr(opt, "flow_moe_lk_quality_level", 0.01))
        self.lk_min_distance = float(getattr(opt, "flow_moe_lk_min_distance", 3.0))
        self.min_points = int(getattr(opt, "flow_moe_min_points", 20))
        self.ransac_reproj = float(getattr(opt, "flow_moe_ransac_reproj", 4.0))
        self.residual_radius = float(getattr(opt, "flow_moe_residual_radius", 0.35))
        self.grid_rows = int(getattr(opt, "flow_moe_grid_rows", 3))
        self.grid_cols = int(getattr(opt, "flow_moe_grid_cols", 3))
        self.orb = cv2.ORB_create(
            nfeatures=int(getattr(opt, "flow_moe_orb_features", 1200)),
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=int(getattr(opt, "flow_moe_orb_fast_threshold", 12)),
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def analyze_pair(self, prev_img, curr_img, boxes=None):
        prev_gray = self._gray(prev_img)
        curr_gray = self._gray(curr_img)
        features = {}
        lk = self._estimate_lk_affine(prev_gray, curr_gray)
        orb = self._estimate_orb_models(prev_gray, curr_gray)
        features.update(lk["features"])
        features.update(orb["features"])
        box_list = [] if boxes is None else list(boxes)
        local = self._summarize_local_residuals(
            box_list,
            lk.get("flow_prev"),
            lk.get("flow_curr"),
            lk.get("affine"),
            orb.get("homography"),
            prev_gray.shape,
        )
        features.update(local)
        return {
            "features": features,
            "affine": lk.get("affine"),
            "homography": orb.get("homography"),
            "flow_prev": lk.get("flow_prev"),
            "flow_curr": lk.get("flow_curr"),
        }

    def apply(self, tracks, prev_img, curr_img, router, detections=None):
        boxes = [track.tlwh.copy() for track in tracks]
        packet = self.analyze_pair(prev_img, curr_img, boxes=boxes)
        image_shape = curr_img.shape
        usage = {"total": len(tracks), "affine_lk_gmc": 0, "homography": 0, "residual_flow": 0, "kf": 0}
        for track in tracks:
            route = self._apply_track(track, packet, router, image_shape)
            usage[route.get("selected_expert", "kf")] = usage.get(route.get("selected_expert", "kf"), 0) + 1
        return packet, usage

    def _apply_track(self, track, packet, router, image_shape):
        track.flow_moe_valid = False
        track.flow_moe_conf = 0.0
        track.flow_moe_expert = "kf"
        track.flow_moe_debug = {}
        track.flow_moe_B_kf = track.tlwh.copy()
        track.flow_moe_B_affine = None
        track.flow_moe_B_homo = None
        track.flow_moe_B_residual = None
        track.flow_moe_B_prior = track.flow_moe_B_kf.copy()
        track.prior_tlwh = None
        track.prior_source = "kf"

        kf_tlwh = track.tlwh.copy()
        A = packet.get("affine")
        H = packet.get("homography")
        if A is not None:
            track.flow_moe_B_affine = transform_tlwh_affine(kf_tlwh, A)
        if H is not None:
            track.flow_moe_B_homo = transform_tlwh_homography(kf_tlwh, H)
        residual = {
            "median_residual": [0.0, 0.0],
            "local_flow_median_magnitude": 0.0,
            "direction_consistency": 0.0,
            "residual_magnitude": 0.0,
            "local_spatial_sanity": 0.0,
        }
        if track.flow_moe_B_affine is not None:
            track.flow_moe_B_residual = track.flow_moe_B_affine.copy()
            residual = self.local_residual_for_box(
                kf_tlwh,
                packet.get("flow_prev"),
                packet.get("flow_curr"),
                A,
                H,
                image_shape,
            )
            if residual["local_spatial_sanity"] > 0.0:
                track.flow_moe_B_residual[:2] += np.asarray(residual["median_residual"], dtype=float)
        features = dict(packet.get("features", {}))
        features.update(residual)
        route = router.select(features)
        track.flow_moe_debug = dict(route)
        track.flow_moe_debug.update(residual)

        selected = route.get("selected_expert", "kf")
        if selected == "kf":
            return route

        prior_map = {
            "affine_lk_gmc": (track.flow_moe_B_affine, "affine"),
            "homography": (track.flow_moe_B_homo, "homography"),
            "residual_flow": (track.flow_moe_B_residual, "residual"),
            "kf": (track.flow_moe_B_kf, "kf"),
        }
        prior, prior_type = prior_map.get(selected, (track.flow_moe_B_kf, "kf"))

        if prior is None or not self._box_sane(prior, kf_tlwh, image_shape):
            fallback = dict(route)
            fallback.update({
                "selected_expert": "kf",
                "routing_reason": "selected prior failed box sanity",
                "selected_prior_type": "kf",
                "expert_conf": 0.0,
                "fallback_reason": "invalid_{}".format(selected),
                "fallback_flag": True,
            })
            track.flow_moe_debug = fallback
            return fallback

        track.flow_moe_B_prior = prior.copy()
        track.prior_tlwh = prior.copy()
        track.prior_source = "flow_moe"
        track.flow_moe_valid = True
        track.flow_moe_conf = float(route.get("expert_conf", 0.0))
        track.flow_moe_expert = selected
        track.flow_moe_prior_type = prior_type
        return route

    def local_residual_for_box(self, tlwh, flow_prev, flow_curr, affine, homography, image_shape):
        out = {
            "median_residual": [0.0, 0.0],
            "local_flow_median_magnitude": 0.0,
            "direction_consistency": 0.0,
            "residual_magnitude": 0.0,
            "local_spatial_sanity": 0.0,
        }
        if flow_prev is None or flow_curr is None or len(flow_prev) == 0:
            return out
        x, y, w, h = np.asarray(tlwh, dtype=float)
        pad_x = max(4.0, self.residual_radius * w)
        pad_y = max(4.0, self.residual_radius * h)
        pts = np.asarray(flow_prev, dtype=float)
        mask = (
            (pts[:, 0] >= x - pad_x) & (pts[:, 0] <= x + w + pad_x) &
            (pts[:, 1] >= y - pad_y) & (pts[:, 1] <= y + h + pad_y)
        )
        if int(mask.sum()) < 4:
            return out
        prev_local = flow_prev[mask]
        curr_local = flow_curr[mask]
        if homography is not None:
            projected = cv2.perspectiveTransform(prev_local.reshape(-1, 1, 2).astype(np.float64), homography).reshape(-1, 2)
        elif affine is not None:
            projected = prev_local.dot(affine[:, :2].T) + affine[:, 2]
        else:
            projected = prev_local
        residual = curr_local - projected
        flow = curr_local - prev_local
        flow_mag = np.linalg.norm(flow, axis=1)
        residual_mag = np.linalg.norm(residual, axis=1)
        median_residual = np.median(residual, axis=0)
        norms = np.linalg.norm(flow, axis=1)
        valid = norms > 1e-6
        direction_consistency = 0.0
        if np.any(valid):
            dirs = flow[valid] / norms[valid, None]
            mean_dir = np.mean(dirs, axis=0)
            direction_consistency = float(np.clip(np.linalg.norm(mean_dir), 0.0, 1.0))
        coverage = grid_coverage(prev_local, image_shape, rows=2, cols=2)
        out.update({
            "median_residual": [float(median_residual[0]), float(median_residual[1])],
            "local_flow_median_magnitude": float(np.median(flow_mag)) if flow_mag.size else 0.0,
            "direction_consistency": direction_consistency,
            "residual_magnitude": float(np.median(residual_mag)) if residual_mag.size else 0.0,
            "local_spatial_sanity": float(np.clip(coverage * min(1.0, len(prev_local) / 8.0), 0.0, 1.0)),
        })
        return out

    def _estimate_lk_affine(self, prev_gray, curr_gray):
        height, width = prev_gray.shape[:2]
        scale = self.downscale
        prev_small = prev_gray
        curr_small = curr_gray
        if scale > 1:
            prev_small = cv2.resize(prev_gray, (width // scale, height // scale))
            curr_small = cv2.resize(curr_gray, (width // scale, height // scale))
        keypoints = cv2.goodFeaturesToTrack(
            prev_small,
            mask=None,
            maxCorners=self.lk_max_corners,
            qualityLevel=self.lk_quality_level,
            minDistance=self.lk_min_distance,
            blockSize=3,
            useHarrisDetector=False,
            k=0.04,
        )
        out = self._empty_lk_features()
        if keypoints is None or len(keypoints) < self.min_points:
            return {"features": out, "affine": None, "flow_prev": None, "flow_curr": None}
        matched, status, _ = cv2.calcOpticalFlowPyrLK(prev_small, curr_small, keypoints, None)
        if matched is None or status is None:
            out["g_failure"] = "lk_failed"
            return {"features": out, "affine": None, "flow_prev": None, "flow_curr": None}
        keep = status.reshape(-1) > 0
        prev_pts = keypoints.reshape(-1, 2)[keep]
        curr_pts = matched.reshape(-1, 2)[keep]
        out["g_tracked_points"] = int(len(prev_pts))
        if len(prev_pts) < self.min_points:
            return {"features": out, "affine": None, "flow_prev": prev_pts * scale, "flow_curr": curr_pts * scale}
        A_small, mask = cv2.estimateAffinePartial2D(
            prev_pts,
            curr_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj / float(scale),
            confidence=0.99,
            maxIters=2000,
        )
        if A_small is None:
            out["g_failure"] = "affine_failed"
            return {"features": out, "affine": None, "flow_prev": prev_pts * scale, "flow_curr": curr_pts * scale}
        A = A_small.astype(float)
        A[0, 2] *= scale
        A[1, 2] *= scale
        prev_orig = prev_pts * float(scale)
        curr_orig = curr_pts * float(scale)
        inliers = mask_array(mask, len(prev_orig))
        residuals = affine_residual(A, prev_orig, curr_orig)
        med, p90, mean = summarize_residuals(residuals, inliers)
        coverage = grid_coverage(prev_orig[inliers], prev_gray.shape, self.grid_rows, self.grid_cols)
        entropy = grid_entropy(prev_orig[inliers], prev_gray.shape, self.grid_rows, self.grid_cols)
        det = float(np.linalg.det(A[:, :2]))
        sane = bool(np.isfinite(det) and 0.25 <= abs(det) <= 4.0)
        ratio = float(inliers.sum()) / float(max(len(prev_orig), 1))
        out.update({
            "g_success": bool(sane and inliers.sum() >= self.min_points),
            "g_failure": "" if sane and inliers.sum() >= self.min_points else "weak_lk_affine",
            "g_inliers": int(inliers.sum()),
            "g_inlier_ratio": ratio,
            "g_spatial_coverage": coverage,
            "g_spatial_entropy": entropy,
            "g_residual_median": med,
            "g_residual_p90": p90,
            "g_residual_mean": mean,
            "g_det": det,
            "g_score": quality_score(ratio, coverage, p90, self.ransac_reproj, sane=sane),
        })
        return {"features": out, "affine": A, "flow_prev": prev_orig, "flow_curr": curr_orig}

    def _estimate_orb_models(self, prev_gray, curr_gray):
        out = self._empty_orb_features()
        kp_prev, des_prev = self.orb.detectAndCompute(prev_gray, None)
        kp_curr, des_curr = self.orb.detectAndCompute(curr_gray, None)
        out["n_keypoints_prev"] = len(kp_prev) if kp_prev is not None else 0
        out["n_keypoints_curr"] = len(kp_curr) if kp_curr is not None else 0
        if des_prev is None or des_curr is None or len(kp_prev) < self.min_points or len(kp_curr) < self.min_points:
            return {"features": out, "homography": None}
        matches = self.matcher.knnMatch(des_prev, des_curr, 2)
        good = []
        for pair in matches:
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)
        out["n_raw_matches"] = int(len(matches))
        out["n_good_matches"] = int(len(good))
        if len(good) < self.min_points:
            return {"features": out, "homography": None}
        pts_prev = np.asarray([kp_prev[m.queryIdx].pt for m in good], dtype=np.float64)
        pts_curr = np.asarray([kp_curr[m.trainIdx].pt for m in good], dtype=np.float64)

        H, h_mask = cv2.findHomography(
            pts_prev,
            pts_curr,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj,
            confidence=0.99,
        )
        if H is not None:
            h_inliers = mask_array(h_mask, len(pts_prev))
            h_res = homography_residual(H, pts_prev, pts_curr)
            med, p90, mean = summarize_residuals(h_res, h_inliers)
            det = float(np.linalg.det(H[:2, :2]))
            cond = float(np.linalg.cond(H[:2, :2])) if np.all(np.isfinite(H[:2, :2])) else float("inf")
            sane = bool(np.isfinite(det) and np.isfinite(cond) and abs(det) > 1e-8 and cond < 100.0)
            ratio = float(h_inliers.sum()) / float(max(len(pts_prev), 1))
            coverage = grid_coverage(pts_prev[h_inliers], prev_gray.shape, self.grid_rows, self.grid_cols)
            entropy = grid_entropy(pts_prev[h_inliers], prev_gray.shape, self.grid_rows, self.grid_cols)
            out.update({
                "h_success": bool(sane and h_inliers.sum() >= self.min_points),
                "h_failure": "" if sane and h_inliers.sum() >= self.min_points else "weak_homography",
                "h_inliers": int(h_inliers.sum()),
                "h_inlier_ratio": ratio,
                "h_spatial_coverage": coverage,
                "h_spatial_entropy": entropy,
                "h_residual_median": med,
                "h_residual_p90": p90,
                "h_residual_mean": mean,
                "h_det": det,
                "h_condition": cond,
                "h_score": quality_score(ratio, coverage, p90, self.ransac_reproj, sane=sane),
            })

        A, a_mask = cv2.estimateAffinePartial2D(
            pts_prev,
            pts_curr,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj,
            confidence=0.99,
            maxIters=2000,
        )
        if A is not None:
            a_inliers = mask_array(a_mask, len(pts_prev))
            a_res = affine_residual(A, pts_prev, pts_curr)
            med, p90, mean = summarize_residuals(a_res, a_inliers)
            det = float(np.linalg.det(A[:, :2]))
            sane = bool(np.isfinite(det) and 0.25 <= abs(det) <= 4.0)
            ratio = float(a_inliers.sum()) / float(max(len(pts_prev), 1))
            coverage = grid_coverage(pts_prev[a_inliers], prev_gray.shape, self.grid_rows, self.grid_cols)
            entropy = grid_entropy(pts_prev[a_inliers], prev_gray.shape, self.grid_rows, self.grid_cols)
            out.update({
                "a_success": bool(sane and a_inliers.sum() >= self.min_points),
                "a_failure": "" if sane and a_inliers.sum() >= self.min_points else "weak_affine_orb",
                "a_inliers": int(a_inliers.sum()),
                "a_inlier_ratio": ratio,
                "a_spatial_coverage": coverage,
                "a_spatial_entropy": entropy,
                "a_residual_median": med,
                "a_residual_p90": p90,
                "a_residual_mean": mean,
                "a_det": det,
                "a_score": quality_score(ratio, coverage, p90, self.ransac_reproj, sane=sane),
            })
        return {"features": out, "homography": H}

    def _summarize_local_residuals(self, boxes, flow_prev, flow_curr, affine, homography, image_shape):
        local_rows = [
            self.local_residual_for_box(box, flow_prev, flow_curr, affine, homography, image_shape)
            for box in boxes
        ]
        if not local_rows:
            return {
                "local_flow_median_magnitude": 0.0,
                "direction_consistency": 0.0,
                "residual_magnitude": 0.0,
                "local_spatial_sanity": 0.0,
                "foreground_overlap_ratio": 0.0,
                "detection_density": 0.0,
                "object_size_proxy": 0.0,
                "track_age_proxy": 0.0,
            }
        def median(key):
            vals = [row[key] for row in local_rows if np.isfinite(float(row[key]))]
            return float(np.median(vals)) if vals else 0.0
        areas = [float(box[2] * box[3]) for box in boxes if len(box) >= 4]
        image_area = float(max(image_shape[0] * image_shape[1], 1))
        return {
            "local_flow_median_magnitude": median("local_flow_median_magnitude"),
            "direction_consistency": median("direction_consistency"),
            "residual_magnitude": median("residual_magnitude"),
            "local_spatial_sanity": median("local_spatial_sanity"),
            "foreground_overlap_ratio": self._foreground_overlap_ratio(boxes, image_shape),
            "detection_density": float(len(boxes)) / image_area * 100000.0,
            "object_size_proxy": float(np.median(areas) / image_area) if areas else 0.0,
            "track_age_proxy": 0.0,
        }

    @staticmethod
    def _foreground_overlap_ratio(boxes, image_shape):
        if not boxes:
            return 0.0
        height, width = image_shape[:2]
        area_sum = 0.0
        for box in boxes:
            x, y, w, h = np.asarray(box, dtype=float)
            x1 = np.clip(x, 0, width)
            y1 = np.clip(y, 0, height)
            x2 = np.clip(x + w, 0, width)
            y2 = np.clip(y + h, 0, height)
            area_sum += max(0.0, x2 - x1) * max(0.0, y2 - y1)
        return float(np.clip(area_sum / float(max(height * width, 1)), 0.0, 1.0))

    @staticmethod
    def _gray(img):
        if img.ndim == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _box_sane(prior, kf_tlwh, image_shape):
        if prior is None or not np.all(np.isfinite(prior)):
            return False
        height, width = image_shape[:2]
        x, y, w, h = prior
        if w < 1.0 or h < 1.0 or w > 2.5 * width or h > 2.5 * height:
            return False
        kx, ky, kw, kh = kf_tlwh
        center_move = np.linalg.norm((prior[:2] + prior[2:] * 0.5) - (kf_tlwh[:2] + kf_tlwh[2:] * 0.5))
        max_move = max(80.0, 2.5 * max(kw, kh))
        return bool(center_move <= max_move)

    @staticmethod
    def _empty_lk_features():
        return {
            "g_success": False, "g_failure": "not_enough_lk_points", "g_tracked_points": 0,
            "g_inliers": 0, "g_inlier_ratio": 0.0, "g_spatial_coverage": 0.0,
            "g_spatial_entropy": 0.0, "g_residual_median": 0.0, "g_residual_p90": 0.0,
            "g_residual_mean": 0.0, "g_det": 0.0, "g_score": 0.0,
        }

    @staticmethod
    def _empty_orb_features():
        return {
            "n_keypoints_prev": 0, "n_keypoints_curr": 0, "n_raw_matches": 0, "n_good_matches": 0,
            "h_success": False, "h_failure": "not_enough_matches", "h_inliers": 0,
            "h_inlier_ratio": 0.0, "h_spatial_coverage": 0.0, "h_spatial_entropy": 0.0,
            "h_residual_median": 0.0, "h_residual_p90": 0.0, "h_residual_mean": 0.0,
            "h_det": 0.0, "h_condition": 0.0, "h_score": 0.0,
            "a_success": False, "a_failure": "not_enough_matches", "a_inliers": 0,
            "a_inlier_ratio": 0.0, "a_spatial_coverage": 0.0, "a_spatial_entropy": 0.0,
            "a_residual_median": 0.0, "a_residual_p90": 0.0, "a_residual_mean": 0.0,
            "a_det": 0.0, "a_score": 0.0,
        }
