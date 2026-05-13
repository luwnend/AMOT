#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def frame_key(frame_id):
    return "{:07d}".format(int(frame_id))


def load_k(cache_root, seq_name=None):
    path = Path(cache_root) / "intrinsics.json"
    if not path.is_file():
        raise RuntimeError("Missing intrinsics file: {}".format(path))
    with path.open() as reader:
        data = json.load(reader)
    if seq_name and "sequences" in data and seq_name in data["sequences"]:
        return np.asarray(data["sequences"][seq_name]["K"], dtype=np.float64), "intrinsics.json:sequences"
    return np.asarray(data["K"], dtype=np.float64), "intrinsics.json:K"


def preprocess(gray, use_clahe):
    if not use_clahe:
        return gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def load_mask_results(path, max_frames, score_thresh, categories):
    if not path:
        return {}
    result_path = Path(path)
    if not result_path.is_file():
        raise RuntimeError("Missing mask result file: {}".format(result_path))
    category_set = None
    if categories:
        category_set = {int(item) for item in categories.split(",") if item.strip()}
    by_frame = {}
    with result_path.open() as reader:
        for line in reader:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            frame_id = int(float(parts[0]))
            if frame_id > max_frames:
                continue
            score = float(parts[6])
            if score < score_thresh:
                continue
            if category_set is not None and len(parts) > 7:
                category = int(float(parts[7]))
                if category not in category_set:
                    continue
            x, y, w, h = [float(value) for value in parts[2:6]]
            by_frame.setdefault(frame_id, []).append((x, y, w, h))
    return by_frame


def build_feature_mask(shape, boxes, dilation_ratio):
    mask = np.full(shape, 255, dtype=np.uint8)
    height, width = shape[:2]
    for x, y, w, h in boxes:
        x1, y1, x2, y2 = dilated_box_xyxy(x, y, w, h, width, height, dilation_ratio)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0
    return mask


def dilated_box_xyxy(x, y, w, h, width, height, dilation_ratio):
    pad = dilation_ratio * max(w, h)
    x1 = int(np.floor(max(0.0, x - pad)))
    y1 = int(np.floor(max(0.0, y - pad)))
    x2 = int(np.ceil(min(float(width), x + w + pad)))
    y2 = int(np.ceil(min(float(height), y + h + pad)))
    return x1, y1, x2, y2


def mask_area_ratio(shape, boxes, dilation_ratio):
    if not boxes:
        return 0.0
    mask = np.zeros(shape, dtype=np.uint8)
    height, width = shape[:2]
    for x, y, w, h in boxes:
        x1, y1, x2, y2 = dilated_box_xyxy(x, y, w, h, width, height, dilation_ratio)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return float(mask.sum()) / float(max(mask.size, 1))


def suppress_mask_borders(mask, border_ratio):
    if mask is None or border_ratio <= 0:
        return mask
    height, width = mask.shape[:2]
    bx = int(round(width * border_ratio))
    by = int(round(height * border_ratio))
    if bx > 0:
        mask[:, :bx] = 0
        mask[:, width - bx:] = 0
    if by > 0:
        mask[:by, :] = 0
        mask[height - by:, :] = 0
    return mask


def rotation_orthogonality_error(rotation):
    ident = np.eye(3, dtype=np.float64)
    return float(np.linalg.norm(rotation.T.dot(rotation) - ident))


def ratio_matches(matcher, des_prev, des_curr, ratio):
    raw_matches = matcher.knnMatch(des_prev, des_curr, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < ratio * second.distance:
            good.append(first)
    return raw_matches, good


def match_descriptors(des_prev, des_curr, args):
    if args.matcher == "crosscheck":
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des_prev, des_curr)
        matches = sorted(matches, key=lambda item: item.distance)
        return matches, matches

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches, good = ratio_matches(matcher, des_prev, des_curr, args.ratio)
    if args.matcher != "mutual_ratio":
        return raw_matches, good

    reverse_raw, reverse_good = ratio_matches(matcher, des_curr, des_prev, args.ratio)
    reverse_pairs = {(m.queryIdx, m.trainIdx) for m in reverse_good}
    mutual = [m for m in good if (m.trainIdx, m.queryIdx) in reverse_pairs]
    return raw_matches + reverse_raw, mutual


def filter_matches_by_displacement(kp_prev, kp_curr, matches, mad_scale, min_keep):
    if mad_scale <= 0 or len(matches) < min_keep:
        return matches, 0
    deltas = np.asarray([
        np.asarray(kp_curr[m.trainIdx].pt) - np.asarray(kp_prev[m.queryIdx].pt)
        for m in matches
    ], dtype=np.float64)
    median_delta = np.median(deltas, axis=0)
    residual = np.linalg.norm(deltas - median_delta, axis=1)
    med_res = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med_res)))
    threshold = med_res + mad_scale * max(mad, 1e-6)
    keep_mask = residual <= threshold
    filtered = [m for m, keep in zip(matches, keep_mask) if keep]
    if len(filtered) < min_keep:
        return matches, 0
    return filtered, len(matches) - len(filtered)


def grid_coverage(points, image_shape, grid_rows, grid_cols):
    if len(points) == 0 or grid_rows <= 0 or grid_cols <= 0:
        return 0.0
    height, width = image_shape[:2]
    occupied = set()
    for x, y in points:
        col = int(np.clip(np.floor(x / max(float(width), 1.0) * grid_cols), 0, grid_cols - 1))
        row = int(np.clip(np.floor(y / max(float(height), 1.0) * grid_rows), 0, grid_rows - 1))
        occupied.add((row, col))
    return float(len(occupied)) / float(grid_rows * grid_cols)


def grid_entropy(points, image_shape, grid_rows, grid_cols):
    if len(points) == 0 or grid_rows <= 0 or grid_cols <= 0:
        return 0.0
    height, width = image_shape[:2]
    hist = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    for x, y in points:
        col = int(np.clip(np.floor(x / max(float(width), 1.0) * grid_cols), 0, grid_cols - 1))
        row = int(np.clip(np.floor(y / max(float(height), 1.0) * grid_rows), 0, grid_rows - 1))
        hist[row, col] += 1.0
    probs = hist.reshape(-1)
    probs = probs[probs > 0.0] / float(max(probs.sum(), 1.0))
    if probs.size <= 1:
        return 0.0
    entropy = -float(np.sum(probs * np.log(probs)))
    return entropy / float(np.log(grid_rows * grid_cols))


def points_in_boxes(points, boxes, image_shape, dilation_ratio):
    if len(points) == 0 or not boxes:
        return np.zeros((len(points),), dtype=bool)
    height, width = image_shape[:2]
    inside = np.zeros((len(points),), dtype=bool)
    for x, y, w, h in boxes:
        x1, y1, x2, y2 = dilated_box_xyxy(x, y, w, h, width, height, dilation_ratio)
        if x2 <= x1 or y2 <= y1:
            continue
        xs = points[:, 0]
        ys = points[:, 1]
        inside |= (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
    return inside


def foreground_overlap_stats(pts_prev, pts_curr, prev_shape, curr_shape, prev_boxes, curr_boxes, dilation_ratio):
    if len(pts_prev) == 0:
        return {
            "dynamic_overlap_prev": 0.0,
            "dynamic_overlap_curr": 0.0,
            "dynamic_overlap_either": 0.0,
        }
    prev_inside = points_in_boxes(pts_prev, prev_boxes or [], prev_shape, dilation_ratio)
    curr_inside = points_in_boxes(pts_curr, curr_boxes or [], curr_shape, dilation_ratio)
    either = prev_inside | curr_inside
    denom = float(max(len(pts_prev), 1))
    return {
        "dynamic_overlap_prev": float(prev_inside.sum()) / denom,
        "dynamic_overlap_curr": float(curr_inside.sum()) / denom,
        "dynamic_overlap_either": float(either.sum()) / denom,
    }


def displacement_stats(kp_prev, kp_curr, matches):
    if len(matches) == 0:
        return {
            "median_dx": 0.0,
            "median_dy": 0.0,
            "median_displacement": 0.0,
            "mad_displacement_residual": 0.0,
            "p90_displacement_residual": 0.0,
        }
    deltas = np.asarray([
        np.asarray(kp_curr[m.trainIdx].pt) - np.asarray(kp_prev[m.queryIdx].pt)
        for m in matches
    ], dtype=np.float64)
    median_delta = np.median(deltas, axis=0)
    residual = np.linalg.norm(deltas - median_delta, axis=1)
    med_res = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med_res)))
    return {
        "median_dx": float(median_delta[0]),
        "median_dy": float(median_delta[1]),
        "median_displacement": float(np.linalg.norm(median_delta)),
        "mad_displacement_residual": mad,
        "p90_displacement_residual": float(np.percentile(residual, 90)),
    }


def estimate_pair(prev_path, curr_path, k, args, prev_boxes=None, curr_boxes=None,
                  diag_prev_boxes=None, diag_curr_boxes=None):
    prev = cv2.imread(str(prev_path), cv2.IMREAD_GRAYSCALE)
    curr = cv2.imread(str(curr_path), cv2.IMREAD_GRAYSCALE)
    if prev is None or curr is None:
        return None, {
            "success": False,
            "failure_reason": "image_read_failed",
        }

    prev = preprocess(prev, args.clahe)
    curr = preprocess(curr, args.clahe)
    diag_prev_boxes = prev_boxes if diag_prev_boxes is None else diag_prev_boxes
    diag_curr_boxes = curr_boxes if diag_curr_boxes is None else diag_curr_boxes
    prev_mask = build_feature_mask(prev.shape, prev_boxes or [], args.mask_dilation) if prev_boxes else None
    curr_mask = build_feature_mask(curr.shape, curr_boxes or [], args.mask_dilation) if curr_boxes else None
    if args.mask_border_ratio > 0:
        if prev_mask is None:
            prev_mask = np.full(prev.shape, 255, dtype=np.uint8)
        if curr_mask is None:
            curr_mask = np.full(curr.shape, 255, dtype=np.uint8)
        prev_mask = suppress_mask_borders(prev_mask, args.mask_border_ratio)
        curr_mask = suppress_mask_borders(curr_mask, args.mask_border_ratio)

    orb = cv2.ORB_create(
        nfeatures=args.nfeatures,
        scaleFactor=args.scale_factor,
        nlevels=args.nlevels,
        fastThreshold=args.fast_threshold,
    )
    kp_prev, des_prev = orb.detectAndCompute(prev, prev_mask)
    kp_curr, des_curr = orb.detectAndCompute(curr, curr_mask)
    n_kp_prev = len(kp_prev) if kp_prev is not None else 0
    n_kp_curr = len(kp_curr) if kp_curr is not None else 0

    base = {
        "n_keypoints_prev": n_kp_prev,
        "n_keypoints_curr": n_kp_curr,
        "n_matches": 0,
        "n_good_matches": 0,
        "n_inliers": 0,
        "det_R": None,
        "orthogonality_error_R": None,
        "raw_translation_norm": None,
        "used_translation_norm": None,
        "translation_normalized": args.translation_norm > 0,
        "matcher": args.matcher,
        "foreground_masked": bool(prev_boxes or curr_boxes),
        "diagnostic_foreground_available": bool(diag_prev_boxes or diag_curr_boxes),
        "mask_area_ratio_prev": mask_area_ratio(prev.shape, diag_prev_boxes or [], args.mask_dilation),
        "mask_area_ratio_curr": mask_area_ratio(curr.shape, diag_curr_boxes or [], args.mask_dilation),
        "mask_border_ratio": args.mask_border_ratio,
        "n_displacement_filtered": 0,
        "grid_coverage_prev": 0.0,
        "grid_coverage_curr": 0.0,
        "grid_entropy_prev": 0.0,
        "grid_entropy_curr": 0.0,
        "inlier_grid_coverage_prev": 0.0,
        "inlier_grid_coverage_curr": 0.0,
        "inlier_grid_entropy_prev": 0.0,
        "inlier_grid_entropy_curr": 0.0,
        "dynamic_overlap_prev": 0.0,
        "dynamic_overlap_curr": 0.0,
        "dynamic_overlap_either": 0.0,
        "inlier_dynamic_overlap_prev": 0.0,
        "inlier_dynamic_overlap_curr": 0.0,
        "inlier_dynamic_overlap_either": 0.0,
    }

    if des_prev is None or des_curr is None or n_kp_prev < args.min_keypoints or n_kp_curr < args.min_keypoints:
        base.update({"success": False, "failure_reason": "not_enough_keypoints"})
        return None, base

    raw_matches, good = match_descriptors(des_prev, des_curr, args)
    good, n_displacement_filtered = filter_matches_by_displacement(
        kp_prev,
        kp_curr,
        good,
        args.displacement_mad_scale,
        args.min_good_matches,
    )

    base["n_matches"] = len(raw_matches)
    base["n_good_matches"] = len(good)
    base["n_displacement_filtered"] = n_displacement_filtered
    base["displacement_filtered_ratio"] = (
        float(n_displacement_filtered) / float(max(len(good) + n_displacement_filtered, 1))
    )
    base.update(displacement_stats(kp_prev, kp_curr, good))
    if len(good) < args.min_good_matches:
        base.update({"success": False, "failure_reason": "not_enough_good_matches"})
        return None, base

    pts_prev = np.asarray([kp_prev[m.queryIdx].pt for m in good], dtype=np.float64)
    pts_curr = np.asarray([kp_curr[m.trainIdx].pt for m in good], dtype=np.float64)
    base["grid_coverage_prev"] = grid_coverage(pts_prev, prev.shape, args.grid_rows, args.grid_cols)
    base["grid_coverage_curr"] = grid_coverage(pts_curr, curr.shape, args.grid_rows, args.grid_cols)
    base["grid_entropy_prev"] = grid_entropy(pts_prev, prev.shape, args.grid_rows, args.grid_cols)
    base["grid_entropy_curr"] = grid_entropy(pts_curr, curr.shape, args.grid_rows, args.grid_cols)
    base.update(foreground_overlap_stats(
        pts_prev, pts_curr, prev.shape, curr.shape, diag_prev_boxes, diag_curr_boxes, args.mask_dilation
    ))

    essential, mask = cv2.findEssentialMat(
        pts_prev,
        pts_curr,
        cameraMatrix=k,
        method=cv2.RANSAC,
        prob=args.ransac_prob,
        threshold=args.ransac_threshold,
    )
    if essential is None:
        base.update({"success": False, "failure_reason": "essential_failed"})
        return None, base

    if essential.ndim == 2 and essential.shape[0] > 3:
        essential = essential[:3, :]

    try:
        n_inliers, rotation, translation, pose_mask = cv2.recoverPose(
            essential,
            pts_prev,
            pts_curr,
            cameraMatrix=k,
            mask=mask,
        )
    except cv2.error:
        base.update({"success": False, "failure_reason": "recover_pose_failed"})
        return None, base

    base["n_inliers"] = int(n_inliers)
    inlier_ratio = float(n_inliers) / float(max(len(good), 1))
    base["inlier_ratio"] = inlier_ratio
    inlier_mask = np.asarray(pose_mask).reshape(-1) > 0 if pose_mask is not None else np.zeros((len(good),), dtype=bool)
    if inlier_mask.size == len(good):
        inlier_pts_prev = pts_prev[inlier_mask]
        inlier_pts_curr = pts_curr[inlier_mask]
        base["inlier_grid_coverage_prev"] = grid_coverage(inlier_pts_prev, prev.shape, args.grid_rows, args.grid_cols)
        base["inlier_grid_coverage_curr"] = grid_coverage(inlier_pts_curr, curr.shape, args.grid_rows, args.grid_cols)
        base["inlier_grid_entropy_prev"] = grid_entropy(inlier_pts_prev, prev.shape, args.grid_rows, args.grid_cols)
        base["inlier_grid_entropy_curr"] = grid_entropy(inlier_pts_curr, curr.shape, args.grid_rows, args.grid_cols)
        inlier_overlap = foreground_overlap_stats(
            inlier_pts_prev, inlier_pts_curr, prev.shape, curr.shape,
            diag_prev_boxes, diag_curr_boxes, args.mask_dilation
        )
        base.update({
            "inlier_dynamic_overlap_prev": inlier_overlap["dynamic_overlap_prev"],
            "inlier_dynamic_overlap_curr": inlier_overlap["dynamic_overlap_curr"],
            "inlier_dynamic_overlap_either": inlier_overlap["dynamic_overlap_either"],
        })
    if n_inliers < args.min_inliers:
        base.update({"success": False, "failure_reason": "not_enough_pose_inliers"})
        return None, base
    if inlier_ratio < args.min_inlier_ratio:
        base.update({"success": False, "failure_reason": "low_pose_inlier_ratio"})
        return None, base
    if min(base["grid_coverage_prev"], base["grid_coverage_curr"]) < args.min_grid_coverage:
        base.update({"success": False, "failure_reason": "low_grid_coverage"})
        return None, base

    det_r = float(np.linalg.det(rotation))
    ortho_err = rotation_orthogonality_error(rotation)
    if not np.isfinite(det_r) or abs(det_r - 1.0) > args.max_det_error or ortho_err > args.max_ortho_error:
        base.update({
            "success": False,
            "failure_reason": "invalid_rotation",
            "det_R": det_r,
            "orthogonality_error_R": ortho_err,
        })
        return None, base

    t = translation.reshape(3).astype(np.float64)
    raw_norm = float(np.linalg.norm(t))
    if raw_norm <= 1e-12 or not np.isfinite(raw_norm):
        base.update({"success": False, "failure_reason": "invalid_translation_norm"})
        return None, base

    if args.translation_norm > 0:
        t = t / raw_norm * args.translation_norm
    used_norm = float(np.linalg.norm(t))

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = t

    base.update({
        "success": True,
        "failure_reason": None,
        "det_R": det_r,
        "orthogonality_error_R": ortho_err,
        "raw_translation_norm": raw_norm,
        "used_translation_norm": used_norm,
        "inlier_ratio": inlier_ratio,
    })
    return pose, base


def summarize(pair_records):
    total = len(pair_records)
    successes = [p for p in pair_records if p["success"]]
    inliers = [p["n_inliers"] for p in successes]
    ratios = [p.get("inlier_ratio", 0.0) for p in successes]
    dynamic = [p.get("dynamic_overlap_either", 0.0) for p in pair_records]
    inlier_dynamic = [p.get("inlier_dynamic_overlap_either", 0.0) for p in successes]
    grid = [min(p.get("grid_coverage_prev", 0.0), p.get("grid_coverage_curr", 0.0)) for p in pair_records]
    inlier_grid = [
        min(p.get("inlier_grid_coverage_prev", 0.0), p.get("inlier_grid_coverage_curr", 0.0))
        for p in successes
    ]
    residual = [p.get("p90_displacement_residual", 0.0) for p in pair_records if p.get("n_good_matches", 0) > 0]
    failures = {}
    for pair in pair_records:
        if not pair["success"]:
            reason = pair.get("failure_reason") or "unknown"
            failures[reason] = failures.get(reason, 0) + 1
    return {
        "total_pairs": total,
        "success_pairs": len(successes),
        "success_rate": float(len(successes)) / float(max(total, 1)),
        "median_inliers": float(np.median(inliers)) if inliers else 0.0,
        "median_inlier_ratio": float(np.median(ratios)) if ratios else 0.0,
        "median_dynamic_overlap_either": float(np.median(dynamic)) if dynamic else 0.0,
        "median_inlier_dynamic_overlap_either": float(np.median(inlier_dynamic)) if inlier_dynamic else 0.0,
        "median_grid_coverage": float(np.median(grid)) if grid else 0.0,
        "median_inlier_grid_coverage": float(np.median(inlier_grid)) if inlier_grid else 0.0,
        "median_p90_displacement_residual": float(np.median(residual)) if residual else 0.0,
        "failure_reasons": failures,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate OpenCV monocular relative pose cache for Geo-AMOT")
    parser.add_argument("--seq", default="uav0000297_00000_v")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--nfeatures", type=int, default=8000)
    parser.add_argument("--scale-factor", type=float, default=1.2)
    parser.add_argument("--nlevels", type=int, default=8)
    parser.add_argument("--fast-threshold", type=int, default=5)
    parser.add_argument("--matcher", choices=["ratio", "mutual_ratio", "crosscheck"], default="ratio")
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--ransac-threshold", type=float, default=1.5)
    parser.add_argument("--ransac-prob", type=float, default=0.999)
    parser.add_argument("--min-keypoints", type=int, default=32)
    parser.add_argument("--min-good-matches", type=int, default=24)
    parser.add_argument("--min-inliers", type=int, default=12)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.0)
    parser.add_argument("--translation-norm", type=float, default=0.05,
                        help="normalize recoverPose unit translation to this norm; <=0 keeps raw unit norm")
    parser.add_argument("--max-det-error", type=float, default=0.05)
    parser.add_argument("--max-ortho-error", type=float, default=1e-3)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--mask-results", default="",
                        help="optional AMOT result/detection file used to mask dynamic foreground before ORB")
    parser.add_argument("--diagnostic-mask-results", default="",
                        help="optional result/detection file used only for foreground-overlap diagnostics")
    parser.add_argument("--mask-score-thresh", type=float, default=0.2)
    parser.add_argument("--mask-categories", default="",
                        help="comma-separated category ids to mask; empty masks all result boxes")
    parser.add_argument("--mask-dilation", type=float, default=0.15)
    parser.add_argument("--mask-border-ratio", type=float, default=0.0,
                        help="suppress this image border ratio from feature masks; 0 disables")
    parser.add_argument("--displacement-mad-scale", type=float, default=0.0,
                        help="filter descriptor matches by robust displacement consistency; 0 disables")
    parser.add_argument("--grid-rows", type=int, default=4)
    parser.add_argument("--grid-cols", type=int, default=4)
    parser.add_argument("--min-grid-coverage", type=float, default=0.0,
                        help="minimum occupied grid-cell ratio for accepted pose; 0 disables")
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    seq_dir = PROJECT_ROOT / "data/VisDrone2019/test_dev/sequences" / args.seq
    frame_paths = sorted(seq_dir.glob("*.jpg"))[:args.frames]
    if len(frame_paths) < 2:
        raise RuntimeError("Need at least two frames in {}".format(seq_dir))

    k, k_source = load_k(cache_root, args.seq)
    mask_source = args.mask_results or args.diagnostic_mask_results
    mask_boxes = load_mask_results(mask_source, args.frames, args.mask_score_thresh, args.mask_categories)
    feature_mask_boxes = mask_boxes if args.mask_results else {}
    pose_dir = cache_root / args.seq / "pose"
    pose_dir.mkdir(parents=True, exist_ok=True)
    for stale_pose in pose_dir.glob("rel_*.txt"):
        stale_pose.unlink()

    pair_records = []
    for idx in range(1, len(frame_paths)):
        prev_id = idx
        curr_id = idx + 1
        rel_name = "rel_{}_{}.txt".format(frame_key(prev_id), frame_key(curr_id))
        pose, record = estimate_pair(
            frame_paths[idx - 1],
            frame_paths[idx],
            k,
            args,
            prev_boxes=feature_mask_boxes.get(prev_id),
            curr_boxes=feature_mask_boxes.get(curr_id),
            diag_prev_boxes=mask_boxes.get(prev_id),
            diag_curr_boxes=mask_boxes.get(curr_id),
        )
        record.update({
            "prev_frame": frame_key(prev_id),
            "curr_frame": frame_key(curr_id),
            "file": rel_name if pose is not None else None,
            "n_mask_boxes_prev": len(mask_boxes.get(prev_id, [])),
            "n_mask_boxes_curr": len(mask_boxes.get(curr_id, [])),
        })
        if pose is not None:
            np.savetxt(pose_dir / rel_name, pose, fmt="%.10f")
        pair_records.append(record)
        print("{} success={} inliers={} good={} reason={}".format(
            rel_name,
            record["success"],
            record.get("n_inliers", 0),
            record.get("n_good_matches", 0),
            record.get("failure_reason"),
        ))

    metadata = {
        "sequence": args.seq,
        "method": "OpenCV ORB + BFMatcher + EssentialMat RANSAC + recoverPose",
        "pose_convention": "T_prev_to_curr, X_curr = T_prev_to_curr @ X_prev",
        "K_source": k_source,
        "K": k.tolist(),
        "translation_scale_note": (
            "recoverPose translation is monocular up-to-scale. "
            "This probe normalizes t to --translation-norm and is not metric-accurate."
        ),
        "parameters": vars(args),
        "summary": summarize(pair_records),
        "pairs": pair_records,
    }
    metadata_path = pose_dir / "pose_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("pose_dir={}".format(pose_dir))
    print("metadata={}".format(metadata_path))
    print("summary={}".format(json.dumps(metadata["summary"], sort_keys=True)))


if __name__ == "__main__":
    main()
