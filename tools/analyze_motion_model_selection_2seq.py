#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT), str(SRC_ROOT), str(SRC_ROOT / "lib")]

from generate_pose_cache_cv2 import (  # noqa: E402
    grid_coverage,
    grid_entropy,
    load_k,
    match_descriptors,
    preprocess,
    rotation_orthogonality_error,
)


SEQS = [
    ("good", "uav0000249_02688_v"),
    ("bad", "uav0000188_00000_v"),
]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
STABLE_CACHE = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default"
REPORT_ROOT = PROJECT_ROOT / "reports/motion_model_selection_2seq"
TABLE_ROOT = REPORT_ROOT / "tables"


def frame_key(frame_id):
    return "{:07d}".format(int(frame_id))


def pct(value):
    return "{:.2f}%".format(100.0 * float(value))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_gray(path, clahe=False):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError("Failed to read image: {}".format(path))
    return preprocess(gray, clahe)


def load_frame_paths(seq, frames):
    seq_dir = DATA_ROOT / "sequences" / seq
    paths = sorted(seq_dir.glob("*.jpg"))[:frames]
    if len(paths) < 2:
        raise RuntimeError("Need at least two frames in {}".format(seq_dir))
    return paths


def detect_and_match(prev, curr, args):
    orb = cv2.ORB_create(
        nfeatures=args.nfeatures,
        scaleFactor=args.scale_factor,
        nlevels=args.nlevels,
        fastThreshold=args.fast_threshold,
    )
    kp_prev, des_prev = orb.detectAndCompute(prev, None)
    kp_curr, des_curr = orb.detectAndCompute(curr, None)
    n_kp_prev = len(kp_prev) if kp_prev is not None else 0
    n_kp_curr = len(kp_curr) if kp_curr is not None else 0
    if des_prev is None or des_curr is None or n_kp_prev < args.min_keypoints or n_kp_curr < args.min_keypoints:
        return n_kp_prev, n_kp_curr, 0, 0, None, None

    matcher_args = SimpleNamespace(matcher="ratio", ratio=args.ratio)
    raw_matches, good = match_descriptors(des_prev, des_curr, matcher_args)
    if len(good) < args.min_matches:
        return n_kp_prev, n_kp_curr, len(raw_matches), len(good), None, None

    pts_prev = np.asarray([kp_prev[m.queryIdx].pt for m in good], dtype=np.float64)
    pts_curr = np.asarray([kp_curr[m.trainIdx].pt for m in good], dtype=np.float64)
    return n_kp_prev, n_kp_curr, len(raw_matches), len(good), pts_prev, pts_curr


def mask_array(mask, length):
    if mask is None:
        return np.zeros((length,), dtype=bool)
    arr = np.asarray(mask).reshape(-1)
    if arr.size != length:
        return np.zeros((length,), dtype=bool)
    return arr > 0


def summarize_residuals(values, inliers):
    if values is None or len(values) == 0:
        return 0.0, 0.0, 0.0
    vals = np.asarray(values, dtype=np.float64)
    if inliers is not None and np.asarray(inliers).size == vals.size and np.any(inliers):
        vals = vals[np.asarray(inliers, dtype=bool)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    return float(np.median(vals)), float(np.percentile(vals, 90)), float(np.mean(vals))


def sampson_residual_pixels(F, pts_prev, pts_curr):
    ones = np.ones((pts_prev.shape[0], 1), dtype=np.float64)
    x1 = np.hstack([pts_prev, ones])
    x2 = np.hstack([pts_curr, ones])
    Fx1 = F.dot(x1.T).T
    Ftx2 = F.T.dot(x2.T).T
    numer = np.sum(x2 * Fx1, axis=1) ** 2
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(numer / np.maximum(denom, 1e-12))


def homography_residual(H, pts_prev, pts_curr):
    projected = cv2.perspectiveTransform(pts_prev.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    return np.linalg.norm(projected - pts_curr, axis=1)


def affine_residual(A, pts_prev, pts_curr):
    projected = pts_prev.dot(A[:, :2].T) + A[:, 2]
    return np.linalg.norm(projected - pts_curr, axis=1)


def coverage_for_mask(pts_prev, mask, image_shape, args):
    if pts_prev is None or len(pts_prev) == 0 or mask is None or not np.any(mask):
        return 0.0, 0.0
    inlier_pts = pts_prev[np.asarray(mask, dtype=bool)]
    return (
        grid_coverage(inlier_pts, image_shape, args.grid_rows, args.grid_cols),
        grid_entropy(inlier_pts, image_shape, args.grid_rows, args.grid_cols),
    )


def quality_score(inlier_ratio, coverage, residual_p90, residual_scale, sane=True):
    if not sane:
        return 0.0
    residual_term = 1.0 / (1.0 + max(float(residual_p90), 0.0) / max(float(residual_scale), 1e-6))
    return float(inlier_ratio) * float(coverage) * residual_term


def estimate_essential(pts_prev, pts_curr, K, image_shape, args):
    n = len(pts_prev)
    empty = {
        "e_success": False,
        "e_failure": "not_enough_matches",
        "e_ransac_inliers": 0,
        "e_pose_inliers": 0,
        "e_ransac_inlier_ratio": 0.0,
        "e_pose_inlier_ratio": 0.0,
        "e_pose_survival_ratio": 0.0,
        "e_spatial_coverage": 0.0,
        "e_spatial_entropy": 0.0,
        "e_residual_median": 0.0,
        "e_residual_p90": 0.0,
        "e_residual_mean": 0.0,
        "e_det_R": 0.0,
        "e_ortho_error_R": 0.0,
        "e_translation_norm": 0.0,
        "e_score": 0.0,
    }
    if n < args.min_matches:
        return empty

    essential, e_mask = cv2.findEssentialMat(
        pts_prev,
        pts_curr,
        cameraMatrix=K,
        method=cv2.RANSAC,
        prob=args.e_prob,
        threshold=args.e_threshold,
    )
    if essential is None:
        out = dict(empty)
        out["e_failure"] = "essential_failed"
        return out
    if essential.ndim == 2 and essential.shape[0] > 3:
        essential = essential[:3, :]

    e_inliers = mask_array(e_mask, n)
    out = dict(empty)
    out.update({
        "e_ransac_inliers": int(e_inliers.sum()),
        "e_ransac_inlier_ratio": float(e_inliers.sum()) / float(max(n, 1)),
    })
    try:
        pose_inliers, R, t, pose_mask = cv2.recoverPose(
            essential,
            pts_prev,
            pts_curr,
            cameraMatrix=K,
            mask=e_mask,
        )
    except cv2.error:
        out["e_failure"] = "recover_pose_failed"
        return out

    pose_inlier_mask = mask_array(pose_mask, n)
    coverage, entropy = coverage_for_mask(pts_prev, pose_inlier_mask, image_shape, args)
    K_inv = np.linalg.inv(K)
    F = K_inv.T.dot(essential).dot(K_inv)
    residuals = sampson_residual_pixels(F, pts_prev, pts_curr)
    med, p90, mean = summarize_residuals(residuals, pose_inlier_mask)
    det_R = float(np.linalg.det(R))
    ortho = rotation_orthogonality_error(R)
    t_norm = float(np.linalg.norm(t.reshape(-1)))
    sane = bool(np.isfinite(det_R) and abs(det_R - 1.0) <= 0.05 and ortho <= 1e-3 and t_norm > 1e-12)
    pose_ratio = float(pose_inliers) / float(max(n, 1))
    out.update({
        "e_success": bool(sane and pose_inliers >= args.e_min_pose_inliers),
        "e_failure": None if sane and pose_inliers >= args.e_min_pose_inliers else "weak_recover_pose",
        "e_pose_inliers": int(pose_inliers),
        "e_pose_inlier_ratio": pose_ratio,
        "e_pose_survival_ratio": float(pose_inliers) / float(max(int(e_inliers.sum()), 1)),
        "e_spatial_coverage": coverage,
        "e_spatial_entropy": entropy,
        "e_residual_median": med,
        "e_residual_p90": p90,
        "e_residual_mean": mean,
        "e_det_R": det_R,
        "e_ortho_error_R": ortho,
        "e_translation_norm": t_norm,
        "e_score": quality_score(pose_ratio, coverage, p90, args.e_threshold, sane=sane),
    })
    return out


def estimate_homography(pts_prev, pts_curr, image_shape, args):
    n = len(pts_prev)
    out = {
        "h_success": False,
        "h_failure": "not_enough_matches",
        "h_inliers": 0,
        "h_inlier_ratio": 0.0,
        "h_spatial_coverage": 0.0,
        "h_spatial_entropy": 0.0,
        "h_residual_median": 0.0,
        "h_residual_p90": 0.0,
        "h_residual_mean": 0.0,
        "h_det": 0.0,
        "h_condition": 0.0,
        "h_score": 0.0,
    }
    if n < args.min_matches:
        return out
    H, h_mask = cv2.findHomography(
        pts_prev,
        pts_curr,
        method=cv2.RANSAC,
        ransacReprojThreshold=args.h_threshold,
        confidence=args.h_confidence,
    )
    if H is None:
        out["h_failure"] = "homography_failed"
        return out
    inliers = mask_array(h_mask, n)
    coverage, entropy = coverage_for_mask(pts_prev, inliers, image_shape, args)
    residuals = homography_residual(H, pts_prev, pts_curr)
    med, p90, mean = summarize_residuals(residuals, inliers)
    det = float(np.linalg.det(H[:2, :2]))
    cond = float(np.linalg.cond(H[:2, :2])) if np.all(np.isfinite(H[:2, :2])) else float("inf")
    sane = bool(np.isfinite(det) and np.isfinite(cond) and abs(det) > 1e-8 and cond < args.max_condition)
    ratio = float(inliers.sum()) / float(max(n, 1))
    out.update({
        "h_success": bool(sane and inliers.sum() >= args.h_min_inliers),
        "h_failure": None if sane and inliers.sum() >= args.h_min_inliers else "weak_homography",
        "h_inliers": int(inliers.sum()),
        "h_inlier_ratio": ratio,
        "h_spatial_coverage": coverage,
        "h_spatial_entropy": entropy,
        "h_residual_median": med,
        "h_residual_p90": p90,
        "h_residual_mean": mean,
        "h_det": det,
        "h_condition": cond,
        "h_score": quality_score(ratio, coverage, p90, args.h_threshold, sane=sane),
    })
    return out


def estimate_affine_from_matches(pts_prev, pts_curr, image_shape, args):
    n = len(pts_prev)
    out = {
        "a_success": False,
        "a_failure": "not_enough_matches",
        "a_inliers": 0,
        "a_inlier_ratio": 0.0,
        "a_spatial_coverage": 0.0,
        "a_spatial_entropy": 0.0,
        "a_residual_median": 0.0,
        "a_residual_p90": 0.0,
        "a_residual_mean": 0.0,
        "a_det": 0.0,
        "a_score": 0.0,
    }
    if n < args.min_matches:
        return out
    A, a_mask = cv2.estimateAffinePartial2D(
        pts_prev,
        pts_curr,
        method=cv2.RANSAC,
        ransacReprojThreshold=args.a_threshold,
        confidence=args.a_confidence,
        maxIters=args.a_max_iters,
    )
    if A is None:
        out["a_failure"] = "affine_failed"
        return out
    inliers = mask_array(a_mask, n)
    coverage, entropy = coverage_for_mask(pts_prev, inliers, image_shape, args)
    residuals = affine_residual(A, pts_prev, pts_curr)
    med, p90, mean = summarize_residuals(residuals, inliers)
    det = float(np.linalg.det(A[:, :2]))
    sane = bool(np.isfinite(det) and 0.25 <= abs(det) <= 4.0)
    ratio = float(inliers.sum()) / float(max(n, 1))
    out.update({
        "a_success": bool(sane and inliers.sum() >= args.a_min_inliers),
        "a_failure": None if sane and inliers.sum() >= args.a_min_inliers else "weak_affine",
        "a_inliers": int(inliers.sum()),
        "a_inlier_ratio": ratio,
        "a_spatial_coverage": coverage,
        "a_spatial_entropy": entropy,
        "a_residual_median": med,
        "a_residual_p90": p90,
        "a_residual_mean": mean,
        "a_det": det,
        "a_score": quality_score(ratio, coverage, p90, args.a_threshold, sane=sane),
    })
    return out


def estimate_lk_gmc(prev, curr, image_shape, args):
    height, width = prev.shape[:2]
    prev_small = prev
    curr_small = curr
    scale = max(1, int(args.gmc_downscale))
    if scale > 1:
        prev_small = cv2.resize(prev, (width // scale, height // scale))
        curr_small = cv2.resize(curr, (width // scale, height // scale))
    keypoints = cv2.goodFeaturesToTrack(
        prev_small,
        mask=None,
        maxCorners=args.gmc_max_corners,
        qualityLevel=args.gmc_quality_level,
        minDistance=args.gmc_min_distance,
        blockSize=3,
        useHarrisDetector=False,
        k=0.04,
    )
    out = {
        "g_success": False,
        "g_failure": "not_enough_lk_points",
        "g_tracked_points": 0,
        "g_inliers": 0,
        "g_inlier_ratio": 0.0,
        "g_spatial_coverage": 0.0,
        "g_spatial_entropy": 0.0,
        "g_residual_median": 0.0,
        "g_residual_p90": 0.0,
        "g_residual_mean": 0.0,
        "g_det": 0.0,
        "g_score": 0.0,
    }
    if keypoints is None or len(keypoints) < args.g_min_inliers:
        return out
    matched, status, err = cv2.calcOpticalFlowPyrLK(prev_small, curr_small, keypoints, None)
    if matched is None or status is None:
        out["g_failure"] = "lk_failed"
        return out
    keep = status.reshape(-1) > 0
    prev_pts = keypoints.reshape(-1, 2)[keep]
    curr_pts = matched.reshape(-1, 2)[keep]
    out["g_tracked_points"] = int(len(prev_pts))
    if len(prev_pts) < args.g_min_inliers:
        return out
    A_small, g_mask = cv2.estimateAffinePartial2D(
        prev_pts,
        curr_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=args.g_threshold / float(scale),
        confidence=args.a_confidence,
        maxIters=args.a_max_iters,
    )
    if A_small is None:
        out["g_failure"] = "gmc_affine_failed"
        return out
    A = A_small.copy()
    A[0, 2] *= scale
    A[1, 2] *= scale
    prev_orig = prev_pts * float(scale)
    curr_orig = curr_pts * float(scale)
    inliers = mask_array(g_mask, len(prev_orig))
    coverage, entropy = coverage_for_mask(prev_orig, inliers, image_shape, args)
    residuals = affine_residual(A, prev_orig, curr_orig)
    med, p90, mean = summarize_residuals(residuals, inliers)
    det = float(np.linalg.det(A[:, :2]))
    sane = bool(np.isfinite(det) and 0.25 <= abs(det) <= 4.0)
    ratio = float(inliers.sum()) / float(max(len(prev_orig), 1))
    out.update({
        "g_success": bool(sane and inliers.sum() >= args.g_min_inliers),
        "g_failure": None if sane and inliers.sum() >= args.g_min_inliers else "weak_lk_gmc",
        "g_inliers": int(inliers.sum()),
        "g_inlier_ratio": ratio,
        "g_spatial_coverage": coverage,
        "g_spatial_entropy": entropy,
        "g_residual_median": med,
        "g_residual_p90": p90,
        "g_residual_mean": mean,
        "g_det": det,
        "g_score": quality_score(ratio, coverage, p90, args.g_threshold, sane=sane),
    })
    return out


def choose_model(row, args):
    e_score = float(row["e_score"])
    h_score = float(row["h_score"])
    a_score = float(row["a_score"])
    g_score = float(row["g_score"])
    two_d_scores = {"homography": h_score, "affine_orb": a_score, "lk_gmc": g_score}
    best_2d = max(two_d_scores, key=two_d_scores.get)
    best_2d_score = two_d_scores[best_2d]
    if (
        row["e_success"]
        and row["e_pose_inliers"] >= args.gate_e_min_inliers
        and row["e_pose_inlier_ratio"] >= args.gate_e_min_ratio
        and row["e_spatial_coverage"] >= args.gate_min_coverage
    ):
        gate = "3d_geo_prior"
    elif (
        best_2d_score > 0.0
        and row["{}_inlier_ratio".format({"homography": "h", "affine_orb": "a", "lk_gmc": "g"}[best_2d])]
        >= args.gate_2d_min_ratio
        and row["{}_spatial_coverage".format({"homography": "h", "affine_orb": "a", "lk_gmc": "g"}[best_2d])]
        >= args.gate_min_coverage
    ):
        gate = "2d_{}".format(best_2d)
    else:
        gate = "kf_fallback"

    all_scores = {
        "essential": e_score,
        "homography": h_score,
        "affine_orb": a_score,
        "lk_gmc": g_score,
    }
    best = max(all_scores, key=all_scores.get)
    return best, best_2d, gate


def analyze_pair(role, seq, prev_id, prev_path, curr_path, K, args):
    prev = read_gray(prev_path, args.clahe)
    curr = read_gray(curr_path, args.clahe)
    n_kp_prev, n_kp_curr, n_raw, n_good, pts_prev, pts_curr = detect_and_match(prev, curr, args)
    row = {
        "seq": seq,
        "role": role,
        "prev_frame": frame_key(prev_id),
        "curr_frame": frame_key(prev_id + 1),
        "n_keypoints_prev": n_kp_prev,
        "n_keypoints_curr": n_kp_curr,
        "n_raw_matches": n_raw,
        "n_good_matches": n_good,
    }
    if pts_prev is None or pts_curr is None:
        row.update(estimate_essential(np.empty((0, 2)), np.empty((0, 2)), K, prev.shape, args))
        row.update(estimate_homography(np.empty((0, 2)), np.empty((0, 2)), prev.shape, args))
        row.update(estimate_affine_from_matches(np.empty((0, 2)), np.empty((0, 2)), prev.shape, args))
    else:
        row.update(estimate_essential(pts_prev, pts_curr, K, prev.shape, args))
        row.update(estimate_homography(pts_prev, pts_curr, prev.shape, args))
        row.update(estimate_affine_from_matches(pts_prev, pts_curr, prev.shape, args))
    row.update(estimate_lk_gmc(prev, curr, prev.shape, args))
    best, best_2d, gate = choose_model(row, args)
    row["best_model"] = best
    row["best_2d_model"] = best_2d
    row["gate_recommendation"] = gate
    row["e_vs_best2d_score_ratio"] = (
        float(row["e_score"]) / max(float(row[{"homography": "h_score", "affine_orb": "a_score", "lk_gmc": "g_score"}[best_2d]]), 1e-12)
    )
    return row


def median(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.median(vals)) if vals else 0.0


def sequence_summary(pair_rows):
    by_seq = defaultdict(list)
    for row in pair_rows:
        by_seq[row["seq"]].append(row)
    summaries = []
    for seq, rows in by_seq.items():
        role = rows[0]["role"]
        best_counts = Counter(row["best_model"] for row in rows)
        gate_counts = Counter(row["gate_recommendation"] for row in rows)
        e_fail = sum(1 for row in rows if not row["e_success"])
        e_weak_but_2d_good = sum(
            1 for row in rows
            if (
                not row["e_success"]
                and max(row["h_score"], row["a_score"], row["g_score"]) > row["e_score"]
                and max(row["h_inlier_ratio"], row["a_inlier_ratio"], row["g_inlier_ratio"]) >= 0.25
            )
        )
        summaries.append({
            "seq": seq,
            "role": role,
            "pairs": len(rows),
            "median_good_matches": median(row["n_good_matches"] for row in rows),
            "median_e_pose_inliers": median(row["e_pose_inliers"] for row in rows),
            "median_e_pose_inlier_ratio": median(row["e_pose_inlier_ratio"] for row in rows),
            "median_e_survival_ratio": median(row["e_pose_survival_ratio"] for row in rows),
            "median_e_coverage": median(row["e_spatial_coverage"] for row in rows),
            "median_e_p90_residual": median(row["e_residual_p90"] for row in rows),
            "median_h_inlier_ratio": median(row["h_inlier_ratio"] for row in rows),
            "median_h_coverage": median(row["h_spatial_coverage"] for row in rows),
            "median_h_p90_residual": median(row["h_residual_p90"] for row in rows),
            "median_a_inlier_ratio": median(row["a_inlier_ratio"] for row in rows),
            "median_a_coverage": median(row["a_spatial_coverage"] for row in rows),
            "median_a_p90_residual": median(row["a_residual_p90"] for row in rows),
            "median_g_inlier_ratio": median(row["g_inlier_ratio"] for row in rows),
            "median_g_coverage": median(row["g_spatial_coverage"] for row in rows),
            "median_g_p90_residual": median(row["g_residual_p90"] for row in rows),
            "e_failure_pairs": e_fail,
            "e_weak_but_2d_good_pairs": e_weak_but_2d_good,
            "best_model_counts": json.dumps(dict(best_counts), sort_keys=True),
            "gate_counts": json.dumps(dict(gate_counts), sort_keys=True),
            "dominant_best_model": best_counts.most_common(1)[0][0] if best_counts else "none",
            "dominant_gate": gate_counts.most_common(1)[0][0] if gate_counts else "none",
        })
    return summaries


def write_report(pair_rows, summaries):
    by_seq = {row["seq"]: row for row in summaries}
    good = by_seq.get("uav0000249_02688_v")
    bad = by_seq.get("uav0000188_00000_v")
    lines = [
        "# 3D/2D Motion Model Selection Diagnostic",
        "",
        "Scope: two representative sequences only. No foreground-mask tuning, no stricter consistency search, no tracker expansion, no training, no depth replacement.",
        "",
        "## Sequence Summary",
        "",
        "| seq | role | good matches | E ratio | E coverage | H ratio | A ratio | LK-GMC ratio | E weak but 2D good | dominant model | gate mix |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summaries:
        lines.append(
            "| {seq} | {role} | {gm:.1f} | {er} | {ec} | {hr} | {ar} | {gr} | {weak}/{pairs} | `{model}` | `{gates}` |".format(
                seq=row["seq"],
                role=row["role"],
                gm=row["median_good_matches"],
                er=pct(row["median_e_pose_inlier_ratio"]),
                ec=pct(row["median_e_coverage"]),
                hr=pct(row["median_h_inlier_ratio"]),
                ar=pct(row["median_a_inlier_ratio"]),
                gr=pct(row["median_g_inlier_ratio"]),
                weak=row["e_weak_but_2d_good_pairs"],
                pairs=row["pairs"],
                model=row["dominant_best_model"],
                gates=row["gate_counts"],
            )
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
    ])
    if good:
        lines.append(
            "- Good sequence `uav0000249_02688_v`: median E pose ratio {}, E coverage {}, dominant best model `{}`. This is compatible with allowing 3D geo prior when E quality is high.".format(
                pct(good["median_e_pose_inlier_ratio"]),
                pct(good["median_e_coverage"]),
                good["dominant_best_model"],
            )
        )
    if bad:
        lines.append(
            "- Bad sequence `uav0000188_00000_v`: median good matches {:.1f}, but median E pose ratio {} and E coverage {}. This supports E-model weakness rather than raw matching shortage.".format(
                bad["median_good_matches"],
                pct(bad["median_e_pose_inlier_ratio"]),
                pct(bad["median_e_coverage"]),
            )
        )
        lines.append(
            "- In bad sequence, E is weak while a 2D model is good on {}/{} frame pairs. That points more to motion-model mismatch / degeneracy for 3D E than to foreground filtering as the main lever.".format(
                bad["e_weak_but_2d_good_pairs"],
                bad["pairs"],
            )
        )

    lines.extend([
        "",
        "## Proposed Model-Selection Gate",
        "",
        "- E high: `e_pose_inliers >= 80`, `e_pose_inlier_ratio >= 0.03`, and `e_spatial_coverage >= 0.25` -> allow 3D geo prior.",
        "- E weak but 2D high: best of Homography / ORB affine / LK-GMC has `inlier_ratio >= 0.25` and `spatial_coverage >= 0.25` -> use 2D prior.",
        "- Both weak: fallback to KF.",
        "- Keep this as a diagnostic policy first; do not wire it into tracker association until the two-sequence evidence is reviewed.",
        "",
        "## Artifacts",
        "",
        "- Pair table: `{}`".format(TABLE_ROOT / "motion_model_pair_diagnostics.csv"),
        "- Sequence summary: `{}`".format(TABLE_ROOT / "motion_model_sequence_summary.csv"),
    ])
    report = REPORT_ROOT / "motion_model_selection_2seq_report.md"
    report.write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Diagnose 3D/2D motion model fit on representative AMOT sequences")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--nfeatures", type=int, default=8000)
    parser.add_argument("--scale-factor", type=float, default=1.2)
    parser.add_argument("--nlevels", type=int, default=8)
    parser.add_argument("--fast-threshold", type=int, default=5)
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--min-keypoints", type=int, default=32)
    parser.add_argument("--min-matches", type=int, default=24)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--grid-rows", type=int, default=4)
    parser.add_argument("--grid-cols", type=int, default=4)
    parser.add_argument("--e-threshold", type=float, default=1.5)
    parser.add_argument("--e-prob", type=float, default=0.999)
    parser.add_argument("--e-min-pose-inliers", type=int, default=12)
    parser.add_argument("--h-threshold", type=float, default=3.0)
    parser.add_argument("--h-confidence", type=float, default=0.995)
    parser.add_argument("--h-min-inliers", type=int, default=24)
    parser.add_argument("--a-threshold", type=float, default=3.0)
    parser.add_argument("--a-confidence", type=float, default=0.995)
    parser.add_argument("--a-max-iters", type=int, default=2000)
    parser.add_argument("--a-min-inliers", type=int, default=24)
    parser.add_argument("--gmc-downscale", type=int, default=2)
    parser.add_argument("--gmc-max-corners", type=int, default=1000)
    parser.add_argument("--gmc-quality-level", type=float, default=0.01)
    parser.add_argument("--gmc-min-distance", type=int, default=1)
    parser.add_argument("--g-threshold", type=float, default=3.0)
    parser.add_argument("--g-min-inliers", type=int, default=24)
    parser.add_argument("--max-condition", type=float, default=1000.0)
    parser.add_argument("--gate-e-min-inliers", type=int, default=80)
    parser.add_argument("--gate-e-min-ratio", type=float, default=0.03)
    parser.add_argument("--gate-2d-min-ratio", type=float, default=0.25)
    parser.add_argument("--gate-min-coverage", type=float, default=0.25)
    args = parser.parse_args()

    pair_rows = []
    for role, seq in SEQS:
        frame_paths = load_frame_paths(seq, args.frames)
        K, _ = load_k(STABLE_CACHE / seq, seq)
        for idx in range(1, len(frame_paths)):
            row = analyze_pair(role, seq, idx, frame_paths[idx - 1], frame_paths[idx], K, args)
            pair_rows.append(row)
            print("{} {}->{} best={} gate={} E={:.3f} H={:.3f} A={:.3f} G={:.3f}".format(
                seq,
                frame_key(idx),
                frame_key(idx + 1),
                row["best_model"],
                row["gate_recommendation"],
                row["e_score"],
                row["h_score"],
                row["a_score"],
                row["g_score"],
            ))

    summaries = sequence_summary(pair_rows)
    write_csv(TABLE_ROOT / "motion_model_pair_diagnostics.csv", pair_rows)
    write_csv(TABLE_ROOT / "motion_model_sequence_summary.csv", summaries)
    (TABLE_ROOT / "motion_model_pair_diagnostics.json").write_text(json.dumps(pair_rows, indent=2) + "\n")
    (TABLE_ROOT / "motion_model_sequence_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    report = write_report(pair_rows, summaries)
    print("report={}".format(report))


if __name__ == "__main__":
    main()
