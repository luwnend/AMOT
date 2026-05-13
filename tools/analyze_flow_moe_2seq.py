#!/usr/bin/env python3
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(SRC_ROOT), str(SRC_ROOT / "lib")]

from lib.tracking_utils.flow_motion_experts import FlowMotionExperts  # noqa: E402
from lib.tracking_utils.flow_motion_experts import transform_tlwh_affine  # noqa: E402
from lib.tracking_utils.flow_motion_experts import transform_tlwh_homography  # noqa: E402
from lib.tracking_utils.flow_router import FlowRouter  # noqa: E402


SEQS = [
    ("good", "uav0000249_02688_v"),
    ("bad", "uav0000188_00000_v"),
]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
REPORT_ROOT = PROJECT_ROOT / "reports/flow_moe_2seq"
TABLE_ROOT = REPORT_ROOT / "tables"


PAIR_FIELDS = [
    "seq", "role", "prev_frame", "curr_frame",
    "selected_expert", "routing_reason", "selected_prior_type", "fallback_flag", "fallback_reason",
    "S_aff", "S_homo", "S_res", "residual_gain", "max_score", "top1_top2_gap",
    "global_top1_top2_gap", "raw_top1", "raw_top2", "route_threshold", "min_top_gap",
    "h_inlier_ratio", "h_spatial_coverage", "h_spatial_entropy", "h_residual_p90",
    "a_inlier_ratio", "a_spatial_coverage", "a_spatial_entropy", "a_residual_p90",
    "g_inlier_ratio", "g_spatial_coverage", "g_spatial_entropy", "g_residual_p90",
    "local_flow_median_magnitude", "direction_consistency", "residual_magnitude",
    "local_spatial_sanity", "foreground_overlap_ratio", "detection_density",
    "object_size_proxy", "track_age_proxy",
    "n_keypoints_prev", "n_keypoints_curr", "n_raw_matches", "n_good_matches",
]

FORCED_FIELDS = [
    "seq", "role", "prev_frame", "curr_frame", "forced_expert", "selected_prior_type",
    "valid_boxes", "sane_ratio", "median_center_shift", "median_area_ratio",
    "median_dx", "median_dy", "representative_reason",
]


def frame_key(frame_id):
    return "{:07d}".format(int(frame_id))


def pct(value):
    return "{:.2f}%".format(100.0 * float(value))


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("failed to read {}".format(path))
    return image


def load_frame_paths(seq, max_frames):
    seq_dir = DATA_ROOT / "sequences" / seq
    paths = sorted(seq_dir.glob("*.jpg"))[:max_frames]
    if len(paths) < 2:
        raise RuntimeError("need at least two frames in {}".format(seq_dir))
    return paths


def load_annotation_boxes(seq, max_frames):
    ann_path = DATA_ROOT / "annotations" / "{}.txt".format(seq)
    by_frame = defaultdict(list)
    if not ann_path.exists():
        return by_frame
    with ann_path.open() as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            if frame_id > max_frames:
                continue
            x, y, w, h = [float(v) for v in parts[2:6]]
            if w > 0 and h > 0:
                by_frame[frame_id].append(np.asarray([x, y, w, h], dtype=float))
    return by_frame


def make_opt(args):
    return SimpleNamespace(
        flow_router_mode="score_top1",
        flow_moe_downscale=args.downscale,
        flow_moe_lk_max_corners=args.lk_max_corners,
        flow_moe_lk_quality_level=args.lk_quality_level,
        flow_moe_lk_min_distance=args.lk_min_distance,
        flow_moe_orb_features=args.orb_features,
        flow_moe_orb_fast_threshold=args.orb_fast_threshold,
        flow_moe_min_points=args.min_points,
        flow_moe_ransac_reproj=args.ransac_reproj,
        flow_moe_residual_radius=args.residual_radius,
        flow_moe_route_threshold=args.route_threshold,
        flow_moe_min_top_gap=args.min_top_gap,
        flow_moe_residual_gain_threshold=args.residual_gain_threshold,
        flow_moe_aff_w_inlier=args.aff_w_inlier,
        flow_moe_aff_w_coverage=args.aff_w_coverage,
        flow_moe_aff_w_residual=args.aff_w_residual,
        flow_moe_homo_w_inlier=args.homo_w_inlier,
        flow_moe_homo_w_coverage=args.homo_w_coverage,
        flow_moe_homo_w_residual=args.homo_w_residual,
        flow_moe_res_w_mag=args.res_w_mag,
        flow_moe_res_w_dir=args.res_w_dir,
        flow_moe_res_w_dynamic=args.res_w_dynamic,
        flow_moe_residual_norm_scale=args.residual_norm_scale,
        flow_moe_local_residual_norm_scale=args.local_residual_norm_scale,
    )


def analyze_pair(seq, role, prev_frame_id, prev_path, curr_path, boxes, experts, router):
    prev = read_image(prev_path)
    curr = read_image(curr_path)
    packet = experts.analyze_pair(prev, curr, boxes=boxes)
    route = router.select(packet["features"])
    scores = route["routing_scores"]
    features = packet["features"]
    row = {
        "seq": seq,
        "role": role,
        "prev_frame": frame_key(prev_frame_id),
        "curr_frame": frame_key(prev_frame_id + 1),
        "selected_expert": route["selected_expert"],
        "routing_reason": route["routing_reason"],
        "selected_prior_type": route["selected_prior_type"],
        "fallback_flag": route["fallback_flag"],
        "fallback_reason": route["fallback_reason"],
        "S_aff": scores["affine_lk_gmc"],
        "S_homo": scores["homography"],
        "S_res": scores["residual_flow"],
        "residual_gain": scores["residual_gain"],
        "max_score": scores["max_score"],
        "top1_top2_gap": scores["top1_top2_gap"],
        "global_top1_top2_gap": scores["global_top1_top2_gap"],
        "raw_top1": scores["raw_top1"],
        "raw_top2": scores["raw_top2"],
        "route_threshold": router.route_threshold,
        "min_top_gap": router.min_top_gap,
    }
    for key in PAIR_FIELDS:
        if key not in row:
            row[key] = features.get(key, 0.0)
    return row


def forced_sanity_rows(seq, role, prev_frame_id, prev_path, curr_path, boxes, experts):
    prev = read_image(prev_path)
    curr = read_image(curr_path)
    packet = experts.analyze_pair(prev, curr, boxes=boxes)
    rows = []
    for expert in ("affine_lk_gmc", "homography", "residual_flow", "kf"):
        rows.append(forced_prior_summary(seq, role, prev_frame_id, boxes, packet, experts, curr.shape, expert))
    return rows


def forced_prior_summary(seq, role, prev_frame_id, boxes, packet, experts, image_shape, expert):
    shifts = []
    area_ratios = []
    dxs = []
    dys = []
    sane = 0
    valid = 0
    A = packet.get("affine")
    H = packet.get("homography")
    for box in boxes:
        prior = prior_for_box(box, packet, experts, image_shape, expert)
        if prior is None:
            continue
        valid += 1
        if box_sane(prior, box, image_shape):
            sane += 1
        center_old = np.asarray([box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]], dtype=float)
        center_new = np.asarray([prior[0] + 0.5 * prior[2], prior[1] + 0.5 * prior[3]], dtype=float)
        delta = center_new - center_old
        shifts.append(float(np.linalg.norm(delta)))
        dxs.append(float(delta[0]))
        dys.append(float(delta[1]))
        area_ratios.append(float((prior[2] * prior[3]) / max(float(box[2] * box[3]), 1e-6)))
    return {
        "seq": seq,
        "role": role,
        "prev_frame": frame_key(prev_frame_id),
        "curr_frame": frame_key(prev_frame_id + 1),
        "forced_expert": expert,
        "selected_prior_type": {"affine_lk_gmc": "affine", "homography": "homography", "residual_flow": "residual", "kf": "kf"}[expert],
        "valid_boxes": valid,
        "sane_ratio": float(sane) / float(max(valid, 1)),
        "median_center_shift": median(shifts),
        "median_area_ratio": median(area_ratios),
        "median_dx": median(dxs),
        "median_dy": median(dys),
        "representative_reason": representative_reason(expert, A, H, packet["features"]),
    }


def prior_for_box(box, packet, experts, image_shape, expert):
    if expert == "kf":
        return np.asarray(box, dtype=float).copy()
    if expert == "affine_lk_gmc":
        A = packet.get("affine")
        return transform_tlwh_affine(box, A) if A is not None else None
    if expert == "homography":
        H = packet.get("homography")
        return transform_tlwh_homography(box, H) if H is not None else None
    if expert == "residual_flow":
        A = packet.get("affine")
        if A is None:
            return None
        prior = transform_tlwh_affine(box, A)
        residual = experts.local_residual_for_box(
            box, packet.get("flow_prev"), packet.get("flow_curr"), A, packet.get("homography"), image_shape)
        prior[:2] += np.asarray(residual["median_residual"], dtype=float)
        return prior
    return None


def box_sane(prior, box, image_shape):
    if prior is None or not np.all(np.isfinite(prior)):
        return False
    height, width = image_shape[:2]
    if prior[2] < 1 or prior[3] < 1 or prior[2] > 2.5 * width or prior[3] > 2.5 * height:
        return False
    old_center = box[:2] + box[2:] * 0.5
    new_center = prior[:2] + prior[2:] * 0.5
    return bool(np.linalg.norm(new_center - old_center) <= max(80.0, 2.5 * max(box[2], box[3])))


def representative_reason(expert, A, H, features):
    if expert == "kf":
        return "zero-shift fallback baseline"
    if expert == "affine_lk_gmc":
        return "LK affine available" if A is not None else "LK affine unavailable"
    if expert == "homography":
        return "ORB homography available" if H is not None else "ORB homography unavailable"
    return "affine plus local residual; residual_mag={:.3f}, local_sanity={:.3f}".format(
        float(features.get("residual_magnitude", 0.0)),
        float(features.get("local_spatial_sanity", 0.0)),
    )


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    by_seq = defaultdict(list)
    for row in rows:
        by_seq[row["seq"]].append(row)
    summaries = []
    for seq, seq_rows in by_seq.items():
        counts = Counter(row["selected_expert"] for row in seq_rows)
        n = len(seq_rows)
        summaries.append({
            "seq": seq,
            "role": seq_rows[0]["role"],
            "pairs": n,
            "affine_lk_gmc": counts.get("affine_lk_gmc", 0),
            "homography": counts.get("homography", 0),
            "residual_flow": counts.get("residual_flow", 0),
            "kf": counts.get("kf", 0),
            "fallback_ratio": float(counts.get("kf", 0)) / float(max(n, 1)),
            "median_S_aff": median(row["S_aff"] for row in seq_rows),
            "median_S_homo": median(row["S_homo"] for row in seq_rows),
            "median_S_res": median(row["S_res"] for row in seq_rows),
            "median_residual_gain": median(row["residual_gain"] for row in seq_rows),
            "median_max_score": median(row["max_score"] for row in seq_rows),
            "median_top1_top2_gap": median(row["top1_top2_gap"] for row in seq_rows),
            "min_top1_top2_gap": min(float(row["top1_top2_gap"]) for row in seq_rows),
            "median_g_inlier_ratio": median(row["g_inlier_ratio"] for row in seq_rows),
            "median_h_inlier_ratio": median(row["h_inlier_ratio"] for row in seq_rows),
            "median_residual_mag": median(row["residual_magnitude"] for row in seq_rows),
        })
    return summaries


def score_distribution(rows):
    by_seq = defaultdict(list)
    for row in rows:
        by_seq[row["seq"]].append(row)
    out = []
    for seq, seq_rows in by_seq.items():
        for key in ("S_aff", "S_homo", "S_res", "residual_gain", "max_score", "top1_top2_gap"):
            vals = [float(row[key]) for row in seq_rows]
            out.append({
                "seq": seq,
                "score_name": key,
                "min": float(np.min(vals)),
                "p25": float(np.percentile(vals, 25)),
                "median": float(np.median(vals)),
                "p75": float(np.percentile(vals, 75)),
                "max": float(np.max(vals)),
            })
    return out


def forced_representatives(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[(row["seq"], row["role"], row["forced_expert"])].append(row)
    reps = []
    for (_seq, _role, expert), group in by_key.items():
        usable = [row for row in group if int(row["valid_boxes"]) > 0 and float(row["sane_ratio"]) >= 0.95]
        pool = usable or group
        if expert == "kf":
            best = pool[0]
        else:
            best = sorted(
                pool,
                key=lambda row: (
                    abs(float(row["median_area_ratio"]) - 1.0),
                    -float(row["sane_ratio"]),
                    float(row["median_center_shift"]),
                ),
            )[0]
        reps.append(best)
    return reps


def median(values):
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.median(vals)) if vals else 0.0


def write_report(path, pair_rows, summary_rows, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Flow-MoE-AMOT v1 Two-Sequence Expert Diagnostics",
        "",
        "## Scope",
        "",
        "- Sequences: `uav0000249_02688_v` as good, `uav0000188_00000_v` as bad",
        "- Frames: first {} frames per sequence".format(args.max_frames),
        "- Router: score-based top-1, no learned MoE, no depth, no category experts",
        "- Router v1.5: affine/homography choose global top-1, residual is a local correction gain, KF fallback handles low score or uncertain gap",
        "- Fallback: best global score below `{:.3f}` or global top1-top2 gap below `{:.3f}`".format(
            args.route_threshold, args.min_top_gap),
        "",
        "## Default Weights",
        "",
        "- `S_aff = {:.2f}*g_inlier_ratio + {:.2f}*g_coverage - {:.2f}*g_residual_norm`".format(
            args.aff_w_inlier, args.aff_w_coverage, args.aff_w_residual),
        "- `S_homo = {:.2f}*h_inlier_ratio + {:.2f}*h_coverage - {:.2f}*h_residual_norm`".format(
            args.homo_w_inlier, args.homo_w_coverage, args.homo_w_residual),
        "- `residual_gain = {:.2f}*local_residual_mag + {:.2f}*direction_consistency - {:.2f}*dynamic_penalty`".format(
            args.res_w_mag, args.res_w_dir, args.res_w_dynamic),
        "- residual expert is selected only when `residual_gain >= {:.2f}` after the global expert is reliable".format(
            args.residual_gain_threshold),
        "",
        "## Sequence Summary",
        "",
        "| seq | role | pairs | affine | homography | residual | KF | fallback | median S_aff | median S_homo | median residual_gain | median gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {seq} | {role} | {pairs} | {affine_lk_gmc} | {homography} | {residual_flow} | {kf} | {fallback} | {saff:.3f} | {shomo:.3f} | {rgain:.3f} | {gap:.3f} |".format(
                seq=row["seq"],
                role=row["role"],
                pairs=row["pairs"],
                affine_lk_gmc=row["affine_lk_gmc"],
                homography=row["homography"],
                residual_flow=row["residual_flow"],
                kf=row["kf"],
                fallback=pct(row["fallback_ratio"]),
                saff=row["median_S_aff"],
                shomo=row["median_S_homo"],
                rgain=row["median_residual_gain"],
                gap=row["median_top1_top2_gap"],
            )
        )
    lines.extend([
        "",
        "## Artifacts",
        "",
        "- Pair diagnostics: `reports/flow_moe_2seq/tables/expert_pair_diagnostics.csv`",
        "- Score distribution: `reports/flow_moe_2seq/tables/router_score_distribution.csv`",
        "- Forced expert sanity: `reports/flow_moe_2seq/tables/forced_expert_sanity.csv`",
        "- Forced expert representatives: `reports/flow_moe_2seq/tables/forced_expert_representatives.csv`",
        "- Sequence summary: `reports/flow_moe_2seq/tables/expert_sequence_summary.csv`",
        "",
        "## Initial Read",
        "",
    ])
    for row in summary_rows:
        dominant = max(
            ("affine_lk_gmc", "homography", "residual_flow", "kf"),
            key=lambda key: row[key],
        )
        lines.append("- `{}`: dominant expert `{}`, fallback `{}`.".format(
            row["seq"], dominant, pct(row["fallback_ratio"])))
    lines.extend([
        "",
        "## Why Residual/KF Trigger Or Do Not Trigger",
        "",
        "- Residual is no longer an absolute competitor; it only wins when local residual gain is high after the global model is reliable.",
        "- KF now triggers on low global score or low global expert separation. If KF remains rare, the two selected sequences have stable enough 2D motion estimates under current thresholds.",
        "- Check `router_score_distribution.csv` for max score and gap ranges before moving to tracking.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Flow-MoE-AMOT v1 expert diagnostics on two sequences")
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--downscale", type=int, default=2)
    parser.add_argument("--lk-max-corners", type=int, default=1200)
    parser.add_argument("--lk-quality-level", type=float, default=0.01)
    parser.add_argument("--lk-min-distance", type=float, default=3.0)
    parser.add_argument("--orb-features", type=int, default=1200)
    parser.add_argument("--orb-fast-threshold", type=int, default=12)
    parser.add_argument("--min-points", type=int, default=20)
    parser.add_argument("--ransac-reproj", type=float, default=4.0)
    parser.add_argument("--residual-radius", type=float, default=0.35)
    parser.add_argument("--route-threshold", type=float, default=0.35)
    parser.add_argument("--min-top-gap", type=float, default=0.05)
    parser.add_argument("--residual-gain-threshold", type=float, default=0.12)
    parser.add_argument("--aff-w-inlier", type=float, default=0.55)
    parser.add_argument("--aff-w-coverage", type=float, default=0.35)
    parser.add_argument("--aff-w-residual", type=float, default=0.25)
    parser.add_argument("--homo-w-inlier", type=float, default=0.50)
    parser.add_argument("--homo-w-coverage", type=float, default=0.40)
    parser.add_argument("--homo-w-residual", type=float, default=0.30)
    parser.add_argument("--res-w-mag", type=float, default=0.35)
    parser.add_argument("--res-w-dir", type=float, default=0.45)
    parser.add_argument("--res-w-dynamic", type=float, default=0.30)
    parser.add_argument("--residual-norm-scale", type=float, default=12.0)
    parser.add_argument("--local-residual-norm-scale", type=float, default=10.0)
    args = parser.parse_args()

    opt = make_opt(args)
    experts = FlowMotionExperts(opt)
    router = FlowRouter(opt)
    pair_rows = []
    forced_rows = []
    for role, seq in SEQS:
        frames = load_frame_paths(seq, args.max_frames)
        boxes_by_frame = load_annotation_boxes(seq, args.max_frames)
        for idx in range(len(frames) - 1):
            prev_frame_id = idx + 1
            boxes = boxes_by_frame.get(prev_frame_id, [])
            pair_rows.append(analyze_pair(
                seq, role, prev_frame_id, frames[idx], frames[idx + 1], boxes, experts, router))
            forced_rows.extend(forced_sanity_rows(
                seq, role, prev_frame_id, frames[idx], frames[idx + 1], boxes, experts))

    summary_rows = summarize(pair_rows)
    score_rows = score_distribution(pair_rows)
    write_csv(TABLE_ROOT / "expert_pair_diagnostics.csv", pair_rows, PAIR_FIELDS)
    write_csv(TABLE_ROOT / "expert_sequence_summary.csv", summary_rows, list(summary_rows[0].keys()))
    write_csv(TABLE_ROOT / "router_score_distribution.csv", score_rows, list(score_rows[0].keys()))
    write_csv(TABLE_ROOT / "forced_expert_sanity.csv", forced_rows, FORCED_FIELDS)
    rep_rows = forced_representatives(forced_rows)
    write_csv(TABLE_ROOT / "forced_expert_representatives.csv", rep_rows, FORCED_FIELDS)
    write_report(REPORT_ROOT / "flow_moe_2seq_report.md", pair_rows, summary_rows, args)
    print("wrote {}".format(REPORT_ROOT / "flow_moe_2seq_report.md"))
    print("wrote {}".format(TABLE_ROOT / "expert_pair_diagnostics.csv"))


if __name__ == "__main__":
    main()
