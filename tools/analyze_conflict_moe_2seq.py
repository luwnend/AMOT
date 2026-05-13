#!/usr/bin/env python3
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


SEQS = [
    ("good", "uav0000249_02688_v"),
    ("bad", "uav0000188_00000_v"),
]
RUNS = ["baseline", "baseline_gmc", "old_rebuilt_default", "flow_moe_rerank", "conflict_moe"]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
BEHAVIOR_ROOT = PROJECT_ROOT / "reports/conflict_moe_2seq"
TRACKING_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"
BEHAVIOR_TABLES = BEHAVIOR_ROOT / "tables"
TRACKING_TABLES = TRACKING_ROOT
ATTR_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"
RERANK_ROOT = PROJECT_ROOT / "reports/flow_moe_rerank_2seq"


def result_file(seq, run):
    paths = {
        "baseline": RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq),
        "baseline_gmc": RESULT_ROOT / "geo_gmc50_gmc_{}".format(seq) / "{}.txt".format(seq),
        "old_rebuilt_default": RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq),
        "flow_moe_rerank": RESULT_ROOT / "flow_moe_rerank2_rerank_{}".format(seq) / "{}.txt".format(seq),
        "conflict_moe": RESULT_ROOT / "conflict_moe2_conflict_{}".format(seq) / "{}.txt".format(seq),
    }
    return paths[run]


def eval_row(role, seq, run):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file(seq, run)))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {"seq": seq, "role": role, "run": run, "result_file": str(result_file(seq, run))}
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def read_debug(seq, source):
    if source == "conflict":
        path = TRACKING_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    elif source == "old":
        path = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    elif source == "rerank":
        path = RERANK_ROOT / "logs" / seq / "rerank_assignment_debug.csv"
    else:
        raise ValueError(source)
    return pd.read_csv(path)


def read_mot(path):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "a", "b"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def read_gt(seq):
    path = DATA_ROOT / "annotations" / "{}.txt".format(seq)
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "trunc", "occ"]
    gt = pd.read_csv(path, header=None, names=cols)
    return gt[gt["frame"] <= 50].copy()


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def frame_errors(gt_frame, pred_frame, thresh=0.5):
    gt_boxes = gt_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    pred_boxes = pred_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    ious = iou_matrix(gt_boxes, pred_boxes)
    used_gt, used_pred = set(), set()
    if ious.size > 0:
        order = np.dstack(np.unravel_index(np.argsort(-ious.ravel()), ious.shape))[0]
        for gi, pi in order:
            if ious[gi, pi] < thresh:
                break
            if int(gi) in used_gt or int(pi) in used_pred:
                continue
            used_gt.add(int(gi))
            used_pred.add(int(pi))
    tp = len(used_gt)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def frame_effect(seq):
    gt = read_gt(seq)
    old = read_mot(result_file(seq, "old_rebuilt_default"))
    conflict = read_mot(result_file(seq, "conflict_moe"))
    rows = []
    for frame in range(1, 51):
        old_tp, old_fp, old_fn = frame_errors(gt[gt["frame"] == frame], old[old["frame"] == frame])
        cf_tp, cf_fp, cf_fn = frame_errors(gt[gt["frame"] == frame], conflict[conflict["frame"] == frame])
        old_err = old_fp + old_fn
        cf_err = cf_fp + cf_fn
        effect = "better" if cf_err < old_err else ("worse" if cf_err > old_err else "no_effect")
        rows.append({
            "seq": seq,
            "frame": frame,
            "old_error": old_err,
            "conflict_error": cf_err,
            "error_delta_conflict_minus_old": cf_err - old_err,
            "effect": effect,
        })
    return pd.DataFrame(rows)


def behavior_summary(role, seq, df):
    active = df[df["det_count"] > 0].copy()
    enabled = active[active["conflict_enabled"] > 0]
    ambiguous = active[active["conflict_ambiguous"] > 0]
    return {
        "seq": seq,
        "role": role,
        "active_rows": len(active),
        "ambiguous_rows": int(active["conflict_ambiguous"].sum()),
        "ambiguous_ratio": float(active["conflict_ambiguous"].mean()) if len(active) else 0.0,
        "moe_enabled_rows": int(active["conflict_enabled"].sum()),
        "moe_enabled_ratio": float(active["conflict_enabled"].mean()) if len(active) else 0.0,
        "enabled_among_ambiguous_ratio": float(len(enabled) / max(len(ambiguous), 1)),
        "safe_stops": int(active["conflict_stopped_by_safe"].sum()),
        "top1_changed_by_delta": int(enabled["final_changed_top1"].sum()) if len(enabled) else 0,
        "top1_changed_by_delta_ratio": float(enabled["final_changed_top1"].mean()) if len(enabled) else 0.0,
        "median_delta_norm_enabled": float(enabled["conflict_delta_norm"].median()) if len(enabled) else 0.0,
        "median_alpha_enabled": float(enabled["conflict_alpha"].median()) if len(enabled) else 0.0,
    }


def expert_usage(role, seq, df):
    active = df[df["det_count"] > 0].copy()
    rows = []
    for expert, part in active.groupby("conflict_selected_expert"):
        enabled = part[part["conflict_enabled"] > 0]
        rows.append({
            "seq": seq,
            "role": role,
            "expert": expert,
            "rows": len(part),
            "ambiguous": int(part["conflict_ambiguous"].sum()),
            "enabled": int(part["conflict_enabled"].sum()),
            "safe_stops": int(part["conflict_stopped_by_safe"].sum()),
            "top1_changed": int(enabled["final_changed_top1"].sum()) if len(enabled) else 0,
            "top1_changed_ratio": float(enabled["final_changed_top1"].mean()) if len(enabled) else 0.0,
            "matched": int(part["matched"].sum()),
            "match_ratio": float(part["matched"].mean()) if len(part) else 0.0,
            "median_delta_norm": float(enabled["conflict_delta_norm"].median()) if len(enabled) else 0.0,
        })
    return rows


def assignment_delta(role, seq, old_df, conflict_df):
    key = ["frame", "cls_id", "stage", "track_id"]
    old_cols = key + ["matched", "assigned_det_index", "final_top1_det", "final_top1_cost"]
    cf_cols = old_cols + [
        "conflict_selected_expert", "conflict_enabled", "conflict_ambiguous",
        "conflict_stopped_by_safe", "conflict_delta_norm", "final_changed_top1",
    ]
    merged = pd.merge(old_df[old_cols], conflict_df[cf_cols], on=key, suffixes=("_old", "_conflict"))
    merged["assignment_changed_vs_old"] = (
        (merged["matched_old"] != merged["matched_conflict"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_conflict"])
    ).astype(int)
    merged["top1_changed_vs_old"] = (
        merged["final_top1_det_old"] != merged["final_top1_det_conflict"]
    ).astype(int)
    merged["seq"] = seq
    merged["role"] = role
    return merged


def write_reports(metrics, behavior, expert, delta, frames):
    delta_summary = delta.groupby(["seq", "role"]).agg(
        common_rows=("assignment_changed_vs_old", "size"),
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
        moe_enabled=("conflict_enabled", "sum"),
        safe_stops=("conflict_stopped_by_safe", "sum"),
    ).reset_index()
    frame_summary = frames.groupby(["seq", "effect"]).size().reset_index(name="frames")

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    rerank = metrics[metrics["run"] == "flow_moe_rerank"].set_index("seq")
    conflict = metrics[metrics["run"] == "conflict_moe"].set_index("seq")
    good = "uav0000249_02688_v"
    bad = "uav0000188_00000_v"
    assignment_gain = int(delta["assignment_changed_vs_old"].sum()) > 0
    good_not_worse = (
        conflict.loc[good, "mota"] >= old.loc[good, "mota"] - 1e-12 and
        conflict.loc[good, "idf1"] >= old.loc[good, "idf1"] - 1e-12
    )
    bad_not_worse = (
        conflict.loc[bad, "mota"] >= old.loc[bad, "mota"] - 1e-12 and
        conflict.loc[bad, "num_switches"] <= old.loc[bad, "num_switches"]
    )
    closer_than_rerank = (
        conflict["idf1"].mean() >= rerank["idf1"].mean() - 1e-12 and
        conflict["num_switches"].sum() <= rerank["num_switches"].sum()
    )
    ready_5x50 = bool(assignment_gain and good_not_worse and bad_not_worse)

    lines = [
        "# Conflict-Aware Assignment MoE 2-Seq Report",
        "",
        "Scope: two representative sequences, first 50 frames only. No 5x50 run was executed.",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Ambiguity Subgraph Summary",
        "",
        behavior.to_markdown(index=False),
        "",
        "## Expert Usage / Cost Delta",
        "",
        expert.to_markdown(index=False),
        "",
        "## Assignment Change Summary",
        "",
        delta_summary.to_markdown(index=False),
        "",
        "## Frame-Level Effect vs Old Stable",
        "",
        frame_summary.to_markdown(index=False),
        "",
        "## Required Answers",
        "",
        "1. Conflict/assignment-layer MoE produced assignment-level gain: `{}`.".format(bool(assignment_gain)),
        "2. Global / Residual / Safe three experts are enough for current evidence: `{}`.".format(bool(assignment_gain and closer_than_rerank)),
        "3. This line is closer than rerank to an effective main method: `{}`.".format(bool(assignment_gain and closer_than_rerank)),
        "4. Ready to discuss 5x50: `{}`.".format(ready_5x50),
    ]
    (BEHAVIOR_ROOT / "conflict_moe_2seq_report.md").write_text("\n".join(lines) + "\n")

    tlines = [
        "# Conflict-Aware Assignment MoE Tracking 2-Seq",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain Summary",
        "",
        delta_summary.to_markdown(index=False),
        "",
        "## Expert Usage",
        "",
        expert.to_markdown(index=False),
    ]
    (TRACKING_ROOT / "conflict_moe_tracking_2seq_report.md").write_text("\n".join(tlines) + "\n")


def main():
    BEHAVIOR_TABLES.mkdir(parents=True, exist_ok=True)
    TRACKING_TABLES.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    behavior_rows = []
    expert_rows = []
    delta_parts = []
    frame_parts = []
    reps = []

    for role, seq in SEQS:
        for run in RUNS:
            metric_rows.append(eval_row(role, seq, run))
        conflict_df = read_debug(seq, "conflict")
        old_df = read_debug(seq, "old")
        behavior_rows.append(behavior_summary(role, seq, conflict_df))
        expert_rows.extend(expert_usage(role, seq, conflict_df))
        delta = assignment_delta(role, seq, old_df, conflict_df)
        delta_parts.append(delta)
        frame_parts.append(frame_effect(seq))
        active = conflict_df[(conflict_df["det_count"] > 0) & (conflict_df["conflict_ambiguous"] > 0)]
        reps.append(active.sort_values(
            ["conflict_enabled", "final_changed_top1", "conflict_delta_norm", "conflict_ambiguity_score"],
            ascending=[False, False, False, False],
        ).head(80))

    metrics = pd.DataFrame(metric_rows)
    behavior = pd.DataFrame(behavior_rows)
    expert = pd.DataFrame(expert_rows)
    delta = pd.concat(delta_parts, ignore_index=True)
    frames = pd.concat(frame_parts, ignore_index=True)
    representatives = pd.concat(reps, ignore_index=True)
    delta_summary = delta.groupby(["seq", "role"]).agg(
        common_rows=("assignment_changed_vs_old", "size"),
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
        moe_enabled=("conflict_enabled", "sum"),
        safe_stops=("conflict_stopped_by_safe", "sum"),
    ).reset_index()

    behavior.to_csv(BEHAVIOR_TABLES / "ambiguity_subgraph_summary.csv", index=False)
    expert.to_csv(BEHAVIOR_TABLES / "expert_cost_delta.csv", index=False)
    delta_summary.to_csv(BEHAVIOR_TABLES / "assignment_change_summary.csv", index=False)
    representatives.to_csv(BEHAVIOR_TABLES / "representative_conflict_subgraphs.csv", index=False)
    metrics.to_csv(TRACKING_TABLES / "metrics_tracking_2seq.csv", index=False)
    delta_summary.to_csv(TRACKING_TABLES / "assignment_gain_summary.csv", index=False)
    expert.to_csv(TRACKING_TABLES / "expert_usage_2seq.csv", index=False)
    write_reports(metrics, behavior, expert, delta, frames)
    print("report={}".format(BEHAVIOR_ROOT / "conflict_moe_2seq_report.md"))
    print("tracking_report={}".format(TRACKING_ROOT / "conflict_moe_tracking_2seq_report.md"))


if __name__ == "__main__":
    main()
