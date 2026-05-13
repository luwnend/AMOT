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
RUNS = ["baseline", "baseline_gmc", "old_rebuilt_default", "flow_moe_v1_5", "ambiguity_rerank"]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/flow_moe_rerank_2seq"
TABLE_ROOT = REPORT_ROOT / "tables"
ATTR_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"
TRACKING_ROOT = PROJECT_ROOT / "reports/flow_moe_tracking_2seq"


def result_file(seq, run):
    existing = {
        "baseline": RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq),
        "baseline_gmc": RESULT_ROOT / "geo_gmc50_gmc_{}".format(seq) / "{}.txt".format(seq),
        "old_rebuilt_default": RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq),
        "flow_moe_v1_5": RESULT_ROOT / "flow_moe_tracking2_flow_moe_v1_5_{}".format(seq) / "{}.txt".format(seq),
        "ambiguity_rerank": RESULT_ROOT / "flow_moe_rerank2_rerank_{}".format(seq) / "{}.txt".format(seq),
    }
    return existing[run]


def eval_metrics(role, seq, run):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file(seq, run)))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {"seq": seq, "role": role, "run": run, "result_file": str(result_file(seq, run))}
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def read_debug(seq, source):
    if source == "rerank":
        path = REPORT_ROOT / "logs" / seq / "rerank_assignment_debug.csv"
    elif source == "old":
        path = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    elif source == "flow":
        path = ATTR_ROOT / "logs" / seq / "flow_assignment_debug.csv"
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
    rerank = read_mot(result_file(seq, "ambiguity_rerank"))
    rows = []
    for frame in range(1, 51):
        old_tp, old_fp, old_fn = frame_errors(gt[gt["frame"] == frame], old[old["frame"] == frame])
        re_tp, re_fp, re_fn = frame_errors(gt[gt["frame"] == frame], rerank[rerank["frame"] == frame])
        old_err = old_fp + old_fn
        re_err = re_fp + re_fn
        effect = "better" if re_err < old_err else ("worse" if re_err > old_err else "no_effect")
        rows.append({
            "seq": seq,
            "frame": frame,
            "old_error": old_err,
            "rerank_error": re_err,
            "error_delta_rerank_minus_old": re_err - old_err,
            "effect": effect,
        })
    return pd.DataFrame(rows)


def summarize_ambiguity(role, seq, df):
    active = df[df["det_count"] > 0].copy()
    amb = active[active["rerank_ambiguous"] > 0]
    applied = active[active["rerank_applied"] > 0]
    return {
        "seq": seq,
        "role": role,
        "active_rows": len(active),
        "ambiguous_tracks": int(active["rerank_ambiguous"].sum()),
        "ambiguous_ratio": float(active["rerank_ambiguous"].mean()) if len(active) else 0.0,
        "reranked_tracks": int(active["rerank_applied"].sum()),
        "reranked_ratio": float(active["rerank_applied"].mean()) if len(active) else 0.0,
        "reranked_among_ambiguous_ratio": float(len(applied) / max(len(amb), 1)),
        "top1_changed_after_rerank": int(applied["final_changed_top1"].sum()) if len(applied) else 0,
        "top1_changed_after_rerank_ratio": float(applied["final_changed_top1"].mean()) if len(applied) else 0.0,
        "stopped_by_kf": int(active["rerank_stopped_by_kf"].sum()),
        "mean_alpha_applied": float(applied["rerank_alpha"].mean()) if len(applied) else 0.0,
        "median_alpha_applied": float(applied["rerank_alpha"].median()) if len(applied) else 0.0,
    }


def expert_contribution(role, seq, df):
    active = df[df["det_count"] > 0].copy()
    rows = []
    for expert, part in active.groupby("expert"):
        applied = part[part["rerank_applied"] > 0]
        rows.append({
            "seq": seq,
            "role": role,
            "expert": expert,
            "rows": len(part),
            "ambiguous": int(part["rerank_ambiguous"].sum()),
            "reranked": int(part["rerank_applied"].sum()),
            "stopped_by_kf": int(part["rerank_stopped_by_kf"].sum()),
            "top1_changed_after_rerank": int(applied["final_changed_top1"].sum()) if len(applied) else 0,
            "top1_changed_after_rerank_ratio": float(applied["final_changed_top1"].mean()) if len(applied) else 0.0,
            "assignment_not_base_top1": int((1 - part["assigned_equals_base_top1"]).sum()),
            "matched": int(part["matched"].sum()),
            "match_ratio": float(part["matched"].mean()) if len(part) else 0.0,
            "median_alpha": float(applied["rerank_alpha"].median()) if len(applied) else 0.0,
        })
    return rows


def assignment_delta(role, seq, old_df, rerank_df):
    key = ["frame", "cls_id", "stage", "track_id"]
    cols = key + ["matched", "assigned_det_index", "final_top1_det", "final_top1_cost"]
    rcols = cols + ["expert", "rerank_ambiguous", "rerank_applied", "rerank_alpha", "rerank_stopped_by_kf", "final_changed_top1"]
    merged = pd.merge(old_df[cols], rerank_df[rcols], on=key, suffixes=("_old", "_rerank"))
    merged["assignment_changed_vs_old"] = (
        (merged["matched_old"] != merged["matched_rerank"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_rerank"])
    ).astype(int)
    merged["top1_changed_vs_old"] = (merged["final_top1_det_old"] != merged["final_top1_det_rerank"]).astype(int)
    merged["seq"] = seq
    merged["role"] = role
    return merged


def write_report(metrics, amb, expert, delta, frame):
    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    rer = metrics[metrics["run"] == "ambiguity_rerank"].set_index("seq")
    gmc = metrics[metrics["run"] == "baseline_gmc"].set_index("seq")
    flow = metrics[metrics["run"] == "flow_moe_v1_5"].set_index("seq")
    good = "uav0000249_02688_v"
    bad = "uav0000188_00000_v"
    good_not_worse = (
        rer.loc[good, "mota"] >= old.loc[good, "mota"] - 1e-12 and
        rer.loc[good, "idf1"] >= old.loc[good, "idf1"] - 1e-12 and
        rer.loc[good, "num_switches"] <= old.loc[good, "num_switches"]
    )
    bad_stable = (
        rer.loc[bad, "mota"] >= gmc.loc[bad, "mota"] - 1e-12 and
        rer.loc[bad, "num_switches"] <= gmc.loc[bad, "num_switches"]
    )
    assignment_gain = int(delta["assignment_changed_vs_old"].sum()) > 0 and (
        rer["idf1"].mean() >= flow["idf1"].mean() or rer["num_switches"].sum() <= flow["num_switches"].sum()
    )
    stage3_ready = bool(good_not_worse and bad_stable and assignment_gain)

    lines = [
        "# Ambiguity-Aware Flow-MoE Rerank 2-Seq Report",
        "",
        "Scope: only `uav0000249_02688_v` and `uav0000188_00000_v`, first 50 frames. No 5x50 validation was run.",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Ambiguity Track Summary",
        "",
        amb.to_markdown(index=False),
        "",
        "## Expert Rerank Contribution",
        "",
        expert.to_markdown(index=False),
        "",
        "## Assignment Delta Summary",
        "",
        delta.groupby(["seq", "role"]).agg(
            common_rows=("assignment_changed_vs_old", "size"),
            assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
            top1_changed_vs_old=("top1_changed_vs_old", "sum"),
            rerank_applied=("rerank_applied", "sum"),
            stopped_by_kf=("rerank_stopped_by_kf", "sum"),
        ).reset_index().to_markdown(index=False),
        "",
        "## Frame-Level Effect vs Old Stable",
        "",
        frame.groupby(["seq", "effect"]).size().reset_index(name="frames").to_markdown(index=False),
        "",
        "## Required Answers",
        "",
        "1. Rerank transmits prior/cost changes to assignment more selectively than Flow-MoE v1.5: `{}`.".format(bool(assignment_gain)),
        "2. Good sequence is not worse than old stable: `{}`.".format(bool(good_not_worse)),
        "3. Bad sequence is more stable than baseline + 2D GMC: `{}`.".format(bool(bad_stable)),
        "4. Ready for 5x50: `{}`.".format(stage3_ready),
        "",
        "Do not proceed to 5x50 unless the user explicitly asks after reviewing this report.",
    ]
    (REPORT_ROOT / "flow_moe_rerank_2seq_report.md").write_text("\n".join(lines) + "\n")


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    amb_rows = []
    expert_rows = []
    delta_parts = []
    frame_parts = []
    reps = []
    for role, seq in SEQS:
        for run in RUNS:
            metric_rows.append(eval_metrics(role, seq, run))
        rerank_df = read_debug(seq, "rerank")
        old_df = read_debug(seq, "old")
        amb_rows.append(summarize_ambiguity(role, seq, rerank_df))
        expert_rows.extend(expert_contribution(role, seq, rerank_df))
        delta = assignment_delta(role, seq, old_df, rerank_df)
        delta_parts.append(delta)
        frame_parts.append(frame_effect(seq))
        active = rerank_df[(rerank_df["det_count"] > 0) & (rerank_df["rerank_ambiguous"] > 0)].copy()
        reps.append(active.sort_values(
            ["rerank_applied", "final_changed_top1", "rerank_alpha", "rerank_ambiguity_score"],
            ascending=[False, False, False, False],
        ).head(80))

    metrics = pd.DataFrame(metric_rows)
    amb = pd.DataFrame(amb_rows)
    expert = pd.DataFrame(expert_rows)
    delta = pd.concat(delta_parts, ignore_index=True)
    frame = pd.concat(frame_parts, ignore_index=True)
    representative = pd.concat(reps, ignore_index=True)

    metrics.to_csv(TABLE_ROOT / "metrics_rerank_2seq.csv", index=False)
    amb.to_csv(TABLE_ROOT / "ambiguity_track_summary.csv", index=False)
    expert.to_csv(TABLE_ROOT / "expert_rerank_contribution.csv", index=False)
    delta.to_csv(TABLE_ROOT / "rerank_assignment_delta.csv", index=False)
    frame.to_csv(TABLE_ROOT / "frame_effect_vs_old.csv", index=False)
    representative.to_csv(TABLE_ROOT / "representative_ambiguous_tracks.csv", index=False)
    write_report(metrics, amb, expert, delta, frame)
    print("report={}".format(REPORT_ROOT / "flow_moe_rerank_2seq_report.md"))


if __name__ == "__main__":
    main()
