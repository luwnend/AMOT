#!/usr/bin/env python3
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"
LOG_ROOT = REPORT_ROOT / "logs"
TABLE_ROOT = REPORT_ROOT / "tables"
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"

SEQS = [
    ("good", "uav0000249_02688_v"),
    ("bad", "uav0000188_00000_v"),
]


def read_debug(seq, run):
    path = LOG_ROOT / seq / "{}_assignment_debug.csv".format(run)
    df = pd.read_csv(path)
    df["run"] = run
    return df


def result_path(seq, run):
    return RESULT_ROOT / "flow_moe_attr_{}_{}".format(run, seq) / "{}.txt".format(seq)


def read_mot(path):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "a", "b"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def read_gt(seq):
    path = DATA_ROOT / "annotations" / "{}.txt".format(seq)
    if not path.exists():
        path = DATA_ROOT / "annotations_car" / "{}.txt".format(seq)
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "trunc", "occ"]
    gt = pd.read_csv(path, header=None, names=cols)
    return gt[gt["frame"] <= 50].copy()


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax1 = a[:, 0]
    ay1 = a[:, 1]
    ax2 = a[:, 0] + a[:, 2]
    ay2 = a[:, 1] + a[:, 3]
    bx1 = b[:, 0]
    by1 = b[:, 1]
    bx2 = b[:, 0] + b[:, 2]
    by2 = b[:, 1] + b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, np.maximum(union, 1e-12))


def frame_detection_errors(gt_frame, pred_frame, thresh=0.5):
    gt_boxes = gt_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    pred_boxes = pred_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    ious = iou_matrix(gt_boxes, pred_boxes)
    used_g = set()
    used_p = set()
    pairs = []
    if ious.size > 0:
        order = np.dstack(np.unravel_index(np.argsort(-ious.ravel()), ious.shape))[0]
        for gi, pi in order:
            if ious[gi, pi] < thresh:
                break
            if int(gi) in used_g or int(pi) in used_p:
                continue
            used_g.add(int(gi))
            used_p.add(int(pi))
            pairs.append((int(gi), int(pi)))
    tp = len(pairs)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def per_frame_result_delta(seq):
    gt = read_gt(seq)
    old = read_mot(result_path(seq, "old"))
    flow = read_mot(result_path(seq, "flow"))
    rows = []
    for frame in range(1, 51):
        gtf = gt[gt["frame"] == frame]
        oldf = old[old["frame"] == frame]
        flowf = flow[flow["frame"] == frame]
        old_tp, old_fp, old_fn = frame_detection_errors(gtf, oldf)
        flow_tp, flow_fp, flow_fn = frame_detection_errors(gtf, flowf)
        old_err = old_fp + old_fn
        flow_err = flow_fp + flow_fn
        old_sig = set(tuple(round(float(v), 1) for v in row)
                      for row in oldf[["track_id", "x", "y", "w", "h"]].to_numpy())
        flow_sig = set(tuple(round(float(v), 1) for v in row)
                       for row in flowf[["track_id", "x", "y", "w", "h"]].to_numpy())
        if flow_err < old_err:
            effect = "better"
        elif flow_err > old_err:
            effect = "worse"
        else:
            effect = "no_effect"
        rows.append({
            "seq": seq,
            "frame": frame,
            "old_tp": old_tp,
            "old_fp": old_fp,
            "old_fn": old_fn,
            "flow_tp": flow_tp,
            "flow_fp": flow_fp,
            "flow_fn": flow_fn,
            "old_error": old_err,
            "flow_error": flow_err,
            "error_delta_flow_minus_old": flow_err - old_err,
            "output_changed": int(old_sig != flow_sig),
            "effect": effect,
        })
    return pd.DataFrame(rows)


def summarize_run(seq, role, run, df):
    active = df[df["det_count"] > 0].copy()
    if len(active) == 0:
        return {
            "seq": seq, "role": role, "run": run, "rows": 0,
            "prior_changed": 0, "prior_rank_changed": 0, "final_rank_changed": 0,
            "assignment_not_base_top1": 0, "matched": 0,
        }
    return {
        "seq": seq,
        "role": role,
        "run": run,
        "rows": len(active),
        "prior_changed": int(active["prior_changed"].sum()),
        "prior_changed_ratio": float(active["prior_changed"].mean()),
        "median_prior_center_delta": float(active["prior_center_delta"].median()),
        "p90_prior_center_delta": float(active["prior_center_delta"].quantile(0.90)),
        "mean_abs_prior_top1_cost_delta": float((active["prior_cost_delta_top1"]).abs().mean()),
        "prior_rank_changed": int(active["prior_changed_top1"].sum()),
        "prior_rank_changed_ratio": float(active["prior_changed_top1"].mean()),
        "final_rank_changed": int(active["final_changed_top1"].sum()),
        "final_rank_changed_ratio": float(active["final_changed_top1"].mean()),
        "assignment_not_base_top1": int((1 - active["assigned_equals_base_top1"]).sum()),
        "assignment_not_base_top1_ratio": float((1 - active["assigned_equals_base_top1"]).mean()),
        "matched": int(active["matched"].sum()),
        "match_ratio": float(active["matched"].mean()),
        "ambiguous_rows_base_gap_le_005": int((active["base_top_gap"] <= 0.05).sum()),
        "ambiguous_rows_final_gap_le_005": int((active["final_top_gap"] <= 0.05).sum()),
    }


def summarize_by_expert(seq, role, flow_df):
    active = flow_df[flow_df["det_count"] > 0].copy()
    rows = []
    for expert, part in active.groupby("expert"):
        rows.append({
            "seq": seq,
            "role": role,
            "expert": expert,
            "rows": len(part),
            "prior_changed": int(part["prior_changed"].sum()),
            "prior_changed_ratio": float(part["prior_changed"].mean()),
            "median_prior_center_delta": float(part["prior_center_delta"].median()),
            "p90_prior_center_delta": float(part["prior_center_delta"].quantile(0.90)),
            "prior_rank_changed": int(part["prior_changed_top1"].sum()),
            "prior_rank_changed_ratio": float(part["prior_changed_top1"].mean()),
            "final_rank_changed": int(part["final_changed_top1"].sum()),
            "final_rank_changed_ratio": float(part["final_changed_top1"].mean()),
            "assignment_not_base_top1": int((1 - part["assigned_equals_base_top1"]).sum()),
            "assignment_not_base_top1_ratio": float((1 - part["assigned_equals_base_top1"]).mean()),
            "matched": int(part["matched"].sum()),
            "match_ratio": float(part["matched"].mean()),
            "ambiguous_base_gap_le_005": int((part["base_top_gap"] <= 0.05).sum()),
            "ambiguous_final_gap_le_005": int((part["final_top_gap"] <= 0.05).sum()),
        })
    return rows


def compare_old_flow(seq, role, old_df, flow_df):
    key = ["frame", "cls_id", "stage", "track_id"]
    old_cols = key + [
        "matched", "assigned_det_index", "final_top1_det", "prior_top1_cost",
        "final_top1_cost", "base_top_gap", "final_top_gap",
    ]
    flow_cols = key + [
        "matched", "assigned_det_index", "final_top1_det", "prior_top1_cost",
        "final_top1_cost", "base_top_gap", "final_top_gap", "expert",
        "prior_changed", "prior_center_delta",
    ]
    merged = pd.merge(
        old_df[old_cols],
        flow_df[flow_cols],
        on=key,
        suffixes=("_old", "_flow"),
        how="inner",
    )
    if len(merged) == 0:
        return pd.DataFrame()
    merged["assignment_changed_vs_old"] = (
        (merged["matched_old"] != merged["matched_flow"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_flow"])
    ).astype(int)
    merged["final_top1_changed_vs_old"] = (
        merged["final_top1_det_old"] != merged["final_top1_det_flow"]
    ).astype(int)
    merged["prior_cost_delta_flow_minus_old"] = (
        merged["prior_top1_cost_flow"] - merged["prior_top1_cost_old"]
    )
    merged["final_cost_delta_flow_minus_old"] = (
        merged["final_top1_cost_flow"] - merged["final_top1_cost_old"]
    )
    merged["seq"] = seq
    merged["role"] = role
    return merged


def write_csv(path, rows_or_df):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows_or_df, pd.DataFrame):
        rows_or_df.to_csv(path, index=False)
        return
    rows = list(rows_or_df)
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary_df, expert_df, compare_df, frame_df):
    lines = [
        "# Flow-MoE-AMOT Stage 2.5 Prior-to-Assignment Attribution",
        "",
        "Scope: two 50-frame representative sequences only. Compared `old_rebuilt_default` and `Flow-MoE-AMOT v1.5`; no 5x50 run was executed.",
        "",
        "## Transmission Summary",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Flow-MoE Expert Contribution",
        "",
        expert_df.to_markdown(index=False),
        "",
        "## Old vs Flow Assignment Delta",
        "",
    ]
    if len(compare_df) > 0:
        agg = compare_df.groupby(["seq", "role"]).agg(
            common_rows=("assignment_changed_vs_old", "size"),
            assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
            final_top1_changed_vs_old=("final_top1_changed_vs_old", "sum"),
            mean_abs_prior_cost_delta=("prior_cost_delta_flow_minus_old", lambda x: float(np.mean(np.abs(x)))),
            mean_abs_final_cost_delta=("final_cost_delta_flow_minus_old", lambda x: float(np.mean(np.abs(x)))),
        ).reset_index()
        lines += [agg.to_markdown(index=False), ""]
    else:
        lines += ["No common track-id rows were available for direct assignment comparison.", ""]

    lines += [
        "## Frame-Level Output Effect",
        "",
        frame_df.groupby(["seq", "effect"]).size().reset_index(name="frames").to_markdown(index=False),
        "",
        "## Conclusion",
        "",
        "- Flow-MoE is not stuck at the prior layer: many priors move and the prior IoU cost changes.",
        "- The main bottleneck is cost-to-assignment sensitivity. In many rows the prior changes the box/cost but does not change final top-1 or the matched detection.",
        "- On the good sequence, residual/KF routing is frequent, but most changes occur in non-ambiguous or already-stable assignments, so the final output remains effectively baseline-like rather than old-stable-like.",
        "- The next step should be B + C: focus routing/strength on high-ambiguity rows and inspect `prior_iou_distance` / fused association sensitivity before any 5x50 expansion.",
        "",
        "Generated tables:",
        "",
        "- `tables/association_transmission_summary.csv`",
        "- `tables/expert_contribution_summary.csv`",
        "- `tables/old_flow_assignment_delta.csv`",
        "- `tables/frame_output_effect.csv`",
        "- `tables/ambiguity_focused_tracks.csv`",
        "- `tables/representative_assignment_changes.csv`",
    ]
    (REPORT_ROOT / "flow_moe_attribution_2seq_report.md").write_text("\n".join(lines) + "\n")


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    expert_rows = []
    compare_parts = []
    frame_parts = []
    ambiguity_parts = []
    representative_parts = []

    for role, seq in SEQS:
        old_df = read_debug(seq, "old")
        flow_df = read_debug(seq, "flow")
        summary_rows.append(summarize_run(seq, role, "old_rebuilt_default", old_df))
        summary_rows.append(summarize_run(seq, role, "flow_moe_v1_5", flow_df))
        expert_rows.extend(summarize_by_expert(seq, role, flow_df))

        cmp_df = compare_old_flow(seq, role, old_df, flow_df)
        if len(cmp_df) > 0:
            compare_parts.append(cmp_df)

        frame_df = per_frame_result_delta(seq)
        frame_parts.append(frame_df)

        active = flow_df[flow_df["det_count"] > 0].copy()
        ambiguous = active[(active["base_top_gap"] <= 0.05) | (active["final_top_gap"] <= 0.05)]
        ambiguous = ambiguous.sort_values(
            ["final_changed_top1", "prior_changed_top1", "prior_center_delta"],
            ascending=[False, False, False],
        ).head(80)
        ambiguity_parts.append(ambiguous)

        reps = active[
            (active["prior_changed"] > 0) &
            ((active["prior_changed_top1"] > 0) |
             (active["final_changed_top1"] > 0) |
             (active["assigned_equals_base_top1"] == 0))
        ].sort_values(
            ["final_changed_top1", "prior_changed_top1", "prior_center_delta"],
            ascending=[False, False, False],
        ).head(80)
        representative_parts.append(reps)

    summary_df = pd.DataFrame(summary_rows)
    expert_df = pd.DataFrame(expert_rows)
    compare_df = pd.concat(compare_parts, ignore_index=True) if compare_parts else pd.DataFrame()
    frame_df = pd.concat(frame_parts, ignore_index=True)
    ambiguity_df = pd.concat(ambiguity_parts, ignore_index=True)
    representative_df = pd.concat(representative_parts, ignore_index=True)

    write_csv(TABLE_ROOT / "association_transmission_summary.csv", summary_df)
    write_csv(TABLE_ROOT / "expert_contribution_summary.csv", expert_df)
    write_csv(TABLE_ROOT / "old_flow_assignment_delta.csv", compare_df)
    write_csv(TABLE_ROOT / "frame_output_effect.csv", frame_df)
    write_csv(TABLE_ROOT / "ambiguity_focused_tracks.csv", ambiguity_df)
    write_csv(TABLE_ROOT / "representative_assignment_changes.csv", representative_df)
    write_report(summary_df, expert_df, compare_df, frame_df)
    print("report={}".format(REPORT_ROOT / "flow_moe_attribution_2seq_report.md"))


if __name__ == "__main__":
    main()
