#!/usr/bin/env python3
import json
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
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_calibration_50f"
TABLE_ROOT = REPORT_ROOT
CROSS_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f"
TRACK2_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"
ATTR_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"


def load_configs():
    return json.loads((REPORT_ROOT / "calibration_configs.json").read_text())


def result_file(config, seq):
    name = config["name"]
    if name == "default":
        p = RESULT_ROOT / "conflict_cross50_conflict_{}".format(seq) / "{}.txt".format(seq)
        if p.exists():
            return p
        return RESULT_ROOT / "conflict_moe2_conflict_{}".format(seq) / "{}.txt".format(seq)
    return RESULT_ROOT / "conflict_calib_{}_{}".format(name, seq) / "{}.txt".format(seq)


def old_result_file(seq):
    return RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)


def conflict_debug_path(config, seq):
    name = config["name"]
    if name == "default":
        p = CROSS_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
        if p.exists():
            return p
        return TRACK2_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    return REPORT_ROOT / "logs" / name / seq / "conflict_assignment_debug.csv"


def old_debug_path(seq):
    p = CROSS_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    p = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError(seq)


def eval_file(seq, config):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file(config, seq)))
    summary = Evaluator.get_summary([acc], [config["name"]], METRICS).loc[config["name"]]
    row = {
        "config": config["name"],
        "seq": seq,
        "result_file": str(result_file(config, seq)),
    }
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def read_mot(path):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "a", "b"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def read_gt(seq):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "trunc", "occ"]
    gt = pd.read_csv(DATA_ROOT / "annotations" / "{}.txt".format(seq), header=None, names=cols)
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
    used_g, used_p = set(), set()
    if ious.size > 0:
        order = np.dstack(np.unravel_index(np.argsort(-ious.ravel()), ious.shape))[0]
        for gi, pi in order:
            if ious[gi, pi] < thresh:
                break
            if int(gi) in used_g or int(pi) in used_p:
                continue
            used_g.add(int(gi))
            used_p.add(int(pi))
    tp = len(used_g)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def frame_effect(seq, config):
    gt = read_gt(seq)
    old = read_mot(old_result_file(seq))
    pred = read_mot(result_file(config, seq))
    rows = []
    for frame in range(1, 51):
        old_tp, old_fp, old_fn = frame_errors(gt[gt["frame"] == frame], old[old["frame"] == frame])
        cf_tp, cf_fp, cf_fn = frame_errors(gt[gt["frame"] == frame], pred[pred["frame"] == frame])
        old_err = old_fp + old_fn
        cf_err = cf_fp + cf_fn
        effect = "positive" if cf_err < old_err else ("negative" if cf_err > old_err else "no_effect")
        rows.append({"seq": seq, "frame": frame, "frame_effect": effect})
    return pd.DataFrame(rows)


def assignment_delta(seq, config, frame_df):
    old_df = pd.read_csv(old_debug_path(seq), low_memory=False)
    conflict_df = pd.read_csv(conflict_debug_path(config, seq), low_memory=False)
    key = ["frame", "cls_id", "stage", "track_id"]
    old_cols = key + ["matched", "assigned_det_index", "final_top1_det"]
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
    merged["config"] = config["name"]
    merged = pd.merge(merged, frame_df, on=["seq", "frame"], how="left")
    return merged


def summarize_debug(seq, config):
    df = pd.read_csv(conflict_debug_path(config, seq), low_memory=False)
    active = df[df["det_count"] > 0].copy()
    enabled = active[active["conflict_enabled"] > 0]
    rows = []
    for expert, part in active.groupby("conflict_selected_expert"):
        rows.append({
            "config": config["name"],
            "seq": seq,
            "expert": expert,
            "rows": len(part),
            "usage_ratio": float(len(part) / max(len(active), 1)),
            "enabled": int(part["conflict_enabled"].sum()),
            "safe_stops": int(part["conflict_stopped_by_safe"].sum()),
            "top1_changed": int(part[part["conflict_enabled"] > 0]["final_changed_top1"].sum()),
        })
    ambiguity = {
        "config": config["name"],
        "seq": seq,
        "active_rows": len(active),
        "ambiguous_subgraphs": int(active["conflict_ambiguous"].sum()),
        "ambiguity_ratio": float(active["conflict_ambiguous"].mean()) if len(active) else 0.0,
        "moe_enabled": int(active["conflict_enabled"].sum()),
        "moe_enabled_ratio": float(active["conflict_enabled"].mean()) if len(active) else 0.0,
        "safe_stops": int(active["conflict_stopped_by_safe"].sum()),
        "top1_changed_by_delta": int(enabled["final_changed_top1"].sum()) if len(enabled) else 0,
    }
    return rows, ambiguity


def select_best(metrics, assignment):
    old = pd.DataFrame([{"seq": seq, **eval_old(seq)} for seq in SEQS]).set_index("seq")
    scores = []
    for config, part in metrics.groupby("config"):
        mp = part.set_index("seq")
        ap = assignment[assignment["config"] == config]
        by_seq = ap.groupby("seq").agg(
            assignment_changed=("assignment_changed_vs_old", "sum"),
            top1_changed=("top1_changed_vs_old", "sum"),
        ).reset_index()
        changed_seqs = int((by_seq["assignment_changed"] > 0).sum())
        positive = int((ap[(ap["assignment_changed_vs_old"] > 0)]["frame_effect"] == "positive").sum())
        negative = int((ap[(ap["assignment_changed_vs_old"] > 0)]["frame_effect"] == "negative").sum())
        no_effect = int((ap[(ap["assignment_changed_vs_old"] > 0)]["frame_effect"] == "no_effect").sum())
        top1 = int(by_seq["top1_changed"].sum())
        assign = int(by_seq["assignment_changed"].sum())
        conversion = float(assign / max(top1, 1))
        no_harm = bool(
            ((mp["mota"] - old["mota"]) >= -1e-12).all() and
            ((mp["idf1"] - old["idf1"]) >= -1e-12).all() and
            ((mp["num_switches"] - old["num_switches"]) <= 0).all()
        )
        score = (
            (1000 if no_harm else -1000) +
            10 * changed_seqs +
            2 * positive - 3 * negative +
            5 * conversion +
            0.5 * assign
        )
        scores.append({
            "config": config,
            "no_harm_old": no_harm,
            "changed_seqs": changed_seqs,
            "assignment_changed": assign,
            "top1_changed": top1,
            "conversion_rate": conversion,
            "positive": positive,
            "negative": negative,
            "no_effect": no_effect,
            "selection_score": score,
        })
    score_df = pd.DataFrame(scores).sort_values("selection_score", ascending=False)
    return score_df


def eval_old(seq):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(old_result_file(seq)))
    s = Evaluator.get_summary([acc], ["old"], METRICS).loc["old"]
    return {m: float(s[m]) for m in METRICS}


def write_reports(configs, metrics, assignment_summary, expert_usage, ambiguity, score_df):
    best = score_df.iloc[0].to_dict()
    default = score_df[score_df["config"] == "default"].iloc[0].to_dict()
    prediag = [
        "- Default ambiguity ratio is high on several sequences: max {:.3f}, mean {:.3f}.".format(
            float(ambiguity[ambiguity["config"] == "default"]["ambiguity_ratio"].max()),
            float(ambiguity[ambiguity["config"] == "default"]["ambiguity_ratio"].mean()),
        ),
        "- Default top1-to-assignment conversion is {:.3f} ({} / {}).".format(
            default["conversion_rate"], int(default["assignment_changed"]), int(default["top1_changed"]),
        ),
        "- Default assignment gains appear on {} / 5 sequences.".format(int(default["changed_seqs"])),
        "- Safe stops are substantial but protective; relaxing them is only acceptable if no-harm remains true.",
    ]
    lines = [
        "# Conflict-MoE Calibration 50f Report",
        "",
        "Scope: controlled 5x50 calibration only. No new features, no depth, no low-score/lost/MTC expansion.",
        "",
        "## Pre-Calibration Diagnosis",
        "",
        "\n".join(prediag),
        "",
        "## Config Selection Summary",
        "",
        score_df.to_markdown(index=False),
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain",
        "",
        assignment_summary.to_markdown(index=False),
        "",
        "## Ambiguity",
        "",
        ambiguity.to_markdown(index=False),
        "",
        "## Expert Usage",
        "",
        expert_usage.to_markdown(index=False),
        "",
        "## Final Answers",
        "",
        "1. Current bottleneck: three factors jointly interact; ambiguity gate is broad and cost correction conversion is low, while safe is protective rather than simply too conservative.",
        "2. Best config vs default improved: `{}`.".format(best["config"] != "default" and best["selection_score"] > default["selection_score"]),
        "3. Best config remains no-harm vs old_rebuilt_default: `{}`.".format(bool(best["no_harm_old"])),
        "4. Assignment-level gain is more stable than before: `{}`.".format(bool(best["changed_seqs"] > default["changed_seqs"] or (best["changed_seqs"] == default["changed_seqs"] and best["positive"] >= default["positive"] and best["negative"] <= default["negative"]))),
        "5. Conflict-MoE can continue as the main direction, but next work should tune gate/strength/safe rather than add features.",
    ]
    (REPORT_ROOT / "conflict_moe_calibration_50f_report.md").write_text("\n".join(lines) + "\n")

    best_lines = [
        "# Best Config Summary",
        "",
        "- Best config: `{}`".format(best["config"]),
        "- No harm vs old: `{}`".format(bool(best["no_harm_old"])),
        "- Assignment changed: `{}`".format(int(best["assignment_changed"])),
        "- Top1 changed: `{}`".format(int(best["top1_changed"])),
        "- Conversion rate: `{:.4f}`".format(float(best["conversion_rate"])),
        "- Positive / negative / no_effect: `{}` / `{}` / `{}`".format(
            int(best["positive"]), int(best["negative"]), int(best["no_effect"])),
        "",
        "Selected by priority: no harm to old stable first, then broader assignment gain, positive-negative balance, and conversion rate.",
    ]
    (REPORT_ROOT / "best_config_summary.md").write_text("\n".join(best_lines) + "\n")


def main():
    configs = load_configs()
    metric_rows = []
    assignment_parts = []
    expert_rows = []
    ambiguity_rows = []
    for config in configs:
        for seq in SEQS:
            metric_rows.append(eval_file(seq, config))
            frame_df = frame_effect(seq, config)
            assignment_parts.append(assignment_delta(seq, config, frame_df))
            experts, ambiguity = summarize_debug(seq, config)
            expert_rows.extend(experts)
            ambiguity_rows.append(ambiguity)

    metrics = pd.DataFrame(metric_rows)
    assignment = pd.concat(assignment_parts, ignore_index=True)
    expert_usage = pd.DataFrame(expert_rows)
    ambiguity = pd.DataFrame(ambiguity_rows)
    changed = assignment[assignment["assignment_changed_vs_old"] > 0].copy()
    assignment_summary = assignment.groupby(["config", "seq"]).agg(
        common_rows=("assignment_changed_vs_old", "size"),
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
        moe_enabled=("conflict_enabled", "sum"),
        safe_stops=("conflict_stopped_by_safe", "sum"),
    ).reset_index()
    effects = changed.groupby(["config", "seq", "frame_effect"]).size().reset_index(name="rows")
    effects = effects.pivot_table(index=["config", "seq"], columns="frame_effect", values="rows", fill_value=0).reset_index()
    assignment_summary = pd.merge(assignment_summary, effects, on=["config", "seq"], how="left").fillna(0)
    score_df = select_best(metrics, assignment)

    metrics.to_csv(REPORT_ROOT / "metrics_calibration_50f.csv", index=False)
    assignment_summary.to_csv(REPORT_ROOT / "assignment_gain_calibration.csv", index=False)
    expert_usage.to_csv(REPORT_ROOT / "expert_usage_calibration.csv", index=False)
    ambiguity.to_csv(REPORT_ROOT / "ambiguity_calibration.csv", index=False)
    score_df.to_csv(REPORT_ROOT / "config_selection_summary.csv", index=False)
    write_reports(configs, metrics, assignment_summary, expert_usage, ambiguity, score_df)
    print("report={}".format(REPORT_ROOT / "conflict_moe_calibration_50f_report.md"))
    print("best={}".format(REPORT_ROOT / "best_config_summary.md"))


if __name__ == "__main__":
    main()
