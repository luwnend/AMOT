#!/usr/bin/env python3
import csv
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
import sys

import motmetrics as mm  # noqa: F401
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


SEQS = [
    ("good", "uav0000249_02688_v"),
    ("bad", "uav0000188_00000_v"),
]
RUNS = ["baseline", "baseline_gmc", "old_rebuilt_default", "flow_moe_v1_5"]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/flow_moe_tracking_2seq"
TABLE_ROOT = REPORT_ROOT
LOG_ROOT = REPORT_ROOT / "logs"
METRICS = [
    "mota",
    "idf1",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "precision",
    "recall",
]


def pct(value):
    return "{:.2f}%".format(100.0 * float(value))


def run_cmd(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN {}".format(" ".join(str(item) for item in cmd)))
    completed = subprocess.run(
        [str(item) for item in cmd],
        cwd=str(PROJECT_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(completed.stdout)
    print(completed.stdout[-1600:])
    if completed.returncode != 0:
        raise RuntimeError("command failed: {}".format(" ".join(str(item) for item in cmd)))


def run_trackers():
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for _role, seq in SEQS:
        old_cache = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
        runs = [
            ("baseline", "tools/run_geo_amot_subset.py", []),
            ("baseline_gmc", "tools/run_geo_amot_subset.py", ["--use-gmc"]),
            ("old_rebuilt_default", "tools/run_geo_amot_subset.py", [
                "--use-geo-prior", "--geo-cache-dir", str(old_cache), "--geo-debug",
            ]),
            ("flow_moe_v1_5", "tools/run_flow_moe_amot_subset.py", [
                "--use-flow-moe",
                "--flow-moe-debug",
                "--flow-moe-debug-file", str(LOG_ROOT / seq / "flow_moe_debug.csv"),
            ]),
        ]
        for run, script, extra in runs:
            exp_name = exp_name_for(run, seq)
            cmd = [
                "/home/pc1/anaconda3/bin/conda", "run", "-n", "DAMOT",
                "python", script,
                "--seq", seq,
                "--max-frames", "50",
                "--exp-name", exp_name,
            ] + extra
            if script.endswith("run_geo_amot_subset.py"):
                cmd += ["--log-file", str(LOG_ROOT / seq / "{}_tracker.log".format(run))]
            run_cmd(cmd, LOG_ROOT / seq / "{}_stdout.log".format(run))


def exp_name_for(run, seq):
    return "flow_moe_tracking2_{}_{}".format(run, seq)


def result_file_for(run, seq):
    existing = {
        "baseline": RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq),
        "baseline_gmc": RESULT_ROOT / "geo_gmc50_gmc_{}".format(seq) / "{}.txt".format(seq),
        "old_rebuilt_default": RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq),
    }
    if run in existing and existing[run].exists():
        return existing[run]
    return RESULT_ROOT / exp_name_for(run, seq) / "{}.txt".format(seq)


def metric_row(role, seq, run):
    result_file = result_file_for(run, seq)
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {
        "seq": seq,
        "role": role,
        "run": run,
        "result_file": str(result_file),
    }
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def collect_metrics():
    rows = []
    for role, seq in SEQS:
        for run in RUNS:
            rows.append(metric_row(role, seq, run))
    return rows


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_usage():
    rows = []
    frame_rows = []
    for role, seq in SEQS:
        raw = read_csv(LOG_ROOT / seq / "flow_moe_debug.csv")
        track_pool = [row for row in raw if row["pool"] == "track_pool"]
        by_frame = defaultdict(list)
        for row in track_pool:
            by_frame[int(row["frame"])].append(row)
        for frame, items in sorted(by_frame.items()):
            total = sum(int(float(item["total_tracks"])) for item in items)
            counts = {
                key: sum(int(float(item[key])) for item in items)
                for key in ("affine_lk_gmc", "homography", "residual_flow", "kf")
            }
            residual_changed = sum(int(float(item["residual_changed"])) for item in items)
            kf_gap = sum(int(float(item["kf_gap_fallback"])) for item in items)
            gaps = [float(item["median_top1_top2_gap"]) for item in items if int(float(item["total_tracks"])) > 0]
            frame_rows.append({
                "seq": seq,
                "role": role,
                "frame": frame,
                "total_tracks": total,
                "selected_expert": max(counts, key=counts.get) if total > 0 else "none",
                "affine_lk_gmc": counts["affine_lk_gmc"],
                "homography": counts["homography"],
                "residual_flow": counts["residual_flow"],
                "kf": counts["kf"],
                "kf_fallback_ratio": float(counts["kf"]) / float(max(total, 1)),
                "residual_changed": residual_changed,
                "kf_gap_fallback": kf_gap,
                "median_top1_top2_gap": float(np.median(gaps)) if gaps else 0.0,
            })
        totals = {
            key: sum(int(float(row[key])) for row in track_pool)
            for key in ("affine_lk_gmc", "homography", "residual_flow", "kf")
        }
        total_tracks = sum(int(float(row["total_tracks"])) for row in track_pool)
        rows.append({
            "seq": seq,
            "role": role,
            "total_track_routes": total_tracks,
            "affine_lk_gmc": totals["affine_lk_gmc"],
            "homography": totals["homography"],
            "residual_flow": totals["residual_flow"],
            "kf": totals["kf"],
            "affine_ratio": float(totals["affine_lk_gmc"]) / float(max(total_tracks, 1)),
            "homography_ratio": float(totals["homography"]) / float(max(total_tracks, 1)),
            "residual_ratio": float(totals["residual_flow"]) / float(max(total_tracks, 1)),
            "kf_fallback_ratio": float(totals["kf"]) / float(max(total_tracks, 1)),
            "residual_changed": sum(int(float(row["residual_changed"])) for row in track_pool),
            "kf_gap_fallback": sum(int(float(row["kf_gap_fallback"])) for row in track_pool),
        })
    write_csv(TABLE_ROOT / "expert_frame_usage_2seq.csv", frame_rows)
    return rows, frame_rows


def representative_frames(frame_rows):
    reps = []
    for role, seq in SEQS:
        seq_rows = [row for row in frame_rows if row["seq"] == seq]
        for reason, filt in [
            ("residual_changed_prior", lambda row: int(row["residual_changed"]) > 0),
            ("kf_avoided_ambiguous_route", lambda row: int(row["kf_gap_fallback"]) > 0),
        ]:
            candidates = [row for row in seq_rows if filt(row)]
            if not candidates:
                continue
            if reason.startswith("residual"):
                chosen = max(candidates, key=lambda row: int(row["residual_changed"]))
            else:
                chosen = max(candidates, key=lambda row: int(row["kf_gap_fallback"]))
            out = dict(chosen)
            out["reason"] = reason
            reps.append(out)
    return reps


def build_delta(metrics):
    by = defaultdict(dict)
    for row in metrics:
        by[row["seq"]][row["run"]] = row
    rows = []
    for _role, seq in SEQS:
        flow = by[seq]["flow_moe_v1_5"]
        baseline = by[seq]["baseline"]
        gmc = by[seq]["baseline_gmc"]
        old = by[seq]["old_rebuilt_default"]
        rows.append({
            "seq": seq,
            "flow_d_mota_vs_old": flow["mota"] - old["mota"],
            "flow_d_idf1_vs_old": flow["idf1"] - old["idf1"],
            "flow_d_ids_vs_old": flow["num_switches"] - old["num_switches"],
            "flow_d_mota_vs_gmc": flow["mota"] - gmc["mota"],
            "flow_d_idf1_vs_gmc": flow["idf1"] - gmc["idf1"],
            "flow_d_ids_vs_gmc": flow["num_switches"] - gmc["num_switches"],
            "flow_d_mota_vs_baseline": flow["mota"] - baseline["mota"],
            "flow_d_idf1_vs_baseline": flow["idf1"] - baseline["idf1"],
            "flow_d_ids_vs_baseline": flow["num_switches"] - baseline["num_switches"],
        })
    return rows


def metric_cells(row):
    return [
        row["seq"], row["role"], row["run"], pct(row["mota"]), pct(row["idf1"]),
        "{:.0f}".format(row["num_switches"]),
        "{:.0f}".format(row["num_false_positives"]),
        "{:.0f}".format(row["num_misses"]),
        pct(row["precision"]), pct(row["recall"]),
    ]


def write_report(metrics, usage, reps, deltas):
    by = defaultdict(dict)
    for row in metrics:
        by[row["seq"]][row["run"]] = row
    delta_by = {row["seq"]: row for row in deltas}
    good = "uav0000249_02688_v"
    bad = "uav0000188_00000_v"
    good_not_worse_old = (
        delta_by[good]["flow_d_mota_vs_old"] >= -1e-12 and
        delta_by[good]["flow_d_idf1_vs_old"] >= -1e-12
    )
    bad_more_stable_gmc = (
        by[bad]["flow_moe_v1_5"]["num_switches"] <= by[bad]["baseline_gmc"]["num_switches"] and
        by[bad]["flow_moe_v1_5"]["mota"] >= by[bad]["baseline_gmc"]["mota"] - 1e-12
    )
    id_or_ids_positive = any(
        row["flow_d_idf1_vs_baseline"] > 1e-12 or row["flow_d_ids_vs_baseline"] < -1e-12
        for row in deltas
    )
    residual_evidence = any(int(row["residual_changed"]) > 0 for row in usage)
    kf_evidence = any(int(row["kf_gap_fallback"]) > 0 for row in usage)
    conditions = [good_not_worse_old, bad_more_stable_gmc, id_or_ids_positive, residual_evidence, kf_evidence]
    allow_stage3 = sum(1 for item in conditions if item) >= 2

    lines = [
        "# Flow-MoE-AMOT v1.5 Tracking 2seq Report",
        "",
        "Scope: two representative VisDrone test-dev sequences, first 50 frames only. No depth, no detector/training changes, no low-score/lost/MTC expansion.",
        "",
        "## Metrics",
        "",
        "| seq | role | run | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _role, seq in SEQS:
        for run in RUNS:
            lines.append("| " + " | ".join(metric_cells(by[seq][run])) + " |")
    lines.extend([
        "",
        "## Expert Usage",
        "",
        "| seq | affine | homography | residual | KF | residual changed | KF gap fallback |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in usage:
        lines.append("| {seq} | {affine_ratio:.2%} | {homography_ratio:.2%} | {residual_ratio:.2%} | {kf_fallback_ratio:.2%} | {residual_changed} | {kf_gap_fallback} |".format(**row))
    lines.extend([
        "",
        "## Representative Frames",
        "",
        "| seq | frame | reason | selected | residual_changed | kf_gap_fallback | gap |",
        "|---|---:|---|---|---:|---:|---:|",
    ])
    for row in reps:
        lines.append("| {seq} | {frame} | {reason} | {selected_expert} | {residual_changed} | {kf_gap_fallback} | {median_top1_top2_gap:.4f} |".format(
            seq=row["seq"], frame=row["frame"], reason=row["reason"], selected_expert=row["selected_expert"],
            residual_changed=int(row["residual_changed"]), kf_gap_fallback=int(row["kf_gap_fallback"]),
            median_top1_top2_gap=float(row["median_top1_top2_gap"])))
    lines.extend([
        "",
        "## Stage 2 Judgments",
        "",
        "1. Good sequence Flow-MoE not worse than old stable: `{}`.".format(good_not_worse_old),
        "2. Bad sequence Flow-MoE more stable than baseline + 2D GMC: `{}`.".format(bad_more_stable_gmc),
        "3. IDF1 / IDs positive trend exists: `{}`.".format(id_or_ids_positive),
        "4. Residual expert has prior-change evidence: `{}`.".format(residual_evidence),
        "5. KF fallback has ambiguity-protection evidence: `{}`.".format(kf_evidence),
        "",
        "Stage 3 allowed by rule: `{}` ({}/5 conditions).".format(allow_stage3, sum(1 for item in conditions if item)),
        "",
        "## Artifacts",
        "",
        "- Metrics CSV: `reports/flow_moe_tracking_2seq/metrics_tracking_2seq.csv`",
        "- Expert usage CSV: `reports/flow_moe_tracking_2seq/expert_usage_2seq.csv`",
        "- Representative frames CSV: `reports/flow_moe_tracking_2seq/representative_frames.csv`",
        "- Logs: `reports/flow_moe_tracking_2seq/logs/`",
    ])
    (REPORT_ROOT / "flow_moe_tracking_2seq_report.md").write_text("\n".join(lines) + "\n")
    return allow_stage3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-run", action="store_true", help="only evaluate existing result files")
    args = parser.parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_run:
        run_trackers()
    metrics = collect_metrics()
    usage, frame_rows = summarize_usage()
    reps = representative_frames(frame_rows)
    deltas = build_delta(metrics)
    write_csv(TABLE_ROOT / "metrics_tracking_2seq.csv", metrics)
    write_csv(TABLE_ROOT / "expert_usage_2seq.csv", usage)
    write_csv(TABLE_ROOT / "representative_frames.csv", reps)
    write_csv(TABLE_ROOT / "delta_tracking_2seq.csv", deltas)
    (TABLE_ROOT / "metrics_tracking_2seq.json").write_text(json.dumps(metrics, indent=2) + "\n")
    allow_stage3 = write_report(metrics, usage, reps, deltas)
    print("report={}".format(REPORT_ROOT / "flow_moe_tracking_2seq_report.md"))
    print("stage3_allowed={}".format(allow_stage3))


if __name__ == "__main__":
    main()
