#!/usr/bin/env python3
import csv
import filecmp
import json
import sys
from collections import defaultdict
from pathlib import Path

import motmetrics as mm  # noqa: F401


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
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
CROSS_REPORT = PROJECT_ROOT / "reports/geo_crossseq_50f"
REPORT_ROOT = PROJECT_ROOT / "reports/geo_gmc_50f"
TABLE_ROOT = REPORT_ROOT / "tables"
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


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def metric_row(seq, run, exp_name, baseline_file):
    result_file = RESULT_ROOT / exp_name / "{}.txt".format(seq)
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {
        "seq": seq,
        "run": run,
        "result_file": str(result_file),
        "differs_from_baseline": str(not filecmp.cmp(str(baseline_file), str(result_file), shallow=False)),
    }
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def metric_rows():
    existing = read_csv(CROSS_REPORT / "tables/metrics_crossseq_50f.csv")
    rows = [row for row in existing if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}]
    for seq in SEQS:
        baseline_file = RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)
        rows.append(metric_row(seq, "baseline_gmc", "geo_gmc50_gmc_{}".format(seq), baseline_file))
    return rows


def build_summary(metrics):
    by_seq = defaultdict(dict)
    for row in metrics:
        by_seq[row["seq"]][row["run"]] = row
    rows = []
    for seq in SEQS:
        baseline = by_seq[seq]["baseline"]
        gmc = by_seq[seq]["baseline_gmc"]
        old = by_seq[seq]["old_rebuilt_default"]
        rows.append({
            "seq": seq,
            "gmc_d_mota_vs_baseline": float(gmc["mota"]) - float(baseline["mota"]),
            "gmc_d_idf1_vs_baseline": float(gmc["idf1"]) - float(baseline["idf1"]),
            "gmc_d_ids_vs_baseline": float(gmc["num_switches"]) - float(baseline["num_switches"]),
            "gmc_d_fp_vs_baseline": float(gmc["num_false_positives"]) - float(baseline["num_false_positives"]),
            "gmc_d_fn_vs_baseline": float(gmc["num_misses"]) - float(baseline["num_misses"]),
            "old_d_mota_vs_baseline": float(old["mota"]) - float(baseline["mota"]),
            "old_d_idf1_vs_baseline": float(old["idf1"]) - float(baseline["idf1"]),
            "old_d_ids_vs_baseline": float(old["num_switches"]) - float(baseline["num_switches"]),
            "old_d_fp_vs_baseline": float(old["num_false_positives"]) - float(baseline["num_false_positives"]),
            "old_d_fn_vs_baseline": float(old["num_misses"]) - float(baseline["num_misses"]),
        })
    return rows


def metric_cells(row):
    return [
        row["seq"],
        row["run"],
        pct(row["mota"]),
        pct(row["idf1"]),
        "{:.0f}".format(float(row["num_switches"])),
        "{:.0f}".format(float(row["num_false_positives"])),
        "{:.0f}".format(float(row["num_misses"])),
        pct(row["precision"]),
        pct(row["recall"]),
    ]


def write_report(metrics, summary):
    by_seq_run = defaultdict(dict)
    for row in metrics:
        by_seq_run[row["seq"]][row["run"]] = row

    gmc_mota_nonneg = sum(1 for row in summary if row["gmc_d_mota_vs_baseline"] >= -1e-12)
    gmc_idf1_nonneg = sum(1 for row in summary if row["gmc_d_idf1_vs_baseline"] >= -1e-12)
    gmc_ids_nonpos = sum(1 for row in summary if row["gmc_d_ids_vs_baseline"] <= 1e-12)
    old_mota_nonneg = sum(1 for row in summary if row["old_d_mota_vs_baseline"] >= -1e-12)
    old_idf1_nonneg = sum(1 for row in summary if row["old_d_idf1_vs_baseline"] >= -1e-12)
    gmc_beats_old_mota = sum(1 for row in summary if row["gmc_d_mota_vs_baseline"] > row["old_d_mota_vs_baseline"] + 1e-12)
    gmc_beats_old_idf1 = sum(1 for row in summary if row["gmc_d_idf1_vs_baseline"] > row["old_d_idf1_vs_baseline"] + 1e-12)

    lines = [
        "# 2D GMC 50f Comparator",
        "",
        "Scope: opt-gated minimal 2D GMC comparator using existing `GMC(method='sparseOptFlow')`, with no low-score/lost/MTC/detector/training changes.",
        "",
        "Implementation: `--use_gmc` computes one global affine warp per frame after detections are mapped to original image coordinates, then applies `MCTrack.multi_gmc` to tracked, lost, and unconfirmed tracks after KF prediction and before association. Default remains off.",
        "",
        "## Metrics",
        "",
        "| seq | run | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seq in SEQS:
        for run in ["baseline", "baseline_gmc", "old_rebuilt_default"]:
            lines.append("| " + " | ".join(metric_cells(by_seq_run[seq][run])) + " |")

    lines.extend([
        "",
        "## Delta Vs Baseline",
        "",
        "| seq | gmc dMOTA | gmc dIDF1 | gmc dIDs | gmc dFP | gmc dFN | old dMOTA | old dIDF1 | old dIDs | old dFP | old dFN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary:
        lines.append(
            "| {seq} | {gdm:.4f} | {gdi:.4f} | {gds:.0f} | {gdf:.0f} | {gdn:.0f} | {odm:.4f} | {odi:.4f} | {ods:.0f} | {odf:.0f} | {odn:.0f} |".format(
                seq=row["seq"],
                gdm=row["gmc_d_mota_vs_baseline"],
                gdi=row["gmc_d_idf1_vs_baseline"],
                gds=row["gmc_d_ids_vs_baseline"],
                gdf=row["gmc_d_fp_vs_baseline"],
                gdn=row["gmc_d_fn_vs_baseline"],
                odm=row["old_d_mota_vs_baseline"],
                odi=row["old_d_idf1_vs_baseline"],
                ods=row["old_d_ids_vs_baseline"],
                odf=row["old_d_fp_vs_baseline"],
                odn=row["old_d_fn_vs_baseline"],
            )
        )

    lines.extend([
        "",
        "## Judgment",
        "",
        "- Baseline + 2D GMC: MOTA >= baseline on {}/5, IDF1 >= baseline on {}/5, IDs not worse on {}/5.".format(gmc_mota_nonneg, gmc_idf1_nonneg, gmc_ids_nonpos),
        "- Old 3D Geo-AMOT stable: MOTA >= baseline on {}/5, IDF1 >= baseline on {}/5.".format(old_mota_nonneg, old_idf1_nonneg),
        "- 2D GMC beats old stable on MOTA for {}/5 and IDF1 for {}/5.".format(gmc_beats_old_mota, gmc_beats_old_idf1),
        "- Interpretation: if 2D GMC is only tied/weak while old Geo-AMOT remains better on MOTA/FP/IDs, 3D geometry still has some value; if 2D GMC dominates, current 3D pipeline is not justified without fixing pose/K/gate.",
        "",
        "## Artifacts",
        "",
        "- Metrics CSV: `{}`".format(TABLE_ROOT / "metrics_gmc_50f.csv"),
        "- Summary CSV: `{}`".format(TABLE_ROOT / "summary_gmc_50f.csv"),
        "- Logs: `{}`".format(LOG_ROOT),
    ])
    report_path = REPORT_ROOT / "geo_gmc_50f_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    metrics = metric_rows()
    summary = build_summary(metrics)
    write_csv(TABLE_ROOT / "metrics_gmc_50f.csv", metrics)
    write_csv(TABLE_ROOT / "summary_gmc_50f.csv", summary)
    (TABLE_ROOT / "metrics_gmc_50f.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (TABLE_ROOT / "summary_gmc_50f.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = write_report(metrics, summary)
    print("report={}".format(report))
    print("metrics={}".format(TABLE_ROOT / "metrics_gmc_50f.csv"))
    print("summary={}".format(TABLE_ROOT / "summary_gmc_50f.csv"))


if __name__ == "__main__":
    main()
