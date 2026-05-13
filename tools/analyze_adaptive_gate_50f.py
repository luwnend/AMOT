#!/usr/bin/env python3
import csv
import filecmp
import json
import re
import sys
from collections import Counter, defaultdict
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
GMC_REPORT = PROJECT_ROOT / "reports/geo_gmc_50f"
REPORT_ROOT = PROJECT_ROOT / "reports/geo_adaptive_50f"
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

PRIOR_RE = re.compile(
    r"Geo prior_iou(?P<suffix>_second|_unconfirmed)? frame (?P<frame>\d+) cls (?P<cls>\d+): "
    r"tracks=(?P<tracks>\d+), dets=(?P<dets>\d+), geo_valid=(?P<valid>\d+), source=(?P<source>\w+)"
)
FRAME_RE = re.compile(
    r"Geo prior(?P<unconfirmed> unconfirmed)? frame (?P<frame>\d+) cls (?P<cls>\d+): "
    r"(?P<valid>\d+)/(?P<tracks>\d+) valid"
)
DETAIL_RE = re.compile(
    r"Geo prior(?P<unconfirmed> unconfirmed)? detail frame (?P<frame>\d+) cls (?P<cls>\d+): "
    r"avg_conf=(?P<avg_conf>[0-9.]+), fallback_to_kf=(?P<fallback>\d+)"
)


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


def metric_row(seq):
    run = "adaptive_gate"
    exp_name = "geo_adaptive50_{}".format(seq)
    result_file = RESULT_ROOT / exp_name / "{}.txt".format(seq)
    baseline_file = RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)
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


def parse_geo_log(path):
    source_counts = Counter()
    source_track_counts = Counter()
    stage_counts = Counter()
    total_tracks = 0
    total_valid = 0
    detail_tracks = 0
    detail_valid = 0
    detail_fallback = 0
    weighted_conf_sum = 0.0
    pending = {}

    for line in path.read_text().splitlines() if path.is_file() else []:
        prior = PRIOR_RE.search(line)
        if prior:
            suffix = prior.group("suffix") or ""
            stage = "first" if suffix == "" else ("second" if suffix == "_second" else "unconfirmed")
            tracks = int(prior.group("tracks"))
            valid = int(prior.group("valid"))
            source = prior.group("source")
            if tracks > 0:
                stage_counts[stage] += 1
                source_counts[source] += 1
                source_track_counts[source] += tracks
            total_tracks += tracks
            total_valid += valid
            continue
        frame_match = FRAME_RE.search(line)
        if frame_match:
            stage = "unconfirmed" if frame_match.group("unconfirmed") else "tracked"
            pending[(stage, int(frame_match.group("frame")), int(frame_match.group("cls")))] = (
                int(frame_match.group("valid")),
                int(frame_match.group("tracks")),
            )
            continue
        detail = DETAIL_RE.search(line)
        if detail:
            stage = "unconfirmed" if detail.group("unconfirmed") else "tracked"
            key = (stage, int(detail.group("frame")), int(detail.group("cls")))
            valid, tracks = pending.get(key, (0, 0))
            fallback = int(detail.group("fallback"))
            avg_conf = float(detail.group("avg_conf"))
            detail_tracks += tracks
            detail_valid += valid
            detail_fallback += fallback
            weighted_conf_sum += avg_conf * valid

    record_total = sum(source_counts.values())
    track_total = sum(source_track_counts.values())
    return {
        "geo_valid_rate": total_valid / float(total_tracks) if total_tracks else 0.0,
        "avg_conf": weighted_conf_sum / float(detail_valid) if detail_valid else 0.0,
        "fallback_rate": detail_fallback / float(detail_tracks) if detail_tracks else 0.0,
        "fallback_to_kf": detail_fallback,
        "source_geo_record_ratio": source_counts["geo"] / float(record_total) if record_total else 0.0,
        "source_mixed_record_ratio": source_counts["mixed"] / float(record_total) if record_total else 0.0,
        "source_kf_record_ratio": source_counts["kf"] / float(record_total) if record_total else 0.0,
        "source_geo_track_ratio": source_track_counts["geo"] / float(track_total) if track_total else 0.0,
        "source_mixed_track_ratio": source_track_counts["mixed"] / float(track_total) if track_total else 0.0,
        "source_kf_track_ratio": source_track_counts["kf"] / float(track_total) if track_total else 0.0,
        "first_records_nonzero_tracks": stage_counts["first"],
        "second_records_nonzero_tracks": stage_counts["second"],
        "unconfirmed_records_nonzero_tracks": stage_counts["unconfirmed"],
    }


def geo_row(seq):
    row = parse_geo_log(LOG_ROOT / "{}_adaptive.log".format(seq))
    row.update({
        "seq": seq,
        "run": "adaptive_gate",
        "log_file": str(LOG_ROOT / "{}_adaptive.log".format(seq)),
    })
    return row


def collect_metrics():
    cross_rows = [
        row for row in read_csv(CROSS_REPORT / "tables/metrics_crossseq_50f.csv")
        if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}
    ]
    gmc_rows = [
        row for row in read_csv(GMC_REPORT / "tables/metrics_gmc_50f.csv")
        if row["run"] == "baseline_gmc"
    ]
    adaptive_rows = [metric_row(seq) for seq in SEQS]
    return cross_rows + gmc_rows + adaptive_rows


def collect_geo():
    cross_rows = [
        row for row in read_csv(CROSS_REPORT / "tables/geo_debug_crossseq_50f.csv")
        if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}
    ]
    adaptive_rows = [geo_row(seq) for seq in SEQS]
    return cross_rows + adaptive_rows


def build_summary(metrics):
    by_seq = defaultdict(dict)
    for row in metrics:
        by_seq[row["seq"]][row["run"]] = row
    rows = []
    for seq in SEQS:
        base = by_seq[seq]["baseline"]
        old = by_seq[seq]["old_rebuilt_default"]
        gmc = by_seq[seq]["baseline_gmc"]
        adaptive = by_seq[seq]["adaptive_gate"]
        for target_name, target in [("baseline_gmc", gmc), ("old_rebuilt_default", old), ("adaptive_gate", adaptive)]:
            rows.append({
                "seq": seq,
                "run": target_name,
                "d_mota_vs_baseline": float(target["mota"]) - float(base["mota"]),
                "d_idf1_vs_baseline": float(target["idf1"]) - float(base["idf1"]),
                "d_ids_vs_baseline": float(target["num_switches"]) - float(base["num_switches"]),
                "d_fp_vs_baseline": float(target["num_false_positives"]) - float(base["num_false_positives"]),
                "d_fn_vs_baseline": float(target["num_misses"]) - float(base["num_misses"]),
                "d_mota_vs_old": float(target["mota"]) - float(old["mota"]),
                "d_idf1_vs_old": float(target["idf1"]) - float(old["idf1"]),
                "d_ids_vs_old": float(target["num_switches"]) - float(old["num_switches"]),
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


def write_report(metrics, geo_rows, summary):
    by_seq = defaultdict(dict)
    for row in metrics:
        by_seq[row["seq"]][row["run"]] = row
    geo_by_seq = defaultdict(dict)
    for row in geo_rows:
        geo_by_seq[row["seq"]][row["run"]] = row
    summary_by = defaultdict(dict)
    for row in summary:
        summary_by[row["seq"]][row["run"]] = row

    adapt_nonneg_mota = sum(1 for seq in SEQS if summary_by[seq]["adaptive_gate"]["d_mota_vs_baseline"] >= -1e-12)
    adapt_nonneg_idf1 = sum(1 for seq in SEQS if summary_by[seq]["adaptive_gate"]["d_idf1_vs_baseline"] >= -1e-12)
    adapt_ids_nonpos = sum(1 for seq in SEQS if summary_by[seq]["adaptive_gate"]["d_ids_vs_baseline"] <= 1e-12)
    adapt_beats_old_mota = sum(1 for seq in SEQS if summary_by[seq]["adaptive_gate"]["d_mota_vs_old"] > 1e-12)
    adapt_beats_old_idf1 = sum(1 for seq in SEQS if summary_by[seq]["adaptive_gate"]["d_idf1_vs_old"] > 1e-12)
    adapt_beats_gmc_mota = sum(
        1 for seq in SEQS
        if float(by_seq[seq]["adaptive_gate"]["mota"]) > float(by_seq[seq]["baseline_gmc"]["mota"]) + 1e-12
    )
    adapt_beats_gmc_idf1 = sum(
        1 for seq in SEQS
        if float(by_seq[seq]["adaptive_gate"]["idf1"]) > float(by_seq[seq]["baseline_gmc"]["idf1"]) + 1e-12
    )

    lines = [
        "# Adaptive Gate 50f Final Comparator",
        "",
        "Scope: five shortest sequences x 50 frames. Mainline remains baseline / geo_off / old_rebuilt_default. Adaptive gate is opt-in and only changes geo prior confidence/fallback according to pose/depth quality; no detector, training, low-score, lost retrack, MTC, or association coverage changes.",
        "",
        "## Metrics",
        "",
        "| seq | run | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seq in SEQS:
        for run in ["baseline", "geo_off", "baseline_gmc", "old_rebuilt_default", "adaptive_gate"]:
            lines.append("| " + " | ".join(metric_cells(by_seq[seq][run])) + " |")

    lines.extend([
        "",
        "## Geo Debug",
        "",
        "| seq | run | geo_valid | avg_conf | fallback | src_geo_track | src_mixed_track | src_kf_track |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        for run in ["old_rebuilt_default", "adaptive_gate"]:
            row = geo_by_seq[seq][run]
            lines.append(
                "| {} | {} | {} | {:.3f} | {} | {} | {} | {} |".format(
                    seq,
                    run,
                    pct(row["geo_valid_rate"]),
                    float(row["avg_conf"]),
                    pct(row["fallback_rate"]),
                    pct(row["source_geo_track_ratio"]),
                    pct(row["source_mixed_track_ratio"]),
                    pct(row["source_kf_track_ratio"]),
                )
            )

    lines.extend([
        "",
        "## Delta",
        "",
        "| seq | run | dMOTA vs baseline | dIDF1 vs baseline | dIDs | dFP | dFN | dMOTA vs old | dIDF1 vs old |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        for run in ["baseline_gmc", "old_rebuilt_default", "adaptive_gate"]:
            row = summary_by[seq][run]
            lines.append(
                "| {} | {} | {:.4f} | {:.4f} | {:.0f} | {:.0f} | {:.0f} | {:.4f} | {:.4f} |".format(
                    seq,
                    run,
                    row["d_mota_vs_baseline"],
                    row["d_idf1_vs_baseline"],
                    row["d_ids_vs_baseline"],
                    row["d_fp_vs_baseline"],
                    row["d_fn_vs_baseline"],
                    row["d_mota_vs_old"],
                    row["d_idf1_vs_old"],
                )
            )

    verdict = "not_enough_to_replace_old_stable"
    if adapt_beats_old_mota >= 3 and adapt_beats_old_idf1 >= 3:
        verdict = "adaptive_gate_beats_old_stable"
    elif adapt_nonneg_mota >= 3 and adapt_nonneg_idf1 >= 3:
        verdict = "adaptive_gate_weak_positive_vs_baseline"

    lines.extend([
        "",
        "## Judgment",
        "",
        "- Adaptive gate vs baseline: MOTA non-negative on {}/5, IDF1 non-negative on {}/5, IDs not worse on {}/5.".format(
            adapt_nonneg_mota, adapt_nonneg_idf1, adapt_ids_nonpos
        ),
        "- Adaptive gate vs old stable: MOTA better on {}/5, IDF1 better on {}/5.".format(
            adapt_beats_old_mota, adapt_beats_old_idf1
        ),
        "- Adaptive gate vs 2D GMC: MOTA better on {}/5, IDF1 better on {}/5.".format(
            adapt_beats_gmc_mota, adapt_beats_gmc_idf1
        ),
        "- Verdict: `{}`.".format(verdict),
        "",
        "Artifacts: `{}`, `{}`, `{}`.".format(
            TABLE_ROOT / "metrics_adaptive_50f.csv",
            TABLE_ROOT / "geo_debug_adaptive_50f.csv",
            TABLE_ROOT / "summary_adaptive_50f.csv",
        ),
    ])
    path = REPORT_ROOT / "geo_adaptive_50f_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main():
    metrics = collect_metrics()
    geo_rows = collect_geo()
    summary = build_summary(metrics)
    write_csv(TABLE_ROOT / "metrics_adaptive_50f.csv", metrics)
    write_csv(TABLE_ROOT / "geo_debug_adaptive_50f.csv", geo_rows)
    write_csv(TABLE_ROOT / "summary_adaptive_50f.csv", summary)
    (TABLE_ROOT / "metrics_adaptive_50f.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (TABLE_ROOT / "geo_debug_adaptive_50f.json").write_text(json.dumps(geo_rows, indent=2) + "\n")
    (TABLE_ROOT / "summary_adaptive_50f.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = write_report(metrics, geo_rows, summary)
    print("report={}".format(report))


if __name__ == "__main__":
    main()
