#!/usr/bin/env python3
import csv
import filecmp
import json
import re
import sys
from collections import Counter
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
SCALES = [("k0p8", 0.8), ("k1p0", 1.0), ("k1p2", 1.2)]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
CROSS_REPORT = PROJECT_ROOT / "reports/geo_crossseq_50f"
REPORT_ROOT = PROJECT_ROOT / "reports/geo_k_sensitivity_50f"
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


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def median(values):
    values = sorted(float(v) for v in values)
    if not values:
        return 0.0
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) * 0.5


def pose_summary(scale_key, scale_value, seq):
    path = REPORT_ROOT / "cache" / scale_key / seq / seq / "pose/pose_metadata.json"
    with path.open() as reader:
        metadata = json.load(reader)
    pairs = metadata.get("pairs", [])
    inliers = []
    ratios = []
    failures = Counter()
    success_pairs = 0
    for pair in pairs:
        good = float(pair.get("n_good_matches", 0) or 0)
        inlier = float(pair.get("n_inliers", 0) or 0)
        inliers.append(inlier)
        ratios.append(inlier / good if good else 0.0)
        if pair.get("success"):
            success_pairs += 1
        else:
            failures[pair.get("failure_reason") or "unknown"] += 1
    total = len(pairs)
    return {
        "seq": seq,
        "run": scale_key,
        "scale_key": scale_key,
        "focal_scale": scale_value,
        "metadata_path": str(path),
        "total_pairs": total,
        "success_pairs": success_pairs,
        "success_rate": success_pairs / float(total) if total else 0.0,
        "median_inliers": median(inliers),
        "median_inlier_ratio": median(ratios),
        "failure_reasons": json.dumps(dict(failures), sort_keys=True),
    }


def metric_row(scale_key, scale_value, seq):
    exp_name = "geo_ksens_{}_{}".format(scale_key, seq)
    result_file = RESULT_ROOT / exp_name / "{}.txt".format(seq)
    baseline_file = RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file))
    summary = Evaluator.get_summary([acc], [scale_key], METRICS).loc[scale_key]
    row = {
        "seq": seq,
        "run": scale_key,
        "focal_scale": scale_value,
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
        "log_file": str(path),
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


def geo_row(scale_key, scale_value, seq):
    row = parse_geo_log(LOG_ROOT / scale_key / "{}_track.log".format(seq))
    row.update({"seq": seq, "run": scale_key, "focal_scale": scale_value})
    return row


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


def write_report(pose_rows, metric_rows, geo_rows):
    baseline_metrics = {
        row["seq"]: row
        for row in read_csv(CROSS_REPORT / "tables/metrics_crossseq_50f.csv")
        if row["run"] == "baseline"
    }
    pose_by = {(row["seq"], row["run"]): row for row in pose_rows}
    metric_by = {(row["seq"], row["run"]): row for row in metric_rows}
    geo_by = {(row["seq"], row["run"]): row for row in geo_rows}

    best_pose = max(pose_rows, key=lambda row: (row["success_rate"], row["median_inlier_ratio"]))
    lines = [
        "# K Sensitivity 50f",
        "",
        "Scope: focal scale 0.8 / 1.0 / 1.2 on the same five 50-frame probes. Depth, tracker logic, detector, and association coverage are unchanged.",
        "",
        "## Pose Summary",
        "",
        "| seq | scale | success | median inliers | median ratio | failure reasons |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for seq in SEQS:
        for scale_key, _ in SCALES:
            row = pose_by[(seq, scale_key)]
            lines.append(
                "| {} | {} | {}/{} ({}) | {:.1f} | {:.4f} | `{}` |".format(
                    seq,
                    row["focal_scale"],
                    row["success_pairs"],
                    row["total_pairs"],
                    pct(row["success_rate"]),
                    row["median_inliers"],
                    row["median_inlier_ratio"],
                    row["failure_reasons"],
                )
            )

    lines.extend([
        "",
        "## Tracking Metrics",
        "",
        "| seq | scale | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        for scale_key, _ in SCALES:
            lines.append("| " + " | ".join(metric_cells(metric_by[(seq, scale_key)])) + " |")

    lines.extend([
        "",
        "## Geo Debug",
        "",
        "| seq | scale | geo_valid | avg_conf | fallback | src_geo_track | src_mixed_track | src_kf_track |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        for scale_key, _ in SCALES:
            row = geo_by[(seq, scale_key)]
            lines.append(
                "| {} | {} | {} | {:.3f} | {} | {} | {} | {} |".format(
                    seq,
                    row["focal_scale"],
                    pct(row["geo_valid_rate"]),
                    row["avg_conf"],
                    pct(row["fallback_rate"]),
                    pct(row["source_geo_track_ratio"]),
                    pct(row["source_mixed_track_ratio"]),
                    pct(row["source_kf_track_ratio"]),
                )
            )

    lines.extend([
        "",
        "## Baseline Delta",
        "",
        "| seq | scale | dMOTA | dIDF1 | dIDs | dFP | dFN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        base = baseline_metrics[seq]
        for scale_key, _ in SCALES:
            row = metric_by[(seq, scale_key)]
            lines.append(
                "| {} | {} | {:.4f} | {:.4f} | {:.0f} | {:.0f} | {:.0f} |".format(
                    seq,
                    row["focal_scale"],
                    float(row["mota"]) - float(base["mota"]),
                    float(row["idf1"]) - float(base["idf1"]),
                    float(row["num_switches"]) - float(base["num_switches"]),
                    float(row["num_false_positives"]) - float(base["num_false_positives"]),
                    float(row["num_misses"]) - float(base["num_misses"]),
                )
            )

    lines.extend([
        "",
        "## Judgment",
        "",
        "- Best pose-only row by success/rate is `{}` scale `{}` on `{}` with success `{}`.".format(
            best_pose["run"], best_pose["focal_scale"], best_pose["seq"], pct(best_pose["success_rate"])
        ),
        "- K sensitivity is meaningful when pose success changes but tracking deltas do not follow; that points to gate/association trust rather than raw pose availability alone.",
        "",
        "Artifacts: `{}`, `{}`, `{}`.".format(
            TABLE_ROOT / "pose_k_sensitivity_50f.csv",
            TABLE_ROOT / "metrics_k_sensitivity_50f.csv",
            TABLE_ROOT / "geo_debug_k_sensitivity_50f.csv",
        ),
    ])
    path = REPORT_ROOT / "geo_k_sensitivity_50f_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main():
    pose_rows = []
    metric_rows = []
    geo_rows = []
    for scale_key, scale_value in SCALES:
        for seq in SEQS:
            pose_rows.append(pose_summary(scale_key, scale_value, seq))
            metric_rows.append(metric_row(scale_key, scale_value, seq))
            geo_rows.append(geo_row(scale_key, scale_value, seq))

    write_csv(TABLE_ROOT / "pose_k_sensitivity_50f.csv", pose_rows)
    write_csv(TABLE_ROOT / "metrics_k_sensitivity_50f.csv", metric_rows)
    write_csv(TABLE_ROOT / "geo_debug_k_sensitivity_50f.csv", geo_rows)
    (TABLE_ROOT / "pose_k_sensitivity_50f.json").write_text(json.dumps(pose_rows, indent=2) + "\n")
    (TABLE_ROOT / "metrics_k_sensitivity_50f.json").write_text(json.dumps(metric_rows, indent=2) + "\n")
    (TABLE_ROOT / "geo_debug_k_sensitivity_50f.json").write_text(json.dumps(geo_rows, indent=2) + "\n")
    report = write_report(pose_rows, metric_rows, geo_rows)
    print("report={}".format(report))


if __name__ == "__main__":
    main()
