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
REPORT_ROOT = PROJECT_ROOT / "reports/geo_frontend_upgrade_50f"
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
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md_table(path, rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    path.write_text("\n".join(lines) + "\n")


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


def parse_geo_log(path):
    if not path.is_file():
        return {}

    stage_counts = Counter()
    stage_counts_nonzero = Counter()
    source_counts = Counter()
    source_track_counts = Counter()
    frame_source = defaultdict(Counter)
    frame_valid = defaultdict(lambda: [0, 0])
    total_tracks = 0
    total_valid = 0

    detail_tracks = 0
    detail_valid = 0
    detail_fallback = 0
    weighted_conf_sum = 0.0
    pending_frame_stats = {}

    for line in path.read_text().splitlines():
        prior = PRIOR_RE.search(line)
        if prior:
            suffix = prior.group("suffix") or ""
            stage = "first" if suffix == "" else ("second" if suffix == "_second" else "unconfirmed")
            frame = int(prior.group("frame"))
            tracks = int(prior.group("tracks"))
            valid = int(prior.group("valid"))
            source = prior.group("source")
            stage_counts[stage] += 1
            if tracks > 0:
                stage_counts_nonzero[stage] += 1
                source_counts[source] += 1
                source_track_counts[source] += tracks
                frame_source[frame][source] += tracks
            total_tracks += tracks
            total_valid += valid
            frame_valid[frame][0] += valid
            frame_valid[frame][1] += tracks
            continue

        frame_match = FRAME_RE.search(line)
        if frame_match:
            stage = "unconfirmed" if frame_match.group("unconfirmed") else "tracked"
            key = (stage, int(frame_match.group("frame")), int(frame_match.group("cls")))
            pending_frame_stats[key] = (
                int(frame_match.group("valid")),
                int(frame_match.group("tracks")),
            )
            continue

        detail = DETAIL_RE.search(line)
        if detail:
            stage = "unconfirmed" if detail.group("unconfirmed") else "tracked"
            key = (stage, int(detail.group("frame")), int(detail.group("cls")))
            valid, tracks = pending_frame_stats.get(key, (0, 0))
            fallback = int(detail.group("fallback"))
            avg_conf = float(detail.group("avg_conf"))
            detail_tracks += tracks
            detail_valid += valid
            detail_fallback += fallback
            weighted_conf_sum += avg_conf * valid

    source_record_total = sum(source_counts.values())
    source_track_total = sum(source_track_counts.values())
    fallback_frames = sorted(
        frame
        for frame, values in frame_valid.items()
        if values[1] > 0 and values[0] / float(values[1]) < 0.25
    )
    geo_frames = sorted(
        frame
        for frame, counts in frame_source.items()
        if counts["geo"] > counts["mixed"] and counts["geo"] > counts["kf"]
    )

    return {
        "log_file": str(path),
        "geo_valid_rate": float(total_valid) / float(total_tracks) if total_tracks else 0.0,
        "avg_conf": weighted_conf_sum / float(detail_valid) if detail_valid else 0.0,
        "fallback_to_kf": detail_fallback,
        "fallback_rate": float(detail_fallback) / float(detail_tracks) if detail_tracks else 0.0,
        "source_geo_record_ratio": float(source_counts["geo"]) / float(source_record_total) if source_record_total else 0.0,
        "source_mixed_record_ratio": float(source_counts["mixed"]) / float(source_record_total) if source_record_total else 0.0,
        "source_kf_record_ratio": float(source_counts["kf"]) / float(source_record_total) if source_record_total else 0.0,
        "source_geo_track_ratio": float(source_track_counts["geo"]) / float(source_track_total) if source_track_total else 0.0,
        "source_mixed_track_ratio": float(source_track_counts["mixed"]) / float(source_track_total) if source_track_total else 0.0,
        "source_kf_track_ratio": float(source_track_counts["kf"]) / float(source_track_total) if source_track_total else 0.0,
        "first_records_nonzero_tracks": stage_counts_nonzero["first"],
        "second_records_nonzero_tracks": stage_counts_nonzero["second"],
        "unconfirmed_records_nonzero_tracks": stage_counts_nonzero["unconfirmed"],
        "mostly_fallback_frames": ",".join(str(item) for item in fallback_frames),
        "mostly_geo_frames": ",".join(str(item) for item in geo_frames),
    }


def load_pose_summary(path):
    with path.open() as reader:
        metadata = json.load(reader)
    summary = metadata["summary"]
    params = metadata.get("parameters", {})
    return metadata, summary, params


def pose_rows():
    rows = []
    for seq in SEQS:
        old_path = CROSS_REPORT / "cache/old_rebuilt_default" / seq / seq / "pose/pose_metadata.json"
        new_path = REPORT_ROOT / "cache_upgraded" / seq / seq / "pose/pose_metadata.json"
        for label, path in [("old_rebuilt_default", old_path), ("frontup_pose", new_path)]:
            metadata, summary, params = load_pose_summary(path)
            rows.append({
                "seq": seq,
                "pose_config": label,
                "metadata_path": str(path),
                "total_pairs": summary["total_pairs"],
                "success_pairs": summary["success_pairs"],
                "success_rate": summary["success_rate"],
                "median_inliers": summary["median_inliers"],
                "median_inlier_ratio": summary["median_inlier_ratio"],
                "failure_reasons": json.dumps(summary.get("failure_reasons", {}), sort_keys=True),
                "matcher": params.get("matcher", ""),
                "nfeatures": params.get("nfeatures", ""),
                "fast_threshold": params.get("fast_threshold", ""),
                "ratio": params.get("ratio", ""),
                "ransac_threshold": params.get("ransac_threshold", ""),
                "mask_border_ratio": params.get("mask_border_ratio", 0.0),
                "displacement_mad_scale": params.get("displacement_mad_scale", 0.0),
                "min_grid_coverage": params.get("min_grid_coverage", 0.0),
                "translation_norm": params.get("translation_norm", ""),
            })
    return rows


def metric_rows():
    existing = read_csv(CROSS_REPORT / "tables/metrics_crossseq_50f.csv")
    rows = [row for row in existing if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}]
    for seq in SEQS:
        baseline_file = RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)
        rows.append(metric_row(seq, "frontup_strict", "geo_frontup_strict_{}".format(seq), baseline_file))
    return rows


def geo_rows():
    existing = read_csv(CROSS_REPORT / "tables/geo_debug_crossseq_50f.csv")
    rows = [row for row in existing if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}]
    for seq in SEQS:
        parsed = parse_geo_log(LOG_ROOT / "{}_frontup_strict.log".format(seq))
        parsed["seq"] = seq
        parsed["run"] = "frontup_strict"
        rows.append(parsed)
    return rows


def as_float(row, key):
    return float(row[key])


def build_summary(metrics):
    by_seq = defaultdict(dict)
    for row in metrics:
        by_seq[row["seq"]][row["run"]] = row
    rows = []
    for seq in SEQS:
        baseline = by_seq[seq]["baseline"]
        old = by_seq[seq]["old_rebuilt_default"]
        new = by_seq[seq]["frontup_strict"]
        rows.append({
            "seq": seq,
            "old_d_mota": as_float(old, "mota") - as_float(baseline, "mota"),
            "old_d_idf1": as_float(old, "idf1") - as_float(baseline, "idf1"),
            "old_d_ids": as_float(old, "num_switches") - as_float(baseline, "num_switches"),
            "old_d_fp": as_float(old, "num_false_positives") - as_float(baseline, "num_false_positives"),
            "frontup_d_mota": as_float(new, "mota") - as_float(baseline, "mota"),
            "frontup_d_idf1": as_float(new, "idf1") - as_float(baseline, "idf1"),
            "frontup_d_ids": as_float(new, "num_switches") - as_float(baseline, "num_switches"),
            "frontup_d_fp": as_float(new, "num_false_positives") - as_float(baseline, "num_false_positives"),
        })
    return rows


def format_metric_row(row):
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


def write_report(metrics, geos, poses, summary):
    by_seq_run = defaultdict(dict)
    for row in metrics:
        by_seq_run[row["seq"]][row["run"]] = row

    front_better_mota = sum(1 for row in summary if row["frontup_d_mota"] >= -1e-12)
    front_better_idf1 = sum(1 for row in summary if row["frontup_d_idf1"] >= -1e-12)
    front_better_ids = sum(1 for row in summary if row["frontup_d_ids"] <= 1e-12)
    old_better_mota = sum(1 for row in summary if row["old_d_mota"] >= -1e-12)
    old_better_idf1 = sum(1 for row in summary if row["old_d_idf1"] >= -1e-12)
    front_beats_old_mota = sum(1 for row in summary if row["frontup_d_mota"] > row["old_d_mota"] + 1e-12)
    front_beats_old_idf1 = sum(1 for row in summary if row["frontup_d_idf1"] > row["old_d_idf1"] + 1e-12)

    lines = [
        "# Geo Frontend Upgrade 50f Report",
        "",
        "## Stable Checkpoint",
        "",
        "- Current stable baseline: `{}`".format(REPORT_ROOT.parent / "geo_crossseq_50f/current_stable_checkpoint.md"),
        "- Cross-seq source report: `{}`".format(CROSS_REPORT / "geo_crossseq_50f_report.md"),
        "- This run does not expand low-score association, lost retrack, MTC, detector, or training.",
        "",
        "## Pose Frontend",
        "",
        "Upgraded pose config: ORB nfeatures=10000, fast_threshold=20, ratio matcher=0.8, EssentialMat threshold=1.5, translation_norm=0.05, border mask=0.02, robust displacement MAD filter=3.5, min_grid_coverage=0.12.",
        "",
        "| seq | old success | new success | old med inliers | new med inliers | old med ratio | new med ratio | new failure reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    pose_map = defaultdict(dict)
    for row in poses:
        pose_map[row["seq"]][row["pose_config"]] = row
    for seq in SEQS:
        old = pose_map[seq]["old_rebuilt_default"]
        new = pose_map[seq]["frontup_pose"]
        lines.append(
            "| {seq} | {old_s}/{old_t} ({old_r}) | {new_s}/{new_t} ({new_r}) | {old_i:.1f} | {new_i:.1f} | {old_ir:.4f} | {new_ir:.4f} | `{fail}` |".format(
                seq=seq,
                old_s=old["success_pairs"],
                old_t=old["total_pairs"],
                old_r=pct(old["success_rate"]),
                new_s=new["success_pairs"],
                new_t=new["total_pairs"],
                new_r=pct(new["success_rate"]),
                old_i=float(old["median_inliers"]),
                new_i=float(new["median_inliers"]),
                old_ir=float(old["median_inlier_ratio"]),
                new_ir=float(new["median_inlier_ratio"]),
                fail=new["failure_reasons"],
            )
        )

    lines.extend([
        "",
        "## Tracking Metrics",
        "",
        "| seq | run | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        for run in ["baseline", "old_rebuilt_default", "frontup_strict"]:
            lines.append("| " + " | ".join(format_metric_row(by_seq_run[seq][run])) + " |")

    lines.extend([
        "",
        "## Geo Debug",
        "",
        "| seq | run | geo_valid | avg_conf | fallback | source geo/mixed/kf records | source geo/mixed/kf tracks | first/second/unconfirmed |",
        "|---|---|---:|---:|---:|---|---|---|",
    ])
    for row in geos:
        if row["run"] not in {"old_rebuilt_default", "frontup_strict"}:
            continue
        lines.append(
            "| {seq} | {run} | {valid} | {conf:.3f} | {fallback} | {gr}/{mr}/{kr} | {gt}/{mt}/{kt} | {first}/{second}/{unconf} |".format(
                seq=row["seq"],
                run=row["run"],
                valid=pct(row["geo_valid_rate"]),
                conf=float(row.get("avg_conf", row.get("avg_conf_weighted_by_valid", 0.0))),
                fallback=pct(row.get("fallback_rate", row.get("fallback_to_kf_rate", 0.0))),
                gr=pct(row["source_geo_record_ratio"]),
                mr=pct(row["source_mixed_record_ratio"]),
                kr=pct(row["source_kf_record_ratio"]),
                gt=pct(row["source_geo_track_ratio"]),
                mt=pct(row["source_mixed_track_ratio"]),
                kt=pct(row["source_kf_track_ratio"]),
                first=row["first_records_nonzero_tracks"],
                second=row["second_records_nonzero_tracks"],
                unconf=row["unconfirmed_records_nonzero_tracks"],
            )
        )

    lines.extend([
        "",
        "## Delta Summary",
        "",
        "| seq | old dMOTA | old dIDF1 | old dIDs | old dFP | frontup dMOTA | frontup dIDF1 | frontup dIDs | frontup dFP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary:
        lines.append(
            "| {seq} | {odm:.4f} | {odi:.4f} | {ods:.0f} | {odf:.0f} | {ndm:.4f} | {ndi:.4f} | {nds:.0f} | {ndf:.0f} |".format(
                seq=row["seq"],
                odm=row["old_d_mota"],
                odi=row["old_d_idf1"],
                ods=row["old_d_ids"],
                odf=row["old_d_fp"],
                ndm=row["frontup_d_mota"],
                ndi=row["frontup_d_idf1"],
                nds=row["frontup_d_ids"],
                ndf=row["frontup_d_fp"],
            )
        )

    lines.extend([
        "",
        "## GMC Fallback Status",
        "",
        "- Existing code: `src/lib/tracking_utils/gmc.py` already provides `GMC`; `src/lib/tracker/multitracker.py` imports it and has `MCTrack.multi_gmc`.",
        "- Current tracking path does not actively call `self.gmc.apply(...)` before association.",
        "- Minimal future comparator: add an opt-gated 2D GMC path, compute homography after KF prediction and before first association, call `MCTrack.multi_gmc`, then compare `baseline`, `baseline + 2D GMC`, and `baseline + current Geo-AMOT`.",
        "- This report does not implement GMC because the requested phase is frontend/gate validation without tracker expansion.",
        "",
        "## Judgment",
        "",
        "- Old stable config remains the current stable baseline: MOTA >= baseline on {}/5 sequences, IDF1 >= baseline on {}/5 sequences.".format(old_better_mota, old_better_idf1),
        "- Upgraded frontend + strict gate: MOTA >= baseline on {}/5, IDF1 >= baseline on {}/5, IDs not worse on {}/5.".format(front_better_mota, front_better_idf1, front_better_ids),
        "- Against the current stable baseline, upgraded frontend + strict gate is better on MOTA for {}/5 sequences and better on IDF1 for {}/5 sequences.".format(front_beats_old_mota, front_beats_old_idf1),
    ])

    if front_beats_old_mota >= 3 and front_beats_old_idf1 >= 3 and front_better_ids >= 4:
        decision = "A. 前端升级已经足够，可以重新考虑扩 low-score / lost retrack。"
    else:
        decision = "B. 当前仍主要受限于前端质量，应继续聚焦几何前端而不是 tracker。"
    lines.extend([
        "- Decision: {}".format(decision),
        "- Bottleneck: pose frontend and gate remain primary. The upgraded pose improves high-texture sequences but collapses on `uav0000188_00000_v`; strict gate correctly falls back more often there, but the resulting tracking signal is not consistently stronger than the old stable baseline.",
        "",
        "## Artifacts",
        "",
        "- Pose comparison CSV: `{}`".format(TABLE_ROOT / "pose_compare_50f.csv"),
        "- Metrics CSV: `{}`".format(TABLE_ROOT / "metrics_frontend_upgrade_50f.csv"),
        "- Geo debug CSV: `{}`".format(TABLE_ROOT / "geo_debug_frontend_upgrade_50f.csv"),
        "- Summary CSV: `{}`".format(TABLE_ROOT / "summary_frontend_upgrade_50f.csv"),
        "- Frontend upgrade config: `{}`".format(REPORT_ROOT / "frontup_strict_config.json"),
        "- Upgraded cache root: `{}`".format(REPORT_ROOT / "cache_upgraded"),
        "- Logs: `{}`".format(LOG_ROOT),
    ])

    report_path = REPORT_ROOT / "geo_frontend_upgrade_50f_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    poses = pose_rows()
    metrics = metric_rows()
    geos = geo_rows()
    summary = build_summary(metrics)

    write_csv(TABLE_ROOT / "pose_compare_50f.csv", poses)
    write_csv(TABLE_ROOT / "metrics_frontend_upgrade_50f.csv", metrics)
    write_csv(TABLE_ROOT / "geo_debug_frontend_upgrade_50f.csv", geos)
    write_csv(TABLE_ROOT / "summary_frontend_upgrade_50f.csv", summary)
    (TABLE_ROOT / "pose_compare_50f.json").write_text(json.dumps(poses, indent=2) + "\n")
    (TABLE_ROOT / "metrics_frontend_upgrade_50f.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (TABLE_ROOT / "geo_debug_frontend_upgrade_50f.json").write_text(json.dumps(geos, indent=2) + "\n")
    (TABLE_ROOT / "summary_frontend_upgrade_50f.json").write_text(json.dumps(summary, indent=2) + "\n")

    write_md_table(
        TABLE_ROOT / "pose_compare_50f.md",
        poses,
        [
            "seq",
            "pose_config",
            "success_pairs",
            "success_rate",
            "median_inliers",
            "median_inlier_ratio",
            "failure_reasons",
            "metadata_path",
        ],
    )
    report_path = write_report(metrics, geos, poses, summary)
    print("pose={}".format(TABLE_ROOT / "pose_compare_50f.csv"))
    print("metrics={}".format(TABLE_ROOT / "metrics_frontend_upgrade_50f.csv"))
    print("geo_debug={}".format(TABLE_ROOT / "geo_debug_frontend_upgrade_50f.csv"))
    print("summary={}".format(TABLE_ROOT / "summary_frontend_upgrade_50f.csv"))
    print("report={}".format(report_path))


if __name__ == "__main__":
    main()
