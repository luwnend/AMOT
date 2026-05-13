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
REPORT_ROOT = PROJECT_ROOT / "reports/geo_depth_frontend_50f"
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

    stage_counts_nonzero = Counter()
    source_counts = Counter()
    source_track_counts = Counter()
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
            tracks = int(prior.group("tracks"))
            valid = int(prior.group("valid"))
            source = prior.group("source")
            if tracks > 0:
                stage_counts_nonzero[stage] += 1
                source_counts[source] += 1
                source_track_counts[source] += tracks
            total_tracks += tracks
            total_valid += valid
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
    }


def depth_rows():
    rows = []
    for seq in SEQS:
        cache_root = REPORT_ROOT / "cache_depthpro" / seq
        metadata_path = cache_root / "depth_metadata.json"
        with metadata_path.open() as reader:
            metadata = json.load(reader)
        summary = metadata["summary"]
        rows.append({
            "seq": seq,
            "depth_frontend": "Depth Pro",
            "cache_root": str(cache_root),
            "metadata_path": str(metadata_path),
            "depth_files": summary["depth_files"],
            "median_depth_median": summary["median_depth_median"],
            "median_valid_ratio": summary["median_valid_ratio"],
            "shape": "x".join(str(item) for item in summary["shape"]),
            "device": metadata["device"],
            "video_temporal_consistency": str(metadata["video_temporal_consistency"]),
            "temporal_smoothing": metadata["temporal_smoothing"]["method"],
        })
    return rows


def feasibility_rows():
    return [
        {
            "model_name": "Video Depth Anything",
            "local_code_found": "no",
            "local_weights_found": "no",
            "env_ready": "no",
            "estimated_integration_cost": "high",
            "recommended_priority": "1, skipped: no local code/weights in offline environment",
        },
        {
            "model_name": "UniDepth / UniDepthV2",
            "local_code_found": "no",
            "local_weights_found": "no",
            "env_ready": "no",
            "estimated_integration_cost": "high",
            "recommended_priority": "2, skipped: no local code/weights in offline environment",
        },
        {
            "model_name": "Depth Pro",
            "local_code_found": "yes",
            "local_weights_found": "yes",
            "env_ready": "yes",
            "estimated_integration_cost": "low",
            "recommended_priority": "3, selected only because VDA and UniDepth were unavailable",
        },
    ]


def metric_rows():
    existing = read_csv(CROSS_REPORT / "tables/metrics_crossseq_50f.csv")
    rows = [row for row in existing if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}]
    for seq in SEQS:
        baseline_file = RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)
        rows.append(metric_row(seq, "depthpro_same", "geo_depthpro_same_{}".format(seq), baseline_file))
    return rows


def geo_rows():
    existing = read_csv(CROSS_REPORT / "tables/geo_debug_crossseq_50f.csv")
    rows = [row for row in existing if row["run"] in {"baseline", "geo_off", "old_rebuilt_default"}]
    for seq in SEQS:
        parsed = parse_geo_log(LOG_ROOT / "{}_depthpro_same.log".format(seq))
        parsed["seq"] = seq
        parsed["run"] = "depthpro_same"
        rows.append(parsed)
    return rows


def as_float(row, key):
    return float(row[key])


def build_summary(metrics, geos):
    by_seq = defaultdict(dict)
    for row in metrics:
        by_seq[row["seq"]][row["run"]] = row
    geo_by_seq = defaultdict(dict)
    for row in geos:
        geo_by_seq[row["seq"]][row["run"]] = row
    rows = []
    for seq in SEQS:
        stable = by_seq[seq]["old_rebuilt_default"]
        new = by_seq[seq]["depthpro_same"]
        stable_geo = geo_by_seq[seq]["old_rebuilt_default"]
        new_geo = geo_by_seq[seq]["depthpro_same"]
        rows.append({
            "seq": seq,
            "d_mota_vs_stable": as_float(new, "mota") - as_float(stable, "mota"),
            "d_idf1_vs_stable": as_float(new, "idf1") - as_float(stable, "idf1"),
            "d_ids_vs_stable": as_float(new, "num_switches") - as_float(stable, "num_switches"),
            "d_fp_vs_stable": as_float(new, "num_false_positives") - as_float(stable, "num_false_positives"),
            "d_fn_vs_stable": as_float(new, "num_misses") - as_float(stable, "num_misses"),
            "d_geo_valid_vs_stable": as_float(new_geo, "geo_valid_rate") - as_float(stable_geo, "geo_valid_rate"),
            "d_fallback_vs_stable": as_float(new_geo, "fallback_rate") - as_float(stable_geo, "fallback_rate"),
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


def write_report(feasibility, depths, metrics, geos, summary):
    by_seq_run = defaultdict(dict)
    for row in metrics:
        by_seq_run[row["seq"]][row["run"]] = row
    stable_wins_mota = sum(1 for row in summary if row["d_mota_vs_stable"] > 1e-12)
    stable_wins_idf1 = sum(1 for row in summary if row["d_idf1_vs_stable"] > 1e-12)
    stable_wins_ids = sum(1 for row in summary if row["d_ids_vs_stable"] < -1e-12)
    fallback_down = sum(1 for row in summary if row["d_fallback_vs_stable"] < -1e-12)

    lines = [
        "# Geo Depth Frontend Replacement 50f Report",
        "",
        "## Scope",
        "",
        "- Controlled variable: replace DA-V2 depth cache with a new depth frontend.",
        "- Fixed: tracker logic, association coverage, detector, training, pose cache, and stable Geo-AMOT config.",
        "- Sequences: `{}`".format("`, `".join(SEQS)),
        "- Frames: first 50 frames per sequence.",
        "",
        "## Feasibility",
        "",
        "| model_name | local_code_found | local_weights_found | env_ready | estimated_integration_cost | recommended_priority |",
        "|---|---|---|---|---|---|",
    ]
    for row in feasibility:
        lines.append("| {model_name} | {local_code_found} | {local_weights_found} | {env_ready} | {estimated_integration_cost} | {recommended_priority} |".format(**row))

    lines.extend([
        "",
        "Selected frontend: `Depth Pro`, because Video Depth Anything and UniDepth/UniDepthV2 were not available locally in the restricted/offline environment. Depth Pro was not used by default; it was selected only after the first two options failed feasibility checks.",
        "",
        "## Depth Cache",
        "",
        "| seq | files | median depth median | valid ratio | shape | metadata | temporal |",
        "|---|---:|---:|---:|---|---|---|",
    ])
    for row in depths:
        lines.append(
            "| {seq} | {depth_files} | {median:.4f} | {valid} | {shape} | `{metadata}` | {temporal} |".format(
                seq=row["seq"],
                depth_files=row["depth_files"],
                median=float(row["median_depth_median"]),
                valid=pct(row["median_valid_ratio"]),
                shape=row["shape"],
                metadata=row["metadata_path"],
                temporal="single-frame, no EMA" if row["temporal_smoothing"] == "none" else row["temporal_smoothing"],
            )
        )

    lines.extend([
        "",
        "## Metrics",
        "",
        "| seq | run | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for seq in SEQS:
        for run in ["baseline", "geo_off", "old_rebuilt_default", "depthpro_same"]:
            lines.append("| " + " | ".join(metric_cells(by_seq_run[seq][run])) + " |")

    lines.extend([
        "",
        "## Geo Debug",
        "",
        "| seq | run | geo_valid | avg_conf | fallback | source geo/mixed/kf records | source geo/mixed/kf tracks |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for row in geos:
        if row["run"] not in {"old_rebuilt_default", "depthpro_same"}:
            continue
        lines.append(
            "| {seq} | {run} | {valid} | {conf:.3f} | {fallback} | {gr}/{mr}/{kr} | {gt}/{mt}/{kt} |".format(
                seq=row["seq"],
                run=row["run"],
                valid=pct(row["geo_valid_rate"]),
                conf=float(row.get("avg_conf", 0.0)),
                fallback=pct(row.get("fallback_rate", 0.0)),
                gr=pct(row["source_geo_record_ratio"]),
                mr=pct(row["source_mixed_record_ratio"]),
                kr=pct(row["source_kf_record_ratio"]),
                gt=pct(row["source_geo_track_ratio"]),
                mt=pct(row["source_mixed_track_ratio"]),
                kt=pct(row["source_kf_track_ratio"]),
            )
        )

    lines.extend([
        "",
        "## Delta Vs Current Stable",
        "",
        "| seq | dMOTA | dIDF1 | dIDs | dFP | dFN | dGeoValid | dFallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary:
        lines.append(
            "| {seq} | {dm:.4f} | {di:.4f} | {ids:.0f} | {fp:.0f} | {fn:.0f} | {dg:.4f} | {df:.4f} |".format(
                seq=row["seq"],
                dm=row["d_mota_vs_stable"],
                di=row["d_idf1_vs_stable"],
                ids=row["d_ids_vs_stable"],
                fp=row["d_fp_vs_stable"],
                fn=row["d_fn_vs_stable"],
                dg=row["d_geo_valid_vs_stable"],
                df=row["d_fallback_vs_stable"],
            )
        )

    if stable_wins_mota >= 3 and stable_wins_idf1 >= 3 and stable_wins_ids >= 3:
        verdict = "Depth frontend looks promising enough to keep as a main direction."
    else:
        verdict = "Depth replacement is not enough; bottleneck is more likely pose / K / gate, with 2D GMC still worth an isolated comparator."

    lines.extend([
        "",
        "## Judgment",
        "",
        "- Depth Pro vs current stable: MOTA better on {}/5, IDF1 better on {}/5, IDs lower on {}/5.".format(stable_wins_mota, stable_wins_idf1, stable_wins_ids),
        "- Fallback decreased on {}/5 sequences.".format(fallback_down),
        "- Conclusion: {}".format(verdict),
        "- Next: prioritize pose/K/gate or a 2D GMC comparator before expanding association; do not expand low-score association or lost retrack based on this depth-only test.",
        "",
        "## Artifacts",
        "",
        "- Feasibility CSV: `{}`".format(TABLE_ROOT / "depth_feasibility.csv"),
        "- Depth cache stats CSV: `{}`".format(TABLE_ROOT / "depth_cache_stats.csv"),
        "- Metrics CSV: `{}`".format(TABLE_ROOT / "metrics_depth_frontend_50f.csv"),
        "- Geo debug CSV: `{}`".format(TABLE_ROOT / "geo_debug_depth_frontend_50f.csv"),
        "- Delta CSV: `{}`".format(TABLE_ROOT / "summary_depth_frontend_50f.csv"),
        "- Cache root: `{}`".format(REPORT_ROOT / "cache_depthpro"),
        "- Logs: `{}`".format(LOG_ROOT),
    ])
    report_path = REPORT_ROOT / "geo_depth_frontend_50f_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    feasibility = feasibility_rows()
    depths = depth_rows()
    metrics = metric_rows()
    geos = geo_rows()
    summary = build_summary(metrics, geos)
    write_csv(TABLE_ROOT / "depth_feasibility.csv", feasibility)
    write_csv(TABLE_ROOT / "depth_cache_stats.csv", depths)
    write_csv(TABLE_ROOT / "metrics_depth_frontend_50f.csv", metrics)
    write_csv(TABLE_ROOT / "geo_debug_depth_frontend_50f.csv", geos)
    write_csv(TABLE_ROOT / "summary_depth_frontend_50f.csv", summary)
    (TABLE_ROOT / "metrics_depth_frontend_50f.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (TABLE_ROOT / "geo_debug_depth_frontend_50f.json").write_text(json.dumps(geos, indent=2) + "\n")
    (TABLE_ROOT / "summary_depth_frontend_50f.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = write_report(feasibility, depths, metrics, geos, summary)
    print("report={}".format(report))
    print("metrics={}".format(TABLE_ROOT / "metrics_depth_frontend_50f.csv"))
    print("geo_debug={}".format(TABLE_ROOT / "geo_debug_depth_frontend_50f.csv"))
    print("summary={}".format(TABLE_ROOT / "summary_depth_frontend_50f.csv"))


if __name__ == "__main__":
    main()
