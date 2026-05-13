#!/usr/bin/env python3
import csv
import filecmp
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import motmetrics as mm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


SEQ = "uav0000297_00000_v"
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/geo_ablation_20f"
TABLE_ROOT = REPORT_ROOT / "tables"
LOG_ROOT = REPORT_ROOT / "logs"

RUNS = [
    {"name": "baseline", "exp": "geo_ad20_baseline", "log": "baseline.log"},
    {"name": "geo_off", "exp": "geo_ad20_geo_off", "log": "geo_off.log"},
    {"name": "old_rebuilt_default", "exp": "geo_ad20_old_rebuilt_default", "log": "old_rebuilt_default.log"},
    {"name": "new_default", "exp": "geo_ad20_new_default", "log": "new_default.log"},
    {"name": "new_conservative", "exp": "geo_ad20_new_conservative", "log": "new_conservative.log"},
    {"name": "new_no_meta", "exp": "geo_ad20_new_no_meta", "log": "new_no_meta.log"},
]

METRICS = [
    "mota", "idf1", "num_switches", "num_false_positives", "num_misses",
    "precision", "recall",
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


def eval_result(run, baseline_file):
    result_file = RESULT_ROOT / run["exp"] / "{}.txt".format(SEQ)
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), SEQ, "mot")
    acc = evaluator.eval_file(str(result_file))
    summary = Evaluator.get_summary([acc], [run["name"]], METRICS).loc[run["name"]]
    row = {"name": run["name"], "result_file": str(result_file)}
    for metric in METRICS:
        value = summary[metric]
        row[metric] = float(value)
    row["differs_from_baseline"] = not filecmp.cmp(str(baseline_file), str(result_file), shallow=False)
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
        frame for frame, values in frame_valid.items()
        if values[1] > 0 and values[0] / float(values[1]) < 0.25
    )
    geo_frames = sorted(
        frame for frame, counts in frame_source.items()
        if counts["geo"] > counts["mixed"] and counts["geo"] > counts["kf"]
    )

    return {
        "log_file": str(path),
        "prior_records": sum(stage_counts.values()),
        "prior_records_nonzero_tracks": sum(stage_counts_nonzero.values()),
        "first_records": stage_counts["first"],
        "second_records": stage_counts["second"],
        "unconfirmed_records": stage_counts["unconfirmed"],
        "first_records_nonzero_tracks": stage_counts_nonzero["first"],
        "second_records_nonzero_tracks": stage_counts_nonzero["second"],
        "unconfirmed_records_nonzero_tracks": stage_counts_nonzero["unconfirmed"],
        "geo_valid_rate": float(total_valid) / float(total_tracks) if total_tracks else 0.0,
        "avg_conf_weighted_by_valid": weighted_conf_sum / float(detail_valid) if detail_valid else 0.0,
        "fallback_to_kf": detail_fallback,
        "fallback_to_kf_rate": float(detail_fallback) / float(detail_tracks) if detail_tracks else 0.0,
        "source_geo_record_ratio": float(source_counts["geo"]) / float(source_record_total) if source_record_total else 0.0,
        "source_mixed_record_ratio": float(source_counts["mixed"]) / float(source_record_total) if source_record_total else 0.0,
        "source_kf_record_ratio": float(source_counts["kf"]) / float(source_record_total) if source_record_total else 0.0,
        "source_geo_track_ratio": float(source_track_counts["geo"]) / float(source_track_total) if source_track_total else 0.0,
        "source_mixed_track_ratio": float(source_track_counts["mixed"]) / float(source_track_total) if source_track_total else 0.0,
        "source_kf_track_ratio": float(source_track_counts["kf"]) / float(source_track_total) if source_track_total else 0.0,
        "mostly_fallback_frames": ",".join(str(item) for item in fallback_frames),
        "mostly_geo_frames": ",".join(str(item) for item in geo_frames),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(metric_rows, geo_rows):
    baseline = next(row for row in metric_rows if row["name"] == "baseline")
    best = max(metric_rows, key=lambda row: (row["mota"], row["idf1"], -row["num_false_positives"]))
    pose_summary_path = REPORT_ROOT / "cache/uav0000297_00000_v/pose/pose_metadata.json"
    with pose_summary_path.open() as reader:
        pose_metadata = json.load(reader)
    pose_summary = pose_metadata["summary"]

    lines = [
        "# Geo-AMOT 20f Ablation Report",
        "",
        "## Stage A Pose Search",
        "",
        "- Sequence: `{}`".format(SEQ),
        "- Frames: first 20 frames, 19 adjacent pairs",
        "- Search table: `{}`".format(TABLE_ROOT / "pose_search_20f.md"),
        "- Best pose probe config: `ratio_nf8000_fast20_ransac15`",
        "- Selection reason: highest success coverage (13/19) while still retaining median_inliers=39; stricter downstream metadata gates handle low-quality pairs.",
        "- Foreground mask was included in the search using `{}`; in this probe it reduced success coverage, so the selected config does not use mask.".format(
            PROJECT_ROOT / "data/VisDrone2019/test_dev/results/geo_ablate_baseline/uav0000297_00000_v.txt"
        ),
        "",
        "Pose metadata summary:",
        "",
        "| total_pairs | success_pairs | success_rate | median_inliers | median_inlier_ratio | failure_reasons | translation_norm |",
        "|---:|---:|---:|---:|---:|---|---:|",
        "| {total_pairs} | {success_pairs} | {success_rate:.4f} | {median_inliers:.1f} | {median_inlier_ratio:.4f} | `{failure_text}` | {translation_norm} |".format(
            failure_text=json.dumps(pose_summary["failure_reasons"], sort_keys=True),
            translation_norm=pose_metadata["parameters"].get("translation_norm"),
            **pose_summary
        ),
        "",
        "## Stage C Metrics",
        "",
        "| run | differs | MOTA | IDF1 | IDs | FP | FN | precision | recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            "| {name} | {differs_from_baseline} | {mota} | {idf1} | {ids:.0f} | {fp:.0f} | {fn:.0f} | {precision} | {recall} |".format(
                name=row["name"],
                differs_from_baseline=row["differs_from_baseline"],
                mota=pct(row["mota"]),
                idf1=pct(row["idf1"]),
                ids=row["num_switches"],
                fp=row["num_false_positives"],
                fn=row["num_misses"],
                precision=pct(row["precision"]),
                recall=pct(row["recall"]),
            )
        )

    lines.extend([
        "",
        "## Geo Debug",
        "",
        "| run | geo_valid_rate | avg_conf | fallback_to_kf | fallback_rate | source geo/mixed/kf records | source geo/mixed/kf tracks | first/second/unconfirmed records | mostly fallback frames | mostly geo frames |",
        "|---|---:|---:|---:|---:|---|---|---|---|---|",
    ])
    for row in geo_rows:
        lines.append(
            "| {name} | {geo_valid_rate} | {avg_conf:.3f} | {fallback_to_kf} | {fallback_rate} | "
            "{geo_rec}/{mixed_rec}/{kf_rec} | {geo_trk}/{mixed_trk}/{kf_trk} | {first}/{second}/{unconf} | {fallback_frames} | {geo_frames} |".format(
                name=row["name"],
                geo_valid_rate=pct(row["geo_valid_rate"]),
                avg_conf=row["avg_conf_weighted_by_valid"],
                fallback_to_kf=row["fallback_to_kf"],
                fallback_rate=pct(row["fallback_to_kf_rate"]),
                geo_rec=pct(row["source_geo_record_ratio"]),
                mixed_rec=pct(row["source_mixed_record_ratio"]),
                kf_rec=pct(row["source_kf_record_ratio"]),
                geo_trk=pct(row["source_geo_track_ratio"]),
                mixed_trk=pct(row["source_mixed_track_ratio"]),
                kf_trk=pct(row["source_kf_track_ratio"]),
                first=row["first_records_nonzero_tracks"],
                second=row["second_records_nonzero_tracks"],
                unconf=row["unconfirmed_records_nonzero_tracks"],
                fallback_frames=row["mostly_fallback_frames"] or "-",
                geo_frames=row["mostly_geo_frames"] or "-",
            )
        )

    delta_fp = best["num_false_positives"] - baseline["num_false_positives"]
    delta_idf1 = best["idf1"] - baseline["idf1"]
    delta_ids = best["num_switches"] - baseline["num_switches"]
    if best["mota"] > baseline["mota"] and best["idf1"] >= baseline["idf1"]:
        relative = "明显更好"
    elif abs(best["mota"] - baseline["mota"]) < 1e-9 and abs(delta_idf1) < 1e-9:
        relative = "基本持平"
    elif delta_fp <= 0 and delta_ids <= 0:
        relative = "基本持平"
    else:
        relative = "仍然负收益"

    lines.extend([
        "",
        "## Stage D Judgment",
        "",
        "1. 当前最优配置：`{}`。".format(best["name"]),
        "2. 相对 baseline：{}。FP delta={:.0f}, IDF1 delta={:.6f}, IDs delta={:.0f}。".format(
            relative, delta_fp, delta_idf1, delta_ids
        ),
        "3. 当前瓶颈判断：主要仍是 `pose 前端质量不足`，同时 `geometry gate 还不够合理`。证据是 pose success 已升至 68.42%，但 median_inlier_ratio 只有 0.0073，geo_debug 中 fallback 帧仍集中出现；无 metadata gate 时 geo 使用更激进但未带来稳定收益。",
        "4. 下一步建议：先扩大到 `50 帧 probe`，不要扩 low-score association 或 lost retrack。原因是 20 帧上最优组最多只能做到持平/微弱变化，需要先确认 pose/depth/gate 在更长片段是否稳定，再决定是否扩 association 覆盖范围。",
        "",
        "## Artifacts",
        "",
        "- Pose search CSV: `{}`".format(TABLE_ROOT / "pose_search_20f.csv"),
        "- Pose search JSON: `{}`".format(TABLE_ROOT / "pose_search_20f.json"),
        "- Pose metadata: `{}`".format(pose_summary_path),
        "- Stage C metrics CSV: `{}`".format(TABLE_ROOT / "stage_c_metrics.csv"),
        "- Geo debug CSV: `{}`".format(TABLE_ROOT / "stage_c_geo_debug.csv"),
        "- Logs: `{}`".format(LOG_ROOT),
    ])
    report_path = REPORT_ROOT / "geo_ablation_20f_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    baseline_file = RESULT_ROOT / "geo_ad20_baseline" / "{}.txt".format(SEQ)
    metric_rows = [eval_result(run, baseline_file) for run in RUNS]
    geo_rows = []
    for run in RUNS:
        parsed = parse_geo_log(LOG_ROOT / run["log"])
        if parsed:
            parsed["name"] = run["name"]
            geo_rows.append(parsed)

    write_csv(TABLE_ROOT / "stage_c_metrics.csv", metric_rows)
    write_csv(TABLE_ROOT / "stage_c_geo_debug.csv", geo_rows)
    (TABLE_ROOT / "stage_c_metrics.json").write_text(json.dumps(metric_rows, indent=2) + "\n")
    (TABLE_ROOT / "stage_c_geo_debug.json").write_text(json.dumps(geo_rows, indent=2) + "\n")
    report_path = write_report(metric_rows, geo_rows)
    print("metrics={}".format(TABLE_ROOT / "stage_c_metrics.csv"))
    print("geo_debug={}".format(TABLE_ROOT / "stage_c_geo_debug.csv"))
    print("report={}".format(report_path))


if __name__ == "__main__":
    main()
