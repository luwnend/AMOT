#!/usr/bin/env python3
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


REPRESENTATIVE_SEQS = ["uav0000249_02688_v", "uav0000188_00000_v"]
FULL_SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]
SEQ_ROLE = {
    "uav0000249_02688_v": "good",
    "uav0000188_00000_v": "bad",
}

DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
CROSS_REPORT = PROJECT_ROOT / "reports/geo_crossseq_50f"
GMC_REPORT = PROJECT_ROOT / "reports/geo_gmc_50f"
REPORT_ROOT = PROJECT_ROOT / "reports/focused_pose_gate_pack"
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

POSE_VARIANTS = [
    {
        "name": "diag_nomask",
        "label": "diagnostic_nomask",
        "args": [],
        "uses_mask": False,
    },
    {
        "name": "fg_mask",
        "label": "foreground_mask",
        "args": [],
        "uses_mask": True,
    },
    {
        "name": "consistency",
        "label": "mutual_ratio_displacement",
        "args": ["--matcher", "mutual_ratio", "--displacement-mad-scale", "3.0"],
        "uses_mask": False,
    },
    {
        "name": "fg_consistency",
        "label": "foreground_mask_mutual_ratio_displacement",
        "args": ["--matcher", "mutual_ratio", "--displacement-mad-scale", "3.0"],
        "uses_mask": True,
    },
]


def pct(value):
    return "{:.2f}%".format(100.0 * float(value))


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def old_cache_root(seq):
    return CROSS_REPORT / "cache/old_rebuilt_default" / seq


def variant_cache_root(variant, seq):
    return REPORT_ROOT / "cache" / variant / seq


def baseline_result(seq):
    return RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)


def prepare_cache(seq, variant):
    src = old_cache_root(seq)
    dst = variant_cache_root(variant, seq)
    dst.mkdir(parents=True, exist_ok=True)
    intrinsics = src / "intrinsics.json"
    if not intrinsics.is_file():
        raise RuntimeError("Missing intrinsics: {}".format(intrinsics))
    shutil.copy2(str(intrinsics), str(dst / "intrinsics.json"))

    src_depth = src / seq / "depth"
    dst_depth = dst / seq / "depth"
    if src_depth.is_dir() and not dst_depth.is_dir():
        dst_depth.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(str(src_depth), str(dst_depth))
    return dst


def run_cmd(cmd, log_path=None):
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as handle:
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=handle, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if proc.returncode != 0:
        raise RuntimeError("Command failed with code {}: {}".format(proc.returncode, " ".join(cmd)))


def generate_pose(seq, frames, variant, force):
    cache_root = prepare_cache(seq, variant["name"])
    metadata = cache_root / seq / "pose/pose_metadata.json"
    if metadata.is_file() and not force:
        return metadata

    mask_file = baseline_result(seq)
    cmd = [
        sys.executable,
        "tools/generate_pose_cache_cv2.py",
        "--seq",
        seq,
        "--frames",
        str(frames),
        "--cache-root",
        str(cache_root),
        "--diagnostic-mask-results",
        str(mask_file),
        "--mask-score-thresh",
        "0.2",
        "--mask-dilation",
        "0.15",
    ] + list(variant["args"])
    if variant["uses_mask"]:
        cmd.extend(["--mask-results", str(mask_file)])
    run_cmd(cmd, LOG_ROOT / "pose_{}_{}.log".format(seq, variant["name"]))
    return metadata


def metadata_summary(seq, run, path):
    if not path.is_file():
        return {
            "seq": seq,
            "role": SEQ_ROLE.get(seq, "full5"),
            "run": run,
            "metadata": str(path),
            "exists": "False",
        }
    data = json.loads(path.read_text())
    summary = data.get("summary", {})
    total = int(summary.get("total_pairs", 0))
    success = int(summary.get("success_pairs", 0))
    return {
        "seq": seq,
        "role": SEQ_ROLE.get(seq, "full5"),
        "run": run,
        "metadata": str(path),
        "exists": "True",
        "success_pairs": success,
        "total_pairs": total,
        "success_rate": float(success) / float(max(total, 1)),
        "median_inliers": float(summary.get("median_inliers", 0.0)),
        "median_inlier_ratio": float(summary.get("median_inlier_ratio", 0.0)),
        "median_dynamic_overlap_either": float(summary.get("median_dynamic_overlap_either", 0.0)),
        "median_inlier_dynamic_overlap_either": float(summary.get("median_inlier_dynamic_overlap_either", 0.0)),
        "median_grid_coverage": float(summary.get("median_grid_coverage", 0.0)),
        "median_inlier_grid_coverage": float(summary.get("median_inlier_grid_coverage", 0.0)),
        "median_p90_displacement_residual": float(summary.get("median_p90_displacement_residual", 0.0)),
        "failure_reasons": json.dumps(summary.get("failure_reasons", {}), sort_keys=True),
    }


def collect_pose_rows(seqs, frames, force):
    rows = []
    for seq in seqs:
        old_meta = old_cache_root(seq) / seq / "pose/pose_metadata.json"
        rows.append(metadata_summary(seq, "old_stable", old_meta))
        for variant in POSE_VARIANTS:
            path = generate_pose(seq, frames, variant, force)
            rows.append(metadata_summary(seq, variant["name"], path))
    return rows


def run_candidate_tracking(seq, frames, variant_name):
    cache_root = variant_cache_root(variant_name, seq)
    exp_name = "focused_{}_{}".format(variant_name, seq)
    cmd = [
        sys.executable,
        "tools/run_geo_amot_subset.py",
        "--seq",
        seq,
        "--max-frames",
        str(frames),
        "--exp-name",
        exp_name,
        "--use-geo-prior",
        "--geo-cache-dir",
        str(cache_root),
        "--geo-allow-approx-intrinsics",
        "--geo-use-pose-metadata-quality",
        "--geo-adaptive-gate",
        "--geo-adaptive-min-pose-quality",
        "0.10",
        "--geo-adaptive-high-pose-quality",
        "0.70",
        "--geo-adaptive-min-lambda",
        "0.10",
        "--geo-min-conf",
        "0.05",
        "--geo-debug",
        "--log-file",
        str(LOG_ROOT / "track_{}_{}.log".format(seq, variant_name)),
    ]
    run_cmd(cmd, LOG_ROOT / "track_{}_{}_stdout.log".format(seq, variant_name))
    return RESULT_ROOT / exp_name / "{}.txt".format(seq)


def metric_row(seq, run, result_file):
    if not result_file.is_file():
        return None
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {
        "seq": seq,
        "role": SEQ_ROLE.get(seq, "full5"),
        "run": run,
        "result_file": str(result_file),
    }
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def collect_reference_metrics(seqs):
    rows = []
    cross = read_csv(CROSS_REPORT / "tables/metrics_crossseq_50f.csv")
    gmc = read_csv(GMC_REPORT / "tables/metrics_gmc_50f.csv")
    wanted = {"baseline", "geo_off", "old_rebuilt_default"}
    for row in cross:
        if row.get("seq") in seqs and row.get("run") in wanted:
            row = dict(row)
            row["role"] = SEQ_ROLE.get(row["seq"], "full5")
            rows.append(row)
    for row in gmc:
        if row.get("seq") in seqs and row.get("run") == "baseline_gmc":
            row = dict(row)
            row["role"] = SEQ_ROLE.get(row["seq"], "full5")
            rows.append(row)
    return rows


def collect_tracking_rows(seqs, frames, run_tracking, tracking_variant):
    rows = collect_reference_metrics(seqs)
    if not run_tracking:
        return rows
    for seq in seqs:
        result_file = run_candidate_tracking(seq, frames, tracking_variant)
        row = metric_row(seq, "focused_{}_adaptive".format(tracking_variant), result_file)
        if row is not None:
            rows.append(row)
    return rows


def build_delta_rows(metric_rows):
    by_seq = {}
    for row in metric_rows:
        by_seq.setdefault(row["seq"], {})[row["run"]] = row
    rows = []
    for seq, runs in sorted(by_seq.items()):
        base = runs.get("baseline")
        if not base:
            continue
        for run, row in sorted(runs.items()):
            if run == "baseline":
                continue
            rows.append({
                "seq": seq,
                "role": SEQ_ROLE.get(seq, "full5"),
                "run": run,
                "d_mota_vs_baseline": float(row["mota"]) - float(base["mota"]),
                "d_idf1_vs_baseline": float(row["idf1"]) - float(base["idf1"]),
                "d_ids_vs_baseline": float(row["num_switches"]) - float(base["num_switches"]),
                "d_fp_vs_baseline": float(row["num_false_positives"]) - float(base["num_false_positives"]),
                "d_fn_vs_baseline": float(row["num_misses"]) - float(base["num_misses"]),
            })
    return rows


def metric_cells(row):
    return [
        row["seq"],
        row.get("role", ""),
        row["run"],
        pct(row["mota"]),
        pct(row["idf1"]),
        "{:.0f}".format(float(row["num_switches"])),
        "{:.0f}".format(float(row["num_false_positives"])),
        "{:.0f}".format(float(row["num_misses"])),
    ]


def pose_lookup(pose_rows):
    rows = {}
    for row in pose_rows:
        if row.get("exists") == "True":
            rows[(row["seq"], row["run"])] = row
    return rows


def pose_delta_text(rows, seq, candidate, reference="diag_nomask"):
    ref = rows.get((seq, reference))
    cand = rows.get((seq, candidate))
    if not ref or not cand:
        return "missing"
    d_success = float(cand["success_rate"]) - float(ref["success_rate"])
    d_ratio = float(cand["median_inlier_ratio"]) - float(ref["median_inlier_ratio"])
    d_dyn = float(cand["median_dynamic_overlap_either"]) - float(ref["median_dynamic_overlap_either"])
    return "dSuccess={:.2%}, dRatio={:.4f}, dDyn={:.2%}".format(d_success, d_ratio, d_dyn)


def two_seq_positive(rows, candidate):
    for seq in REPRESENTATIVE_SEQS:
        ref = rows.get((seq, "diag_nomask"))
        cand = rows.get((seq, candidate))
        if not ref or not cand:
            return False
        if float(cand["success_rate"]) + 1e-12 < float(ref["success_rate"]):
            return False
        if float(cand["median_inlier_ratio"]) + 1e-12 < float(ref["median_inlier_ratio"]):
            return False
    return True


def write_report(seqs, frames, pose_rows, metric_rows, delta_rows, run_tracking, tracking_variant):
    pose_by = pose_lookup(pose_rows)
    fg_positive = two_seq_positive(pose_by, "fg_mask")
    consistency_positive = two_seq_positive(pose_by, "consistency")
    fg_consistency_positive = two_seq_positive(pose_by, "fg_consistency")
    promote = fg_positive or consistency_positive or fg_consistency_positive

    lines = [
        "# Focused Pose/Gate Research Pack",
        "",
        "Scope: no tracker expansion, no depth replacement, no training. The default lane is two representative sequences; use `--full-5x50` only after a positive two-sequence signal.",
        "",
        "- Good sequence: `uav0000249_02688_v`",
        "- Bad sequence: `uav0000188_00000_v`",
        "- References retained: `baseline`, `geo_off`, `old_rebuilt_default`, `baseline_gmc`.",
        "- Candidate tracking run: `{}`.".format(
            "focused_{}_adaptive".format(tracking_variant) if run_tracking else "not_run"
        ),
        "",
        "## Pose Diagnostics",
        "",
        "| seq | role | run | success | inliers | ratio | dyn overlap | inlier dyn | grid | inlier grid | p90 residual | failures |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in pose_rows:
        if row.get("exists") != "True":
            lines.append("| {} | {} | {} | missing | | | | | | | | |".format(
                row["seq"], row.get("role", ""), row["run"]
            ))
            continue
        lines.append(
            "| {seq} | {role} | {run} | {succ}/{total} ({rate}) | {inl:.1f} | {ratio:.4f} | {dyn:.2%} | {idyn:.2%} | {grid:.2%} | {igrid:.2%} | {res:.1f} | `{fail}` |".format(
                seq=row["seq"],
                role=row["role"],
                run=row["run"],
                succ=row["success_pairs"],
                total=row["total_pairs"],
                rate=pct(row["success_rate"]),
                inl=float(row["median_inliers"]),
                ratio=float(row["median_inlier_ratio"]),
                dyn=float(row["median_dynamic_overlap_either"]),
                idyn=float(row["median_inlier_dynamic_overlap_either"]),
                grid=float(row["median_grid_coverage"]),
                igrid=float(row["median_inlier_grid_coverage"]),
                res=float(row["median_p90_displacement_residual"]),
                fail=row["failure_reasons"],
            )
        )

    lines.extend([
        "",
        "## Tracking References",
        "",
        "| seq | role | run | MOTA | IDF1 | IDs | FP | FN |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in metric_rows:
        lines.append("| " + " | ".join(metric_cells(row)) + " |")

    lines.extend([
        "",
        "## Delta Vs Baseline",
        "",
        "| seq | role | run | dMOTA | dIDF1 | dIDs | dFP | dFN |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in delta_rows:
        lines.append(
            "| {seq} | {role} | {run} | {dm:.4f} | {di:.4f} | {ids:.0f} | {fp:.0f} | {fn:.0f} |".format(
                seq=row["seq"],
                role=row["role"],
                run=row["run"],
                dm=row["d_mota_vs_baseline"],
                di=row["d_idf1_vs_baseline"],
                ids=row["d_ids_vs_baseline"],
                fp=row["d_fp_vs_baseline"],
                fn=row["d_fn_vs_baseline"],
            )
        )

    lines.extend([
        "",
        "## Gate",
        "",
        "Adaptive gate now uses pose metadata quality from inliers, inlier ratio, inlier spatial coverage, and foreground-overlap diagnostics when those fields exist. Missing fields stay neutral, so old caches remain comparable.",
        "",
        "## Two-Sequence Judgment",
        "",
        "- `fg_mask` vs `diag_nomask`: good `{}`, bad `{}`.".format(
            pose_delta_text(pose_by, "uav0000249_02688_v", "fg_mask"),
            pose_delta_text(pose_by, "uav0000188_00000_v", "fg_mask"),
        ),
        "- `consistency` vs `diag_nomask`: good `{}`, bad `{}`.".format(
            pose_delta_text(pose_by, "uav0000249_02688_v", "consistency"),
            pose_delta_text(pose_by, "uav0000188_00000_v", "consistency"),
        ),
        "- `fg_consistency` vs `diag_nomask`: good `{}`, bad `{}`.".format(
            pose_delta_text(pose_by, "uav0000249_02688_v", "fg_consistency"),
            pose_delta_text(pose_by, "uav0000188_00000_v", "fg_consistency"),
        ),
        "- Promote to 5x50 now: `{}`.".format("yes" if promote else "no"),
        "",
        "## Next Rule",
        "",
        "Promote to 5x50 only if the two-sequence candidate improves or ties baseline on both representative sequences without losing the `old_rebuilt_default` and `baseline_gmc` reference context.",
        "",
        "Artifacts: `{}`, `{}`, `{}`.".format(
            TABLE_ROOT / "pose_focused.csv",
            TABLE_ROOT / "metrics_focused.csv",
            TABLE_ROOT / "delta_focused.csv",
        ),
    ])
    report = REPORT_ROOT / "focused_pose_gate_pack_report.md"
    report.write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Focused pose/gate research pack")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--full-5x50", action="store_true",
                        help="run the same package on all five 50-frame sequences")
    parser.add_argument("--run-tracking", action="store_true",
                        help="also run adaptive tracking on the selected candidate cache")
    parser.add_argument("--tracking-variant", default="fg_consistency",
                        choices=[item["name"] for item in POSE_VARIANTS])
    parser.add_argument("--force", action="store_true",
                        help="regenerate pose metadata even if it already exists")
    args = parser.parse_args()

    seqs = FULL_SEQS if args.full_5x50 else REPRESENTATIVE_SEQS
    pose_rows = collect_pose_rows(seqs, args.frames, args.force)
    metric_rows = collect_tracking_rows(seqs, args.frames, args.run_tracking, args.tracking_variant)
    delta_rows = build_delta_rows(metric_rows)

    write_csv(TABLE_ROOT / "pose_focused.csv", pose_rows)
    write_csv(TABLE_ROOT / "metrics_focused.csv", metric_rows)
    write_csv(TABLE_ROOT / "delta_focused.csv", delta_rows)
    (TABLE_ROOT / "pose_focused.json").write_text(json.dumps(pose_rows, indent=2) + "\n")
    (TABLE_ROOT / "metrics_focused.json").write_text(json.dumps(metric_rows, indent=2) + "\n")
    (TABLE_ROOT / "delta_focused.json").write_text(json.dumps(delta_rows, indent=2) + "\n")

    report = write_report(
        seqs,
        args.frames,
        pose_rows,
        metric_rows,
        delta_rows,
        args.run_tracking,
        args.tracking_variant,
    )
    print("report={}".format(report))


if __name__ == "__main__":
    main()
