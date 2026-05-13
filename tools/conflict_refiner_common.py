#!/usr/bin/env python3
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]
SEQ_2 = ["uav0000249_02688_v", "uav0000188_00000_v"]
SEQ_5 = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]


def old_cache(seq):
    return PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq


def result_file(exp_name, seq):
    return RESULT_ROOT / exp_name / "{}.txt".format(seq)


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
    print(completed.stdout[-1200:])
    if completed.returncode != 0:
        raise RuntimeError("command failed: {}".format(" ".join(str(item) for item in cmd)))


def run_tracker(seq, exp_name, report_root, association_debug_file=None,
                refiner_debug_file=None, use_conflict=False, use_refiner=False,
                safe_mode="strict", ablation="full", min_cost_gain=None,
                max_changes=None, protect_high_conf=True, disable_safety=False,
                use_cost_refiner=False, cost_refiner_debug_file=None,
                cost_expert_mode="full", use_motion_moe=False,
                motion_moe_mode="full", motion_moe_debug_file=None,
                motion_moe_probe_flow=False, use_stage_aware=False,
                stage_aware_debug_file=None, stage_aware_stages=None,
                stage_aware_enable_second=False,
                stage_aware_enable_unconfirmed=False,
                stage_aware_use_flow_cue=False,
                extra_flags=None, force=False):
    out_file = result_file(exp_name, seq)
    if out_file.exists() and not force:
        return out_file
    if force:
        for path in (association_debug_file, refiner_debug_file, cost_refiner_debug_file,
                     motion_moe_debug_file, stage_aware_debug_file):
            if path is not None:
                path = Path(path)
                if path.exists():
                    path.unlink()

    cmd = [
        sys.executable,
        "tools/run_flow_moe_amot_subset.py",
        "--seq", seq,
        "--allow-custom-seqs",
        "--max-frames", "50",
        "--exp-name", exp_name,
        "--no-flow-moe",
        "--use-geo-prior",
        "--geo-cache-dir", str(old_cache(seq)),
        "--log-level", "WARNING",
    ]
    if use_conflict:
        cmd.append("--use-conflict-moe")
    if use_cost_refiner:
        cmd.extend([
            "--use-conflict-cost-refiner",
            "--conflict-cost-expert-mode", cost_expert_mode,
        ])
        if cost_refiner_debug_file is not None:
            cmd.extend([
                "--conflict-cost-refiner-debug",
                "--conflict-cost-refiner-debug-file", str(cost_refiner_debug_file),
            ])
    if use_motion_moe:
        cmd.extend([
            "--use-motion-source-moe",
            "--motion-moe-mode", motion_moe_mode,
        ])
        if motion_moe_debug_file is not None:
            cmd.extend([
                "--motion-moe-debug",
                "--motion-moe-debug-file", str(motion_moe_debug_file),
            ])
        if motion_moe_probe_flow:
            cmd.append("--motion-moe-probe-flow")
    if use_stage_aware:
        cmd.append("--use-stage-aware-conflict-moe")
        if stage_aware_debug_file is not None:
            cmd.extend([
                "--stage-aware-conflict-debug",
                "--stage-aware-conflict-debug-file", str(stage_aware_debug_file),
            ])
        if stage_aware_stages is not None:
            cmd.extend(["--stage-aware-stages", str(stage_aware_stages)])
        if stage_aware_enable_second:
            cmd.append("--stage-aware-enable-second")
        if stage_aware_enable_unconfirmed:
            cmd.append("--stage-aware-enable-unconfirmed")
        if stage_aware_use_flow_cue:
            cmd.append("--stage-aware-use-flow-cue")
    if use_refiner:
        cmd.extend([
            "--use-conflict-refiner",
            "--conflict-refiner-safe-mode", safe_mode,
            "--conflict-refiner-ablation", ablation,
        ])
        if refiner_debug_file is not None:
            cmd.extend(["--conflict-refiner-debug", "--conflict-refiner-debug-file", str(refiner_debug_file)])
    if min_cost_gain is not None:
        cmd.extend(["--conflict-refiner-min-cost-gain", str(min_cost_gain)])
    if max_changes is not None:
        cmd.extend(["--conflict-refiner-max-changes-per-frame", str(max_changes)])
    if not protect_high_conf:
        cmd.append("--no-conflict-refiner-protect-high-confidence")
    if disable_safety:
        cmd.append("--conflict-refiner-disable-safety")
    if association_debug_file is not None:
        cmd.extend(["--association-debug-file", str(association_debug_file)])
    if extra_flags:
        cmd.extend(extra_flags)

    run_cmd(cmd, report_root / "logs" / exp_name / "{}_stdout.log".format(seq))
    return out_file


def eval_row(seq, run, exp_name):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    path = result_file(exp_name, seq)
    acc = evaluator.eval_file(str(path))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {"seq": seq, "run": run, "exp_name": exp_name, "result_file": str(path)}
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def sha256_file(path):
    path = Path(path)
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def diff_files(reference, candidate):
    reference = Path(reference)
    candidate = Path(candidate)
    ref_text = reference.read_text().splitlines() if reference.exists() else []
    cand_text = candidate.read_text().splitlines() if candidate.exists() else []
    first_diff = ""
    for idx, (left, right) in enumerate(zip(ref_text, cand_text), start=1):
        if left != right:
            first_diff = "line {}".format(idx)
            break
    if not first_diff and len(ref_text) != len(cand_text):
        first_diff = "line_count"
    return {
        "reference_file": str(reference),
        "candidate_file": str(candidate),
        "reference_sha256": sha256_file(reference),
        "candidate_sha256": sha256_file(candidate),
        "exact_match": int(ref_text == cand_text),
        "reference_lines": len(ref_text),
        "candidate_lines": len(cand_text),
        "first_diff": first_diff,
    }


def read_csv_or_empty(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def assignment_delta(old_debug, run_debug, seq, run):
    old = read_csv_or_empty(old_debug)
    cur = read_csv_or_empty(run_debug)
    if old.empty or cur.empty:
        return pd.DataFrame([{
            "seq": seq,
            "run": run,
            "common_rows": 0,
            "assignment_changed": 0,
            "first_assignment_changed": 0,
        }])
    key = ["frame", "cls_id", "stage", "track_id"]
    old_cols = key + ["matched", "assigned_det_index"]
    cur_cols = key + ["matched", "assigned_det_index"]
    merged = pd.merge(old[old_cols], cur[cur_cols], on=key, suffixes=("_old", "_run"))
    merged["assignment_changed"] = (
        (merged["matched_old"] != merged["matched_run"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_run"])
    ).astype(int)
    merged["seq"] = seq
    merged["run"] = run
    return merged


def summarize_assignment_delta(delta):
    if delta.empty:
        return pd.DataFrame()
    if "common_rows" in delta.columns:
        return delta
    return delta.groupby(["seq", "run"]).agg(
        common_rows=("assignment_changed", "size"),
        assignment_changed=("assignment_changed", "sum"),
        first_assignment_changed=("assignment_changed", lambda s: int(delta.loc[s.index][delta.loc[s.index, "stage"] == "first"]["assignment_changed"].sum())),
    ).reset_index()


def concat_existing(paths):
    frames = []
    for path in paths:
        df = read_csv_or_empty(path)
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def safety_summary(debug_df):
    if debug_df.empty:
        return pd.DataFrame(columns=["seq", "run", "accepted", "reject_reason", "count"])
    cols = ["seq", "run", "accepted", "reject_reason"]
    for col in cols:
        if col not in debug_df.columns:
            debug_df[col] = ""
    return debug_df.groupby(cols).size().reset_index(name="count")


def write_rows(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
