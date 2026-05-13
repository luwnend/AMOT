#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_calibration_50f"
LOG_ROOT = REPORT_ROOT / "logs"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]

CONFIGS = [
    {
        "name": "default",
        "description": "Current Conflict-MoE defaults from 5x50 cross-seq.",
        "reuse_existing": True,
        "params": {},
    },
    {
        "name": "stricter_gate",
        "description": "Narrow ambiguity gate and stricter safe trigger.",
        "params": {
            "conflict_gap_tau": 0.03,
            "conflict_close_tau": 0.02,
            "conflict_min_conf": 0.25,
            "conflict_min_expert_gap": 0.05,
            "conflict_max_alpha": 0.85,
            "conflict_top1_bonus": 0.035,
        },
    },
    {
        "name": "moderate_stronger",
        "description": "Moderate gate with slightly stronger high-confidence correction.",
        "params": {
            "conflict_gap_tau": 0.04,
            "conflict_close_tau": 0.025,
            "conflict_min_conf": 0.20,
            "conflict_min_expert_gap": 0.03,
            "conflict_max_alpha": 1.00,
            "conflict_top1_bonus": 0.05,
        },
    },
    {
        "name": "high_conf_stronger",
        "description": "Keep gate default but only strengthen confident experts.",
        "params": {
            "conflict_gap_tau": 0.05,
            "conflict_close_tau": 0.03,
            "conflict_min_conf": 0.35,
            "conflict_min_expert_gap": 0.05,
            "conflict_max_alpha": 1.10,
            "conflict_top1_bonus": 0.06,
        },
    },
    {
        "name": "relaxed_safe",
        "description": "Slightly relaxed safe trigger with mild correction increase.",
        "params": {
            "conflict_gap_tau": 0.05,
            "conflict_close_tau": 0.03,
            "conflict_min_conf": 0.15,
            "conflict_min_expert_gap": 0.015,
            "conflict_max_alpha": 0.95,
            "conflict_top1_bonus": 0.045,
        },
    },
]


def exp_name(config_name, seq):
    if config_name == "default":
        p = PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / "conflict_cross50_conflict_{}".format(seq)
        if p.exists():
            return "conflict_cross50_conflict_{}".format(seq)
        return "conflict_moe2_conflict_{}".format(seq)
    return "conflict_calib_{}_{}".format(config_name, seq)


def run_config(config, seq):
    name = config["name"]
    if config.get("reuse_existing", False):
        return
    result_file = PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / exp_name(name, seq) / "{}.txt".format(seq)
    debug_file = LOG_ROOT / name / seq / "conflict_assignment_debug.csv"
    if result_file.exists() and debug_file.exists():
        return

    old_cache = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
    cmd = [
        sys.executable,
        "tools/run_flow_moe_amot_subset.py",
        "--seq", seq,
        "--allow-custom-seqs",
        "--max-frames", "50",
        "--exp-name", exp_name(name, seq),
        "--use-geo-prior",
        "--geo-cache-dir", str(old_cache),
        "--use-conflict-moe",
        "--flow-moe-debug",
        "--flow-moe-debug-file", str(LOG_ROOT / name / seq / "flow_moe_debug.csv"),
        "--association-debug-file", str(debug_file),
        "--log-level", "WARNING",
    ]
    for key, value in config["params"].items():
        flag = "--" + key.replace("_", "-")
        cmd.extend([flag, str(value)])
    print("RUN {}".format(" ".join(cmd)))
    completed = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    stdout_path = LOG_ROOT / name / seq / "stdout.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(completed.stdout)
    print(completed.stdout[-1200:])
    if completed.returncode != 0:
        raise RuntimeError("failed config={} seq={}".format(name, seq))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "calibration_configs.json").write_text(
        json.dumps(CONFIGS, indent=2, sort_keys=True) + "\n"
    )
    if not args.skip_run:
        for config in CONFIGS:
            for seq in SEQS:
                run_config(config, seq)
    print("configs={}".format(REPORT_ROOT / "calibration_configs.json"))


if __name__ == "__main__":
    main()
