#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_delta_shaping_50f"
LOG_ROOT = REPORT_ROOT / "logs"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]

CONFIGS = {
    "delta_shape_mild": {
        "strength": 0.25,
        "old_top1_push": 0.015,
        "low_leverage_scale": 0.85,
        "max_delta": 0.25,
    },
    "delta_shape_mid": {
        "strength": 0.50,
        "old_top1_push": 0.025,
        "low_leverage_scale": 0.70,
        "max_delta": 0.25,
    },
    "delta_shape_strong": {
        "strength": 0.80,
        "old_top1_push": 0.035,
        "low_leverage_scale": 0.55,
        "max_delta": 0.30,
    },
}


def exp_name(config, seq):
    return "conflict_delta50_{}_{}".format(config, seq)


def run_seq(config, params, seq):
    result_file = (
        PROJECT_ROOT
        / "data/VisDrone2019/test_dev/results"
        / exp_name(config, seq)
        / "{}.txt".format(seq)
    )
    debug_file = LOG_ROOT / config / seq / "conflict_assignment_debug.csv"
    if result_file.exists() and debug_file.exists():
        return
    old_cache = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
    cmd = [
        sys.executable,
        "tools/run_flow_moe_amot_subset.py",
        "--seq", seq,
        "--allow-custom-seqs",
        "--max-frames", "50",
        "--exp-name", exp_name(config, seq),
        "--use-geo-prior",
        "--geo-cache-dir", str(old_cache),
        "--use-conflict-moe",
        "--use-conflict-delta-shaping",
        "--conflict-delta-shape-strength", str(params["strength"]),
        "--conflict-delta-shape-old-top1-push", str(params["old_top1_push"]),
        "--conflict-delta-shape-low-leverage-scale", str(params["low_leverage_scale"]),
        "--conflict-delta-shape-max-delta", str(params["max_delta"]),
        "--flow-moe-debug",
        "--flow-moe-debug-file", str(LOG_ROOT / config / seq / "flow_moe_debug.csv"),
        "--association-debug-file", str(debug_file),
        "--log-level", "WARNING",
    ]
    stdout_path = LOG_ROOT / config / seq / "stdout.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN {}".format(" ".join(cmd)))
    completed = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    stdout_path.write_text(completed.stdout)
    print(completed.stdout[-1200:])
    if completed.returncode != 0:
        raise RuntimeError("failed config={} seq={}".format(config, seq))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_run:
        for config, params in CONFIGS.items():
            for seq in SEQS:
                run_seq(config, params, seq)
    print("report_root={}".format(REPORT_ROOT))


if __name__ == "__main__":
    main()
