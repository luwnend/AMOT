#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, RESULT_ROOT, SEQ_2, diff_files, read_csv_or_empty,
    result_file, run_tracker,
)
from lib.tracking_utils.conflict_debug import ConflictCostDebugWriter


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_cost_refiner_sanity"


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    debug_paths = []
    for seq in SEQ_2:
        reference = RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)
        off_exp = "conflict_cost_refiner_sanity_off_{}".format(seq)
        safe_exp = "conflict_cost_refiner_sanity_safe_only_{}".format(seq)
        off_debug = REPORT_ROOT / "logs" / seq / "off_assignment_debug.csv"
        safe_debug = REPORT_ROOT / "logs" / seq / "safe_only_assignment_debug.csv"
        cost_debug = REPORT_ROOT / "logs" / seq / "safe_only_cost_debug.csv"

        run_tracker(seq, off_exp, REPORT_ROOT, association_debug_file=off_debug, force=True)
        run_tracker(
            seq, safe_exp, REPORT_ROOT,
            association_debug_file=safe_debug,
            use_cost_refiner=True,
            cost_refiner_debug_file=cost_debug,
            cost_expert_mode="safe_only",
            force=True,
        )

        for run, exp in [("cost_refiner_off", off_exp), ("cost_refiner_safe_only", safe_exp)]:
            row = {"seq": seq, "run": run}
            row.update(diff_files(reference, result_file(exp, seq)))
            rows.append(row)
        debug_paths.append(cost_debug)

    diff = pd.DataFrame(rows)
    diff.to_csv(REPORT_ROOT / "diff_check.csv", index=False)

    samples = []
    for path in debug_paths:
        df = read_csv_or_empty(path)
        if not df.empty:
            samples.append(df.head(80))
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(REPORT_ROOT / "debug_sample.csv", index=False)
    else:
        pd.DataFrame(columns=ConflictCostDebugWriter.FIELDNAMES).to_csv(
            REPORT_ROOT / "debug_sample.csv", index=False)

    off_ok = bool((diff[diff["run"] == "cost_refiner_off"]["exact_match"] == 1).all())
    safe_ok = bool((diff[diff["run"] == "cost_refiner_safe_only"]["exact_match"] == 1).all())
    all_ok = bool((diff["exact_match"] == 1).all()) if len(diff) else False
    lines = [
        "# Conflict-MoE Cost Refiner Sanity Report",
        "",
        "Scope: two representative sequences, first 50 frames. This checks default-off and `safe_only` equivalence only.",
        "",
        "## Diff Check",
        "",
        diff.to_markdown(index=False),
        "",
        "## Result",
        "",
        "- `--use-conflict-cost-refiner` off equals old_rebuilt_default: `{}`".format(off_ok),
        "- `--use-conflict-cost-refiner --conflict-cost-expert-mode safe_only` equals old_rebuilt_default: `{}`".format(safe_ok),
        "- Overall sanity pass: `{}`".format(all_ok),
    ]
    (REPORT_ROOT / "sanity_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "sanity_report.md"))


if __name__ == "__main__":
    main()
