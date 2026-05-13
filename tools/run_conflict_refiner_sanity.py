#!/usr/bin/env python3
from pathlib import Path

import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, RESULT_ROOT, SEQ_2, diff_files, read_csv_or_empty,
    result_file, run_tracker,
)
from lib.tracking_utils.conflict_debug import ConflictDebugWriter


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_refiner_sanity"


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    debug_paths = []
    for seq in SEQ_2:
        reference = RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)
        off_exp = "conflict_refiner_sanity_off_{}".format(seq)
        all_safe_exp = "conflict_refiner_sanity_all_safe_{}".format(seq)
        off_debug = REPORT_ROOT / "logs" / seq / "off_assignment_debug.csv"
        all_safe_debug = REPORT_ROOT / "logs" / seq / "all_safe_assignment_debug.csv"
        refiner_debug = REPORT_ROOT / "logs" / seq / "all_safe_refiner_debug.csv"
        run_tracker(seq, off_exp, REPORT_ROOT, association_debug_file=off_debug)
        run_tracker(
            seq, all_safe_exp, REPORT_ROOT,
            association_debug_file=all_safe_debug,
            refiner_debug_file=refiner_debug,
            use_refiner=True,
            safe_mode="all_safe",
        )
        for run, exp in [("refiner_off", off_exp), ("refiner_all_safe", all_safe_exp)]:
            row = {"seq": seq, "run": run}
            row.update(diff_files(reference, result_file(exp, seq)))
            rows.append(row)
        debug_paths.append(refiner_debug)

    pd.DataFrame(rows).to_csv(REPORT_ROOT / "diff_check.csv", index=False)
    samples = []
    for path in debug_paths:
        df = read_csv_or_empty(path)
        if not df.empty:
            samples.append(df.head(80))
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(REPORT_ROOT / "debug_sample.csv", index=False)
    else:
        pd.DataFrame(columns=ConflictDebugWriter.FIELDNAMES).to_csv(REPORT_ROOT / "debug_sample.csv", index=False)

    diff = pd.DataFrame(rows)
    all_ok = bool((diff["exact_match"] == 1).all()) if len(diff) else False
    lines = [
        "# Conflict Refiner Sanity Report",
        "",
        "Scope: two representative sequences, first 50 frames. Refiner is default-off and all_safe equivalence only.",
        "",
        "## Diff Check",
        "",
        diff.to_markdown(index=False),
        "",
        "## Result",
        "",
        "- `--use-conflict-refiner` off equals old_rebuilt_default: `{}`".format(
            bool((diff[diff["run"] == "refiner_off"]["exact_match"] == 1).all())),
        "- `--use-conflict-refiner --conflict-refiner-safe-mode all_safe` equals old_rebuilt_default: `{}`".format(
            bool((diff[diff["run"] == "refiner_all_safe"]["exact_match"] == 1).all())),
        "- Overall sanity pass: `{}`".format(all_ok),
    ]
    (REPORT_ROOT / "sanity_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "sanity_report.md"))


if __name__ == "__main__":
    main()
