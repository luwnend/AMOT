#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path[:0] = ["src", "src/lib"]

import motmetrics as mm
import pandas as pd

from lib.tracking_utils.evaluation import Evaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DEV = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RAW_ANN_DIR = TEST_DEV / "annotations"
PAPER_ANN_DIR = TEST_DEV / "annotations_primary5"
SOURCE_RESULT_DIR = TEST_DEV / "results/save_name"
PAPER_RESULT_DIR = TEST_DEV / "results/save_name_paper_protocol_primary5"
REPORT_DIR = PROJECT_ROOT / "reports/visdrone2019_amot_paper_protocol"
PRIMARY_CATEGORIES = {1, 4, 5, 6, 9}
PRIMARY_CATEGORY_NAMES = "pedestrian, car, van, truck, bus"
SCORE_THRESHOLD = 0.50


def filter_file(src, dst, categories, score_threshold=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open() as reader, dst.open("w") as writer:
        for line in reader:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            category = int(float(parts[7]))
            if category not in categories:
                continue
            if score_threshold is not None and float(parts[6]) < score_threshold:
                continue
            writer.write(line)


def build_protocol_files():
    PAPER_ANN_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    seqs = sorted(path.stem for path in SOURCE_RESULT_DIR.glob("*.txt"))
    for seq in seqs:
        filter_file(RAW_ANN_DIR / f"{seq}.txt", PAPER_ANN_DIR / f"{seq}.txt", PRIMARY_CATEGORIES)
        filter_file(
            SOURCE_RESULT_DIR / f"{seq}.txt",
            PAPER_RESULT_DIR / f"{seq}.txt",
            PRIMARY_CATEGORIES,
            SCORE_THRESHOLD,
        )
    return seqs


def evaluate(seqs):
    accs = []
    sequence_root = TEST_DEV / "sequences"
    for seq in seqs:
        evaluator = Evaluator(str(sequence_root), seq, "mot", annotation_dir=str(PAPER_ANN_DIR))
        accs.append(evaluator.eval_file(str(PAPER_RESULT_DIR / f"{seq}.txt")))
    summary = Evaluator.get_summary(accs, seqs, mm.metrics.motchallenge_metrics)
    return summary


def write_report(summary):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / "summary_save_name_paper_protocol.csv"
    xlsx_path = REPORT_DIR / "summary_save_name_paper_protocol.xlsx"
    report_path = REPORT_DIR / "visdrone2019_amot_paper_protocol_report.md"

    summary.to_csv(csv_path)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary")

    overall = summary.loc["OVERALL"]
    best = summary.drop(index="OVERALL", errors="ignore")["mota"].sort_values(ascending=False).head(5)
    worst = summary.drop(index="OVERALL", errors="ignore")["mota"].sort_values(ascending=True).head(5)

    lines = [
        "# AMOT VisDrone2019 Paper-Protocol Reproduction",
        "",
        "## Protocol",
        "",
        "- Split: `VisDrone2019-MOT-test-dev`",
        "- GT: `annotations_primary5`, generated from raw annotations with categories `{1,4,5,6,9}`",
        f"- Categories: {PRIMARY_CATEGORY_NAMES}",
        f"- Result source: `{SOURCE_RESULT_DIR}`",
        f"- Result filter: category in `{sorted(PRIMARY_CATEGORIES)}`, score >= `{SCORE_THRESHOLD:.2f}`",
        "- Evaluator: AMOT repository motmetrics evaluator",
        "",
        "## Overall",
        "",
        f"- MOTA: `{overall['mota'] * 100:.2f}%`",
        f"- IDF1: `{overall['idf1'] * 100:.2f}%`",
        f"- Recall: `{overall['recall'] * 100:.2f}%`",
        f"- Precision: `{overall['precision'] * 100:.2f}%`",
        f"- FP: `{int(overall['num_false_positives'])}`",
        f"- FN: `{int(overall['num_misses'])}`",
        f"- IDs: `{int(overall['num_switches'])}`",
        f"- GT tracks: `{int(overall['num_unique_objects'])}`",
        "",
        "## Best MOTA Sequences",
        "",
    ]
    for seq, value in best.items():
        row = summary.loc[seq]
        lines.append(f"- `{seq}`: MOTA `{value * 100:.2f}%`, IDF1 `{row['idf1'] * 100:.2f}%`")

    lines.extend(["", "## Worst MOTA Sequences", ""])
    for seq, value in worst.items():
        row = summary.loc[seq]
        lines.append(f"- `{seq}`: MOTA `{value * 100:.2f}%`, IDF1 `{row['idf1'] * 100:.2f}%`")

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Filtered annotations: `{PAPER_ANN_DIR}`",
            f"- Filtered results: `{PAPER_RESULT_DIR}`",
            f"- CSV summary: `{csv_path}`",
            f"- XLSX summary: `{xlsx_path}`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n")
    return report_path, csv_path, xlsx_path


def main():
    seqs = build_protocol_files()
    summary = evaluate(seqs)
    report_path, csv_path, xlsx_path = write_report(summary)
    mh = mm.metrics.create()
    print(
        mm.io.render_summary(
            summary,
            formatters=mh.formatters,
            namemap=mm.io.motchallenge_metric_names,
        )
    )
    print(f"report={report_path}")
    print(f"csv={csv_path}")
    print(f"xlsx={xlsx_path}")


if __name__ == "__main__":
    main()
