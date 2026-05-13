#!/usr/bin/env python3
import shutil
import sys
import tempfile
from pathlib import Path

sys.path[:0] = ["src", "src/lib"]

import motmetrics as mm

from lib.tracking_utils.evaluation import Evaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = PROJECT_ROOT / "data/VisDrone2019/test_dev/annotations"
RESULT_DIR = PROJECT_ROOT / "data/VisDrone2019/test_dev/results/save_name"

PROTOCOLS = {
    "primary_5": {1, 4, 5, 6, 9},
    "vehicles_4": {4, 5, 6, 9},
    "car_only": {4},
    "official_10_targets": set(range(1, 11)),
}

THRESHOLDS = [0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5]


def filter_file(src, dst, categories, threshold=None):
    with src.open() as reader, dst.open("w") as writer:
        for line in reader:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            category = int(float(parts[7]))
            if category not in categories:
                continue
            if threshold is not None and float(parts[6]) < threshold:
                continue
            writer.write(line)


def evaluate(protocol_name, categories, threshold):
    tmp = Path(tempfile.mkdtemp(prefix=f"amot_{protocol_name}_"))
    try:
        ann_tmp = tmp / "annotations"
        seq_tmp = tmp / "sequences"
        res_tmp = tmp / "results"
        ann_tmp.mkdir()
        seq_tmp.mkdir()
        res_tmp.mkdir()

        seqs = sorted(path.stem for path in RESULT_DIR.glob("*.txt"))
        for seq in seqs:
            filter_file(ANN_DIR / f"{seq}.txt", ann_tmp / f"{seq}.txt", categories)
            filter_file(RESULT_DIR / f"{seq}.txt", res_tmp / f"{seq}.txt", categories, threshold)

        accs = []
        for seq in seqs:
            evaluator = Evaluator(str(seq_tmp), seq, "mot")
            accs.append(evaluator.eval_file(str(res_tmp / f"{seq}.txt")))

        summary = Evaluator.get_summary(accs, seqs, mm.metrics.motchallenge_metrics)
        return summary.loc["OVERALL"]
    finally:
        shutil.rmtree(tmp)


def main():
    print("protocol,th,mota,idf1,recall,precision,fp,fn,ids")
    for protocol_name, categories in PROTOCOLS.items():
        best = None
        for threshold in THRESHOLDS:
            row = evaluate(protocol_name, categories, threshold)
            values = (
                protocol_name,
                threshold,
                row["mota"] * 100,
                row["idf1"] * 100,
                row["recall"] * 100,
                row["precision"] * 100,
                int(row["num_false_positives"]),
                int(row["num_misses"]),
                int(row["num_switches"]),
            )
            print("{},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{},{},{}".format(*values))
            if best is None or values[2] > best[2]:
                best = values
        print("BEST,{},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{},{},{}".format(*best))


if __name__ == "__main__":
    main()
