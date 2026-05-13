#!/usr/bin/env python3
import shutil
import sys
import tempfile
from pathlib import Path

sys.path[:0] = ["src", "src/lib"]

import motmetrics as mm

from lib.tracking_utils.evaluation import Evaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "data/VisDrone2019/test_dev/results/save_name"
FILTERED_ROOT = Path("/tmp/amot_eval_filtered")


def main():
    seqs = sorted(path.stem for path in RESULT_DIR.glob("*.txt"))
    metrics = mm.metrics.motchallenge_metrics
    thresholds = [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]

    for threshold in thresholds:
        tmp = Path(tempfile.mkdtemp(prefix="amot_th_"))
        try:
            accs = []
            for seq in seqs:
                out_file = tmp / f"{seq}.txt"
                with (RESULT_DIR / f"{seq}.txt").open() as reader, out_file.open("w") as writer:
                    for line in reader:
                        parts = line.strip().split(",")
                        if len(parts) >= 7 and float(parts[6]) >= threshold:
                            writer.write(line)
                evaluator = Evaluator(str(FILTERED_ROOT / "sequences"), seq, "mot")
                accs.append(evaluator.eval_file(str(out_file)))

            summary = Evaluator.get_summary(accs, seqs, metrics)
            row = summary.loc["OVERALL"]
            print(
                "th={:.2f} mota={:.2f} idf1={:.2f} rcll={:.2f} prcn={:.2f} fp={} fn={} ids={}".format(
                    threshold,
                    row["mota"] * 100,
                    row["idf1"] * 100,
                    row["recall"] * 100,
                    row["precision"] * 100,
                    int(row["num_false_positives"]),
                    int(row["num_misses"]),
                    int(row["num_switches"]),
                )
            )
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
