import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import motmetrics as mm
import pandas as pd


PROJECT_ROOT = Path("/home/pc1/AMOT/AMOT")
SRC_ROOT = PROJECT_ROOT / "src"
RESULT_DIR = PROJECT_ROOT / "data/VisDrone2019/test_dev/results/save_name"
OUTPUT_DIR = PROJECT_ROOT / "data/VisDrone2019/test_dev/outputs/save_name"
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev/sequences"
REPORT_DIR = PROJECT_ROOT / "reports/visdrone2019_amot"
VIDEO_DIR = REPORT_DIR / "videos"

sys.path.insert(0, str(SRC_ROOT))
import _init_paths  # noqa: E402,F401
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


def metric_value(row, name):
    value = row[name]
    if pd.isna(value):
        return ""
    if name in {"idf1", "idp", "idr", "recall", "precision", "mota"}:
        return f"{value * 100:.1f}%"
    if name == "motp":
        return f"{value:.3f}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def build_summary():
    result_files = sorted(p for p in RESULT_DIR.glob("*.txt"))
    seqs = [p.stem for p in result_files]
    accs = []
    for seq, result_file in zip(seqs, result_files):
        evaluator = Evaluator(str(DATA_ROOT), seq, "mot")
        accs.append(evaluator.eval_file(str(result_file)))

    metrics = mm.metrics.motchallenge_metrics
    summary = Evaluator.get_summary(accs, seqs, metrics)
    return summary


def write_videos(sequences, fps=20):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    created = []
    for seq in sequences:
        frame_dir = OUTPUT_DIR / seq
        frames = sorted(frame_dir.glob("*.jpg"))
        if not frames:
            continue

        first = cv2.imread(str(frames[0]))
        if first is None:
            continue
        height, width = first.shape[:2]
        video_path = VIDEO_DIR / f"{seq}_amot.mp4"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
        writer.release()
        created.append((seq, video_path, len(frames), width, height, fps))
    return created


def write_report(summary, videos):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = REPORT_DIR / "summary_save_name.csv"
    summary_xlsx = REPORT_DIR / "summary_save_name.xlsx"
    report_path = REPORT_DIR / "visdrone2019_amot_report.md"

    summary.to_csv(summary_csv)
    with pd.ExcelWriter(summary_xlsx, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary")

    overall = summary.loc["OVERALL"]
    columns = [
        "idf1",
        "idp",
        "idr",
        "recall",
        "precision",
        "mota",
        "motp",
        "num_false_positives",
        "num_misses",
        "num_switches",
        "num_fragmentations",
    ]

    seq_summary = summary.drop(index="OVERALL", errors="ignore")
    best_mota = seq_summary["mota"].sort_values(ascending=False).head(3)
    worst_mota = seq_summary["mota"].sort_values(ascending=True).head(3)

    lines = []
    lines.append("# AMOT VisDrone2019-MOT Test-Dev Report")
    lines.append("")
    lines.append(f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("- Environment: `DAMOT`")
    lines.append("- Model: `/home/pc1/AMOT/AMOT/models/visdrone.pth`")
    lines.append("- Dataset: `/home/pc1/AMOT/AMOT/data/VisDrone2019/test_dev`")
    lines.append("- Result files: `/home/pc1/AMOT/AMOT/data/VisDrone2019/test_dev/results/save_name`")
    lines.append("- Visualization frames: `/home/pc1/AMOT/AMOT/data/VisDrone2019/test_dev/outputs/save_name`")
    lines.append("- Runtime from AMOT log: `291.85 seconds`, `22.73 FPS`")
    lines.append("")
    lines.append("## Overall Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for col in columns:
        lines.append(f"| {col} | {metric_value(overall, col)} |")
    lines.append("")
    lines.append("## Best MOTA Sequences")
    lines.append("")
    lines.append("| Sequence | MOTA | IDF1 | Recall | Precision |")
    lines.append("|---|---:|---:|---:|---:|")
    for seq, _ in best_mota.items():
        row = summary.loc[seq]
        lines.append(
            f"| {seq} | {metric_value(row, 'mota')} | {metric_value(row, 'idf1')} | "
            f"{metric_value(row, 'recall')} | {metric_value(row, 'precision')} |"
        )
    lines.append("")
    lines.append("## Lowest MOTA Sequences")
    lines.append("")
    lines.append("| Sequence | MOTA | IDF1 | Recall | Precision |")
    lines.append("|---|---:|---:|---:|---:|")
    for seq, _ in worst_mota.items():
        row = summary.loc[seq]
        lines.append(
            f"| {seq} | {metric_value(row, 'mota')} | {metric_value(row, 'idf1')} | "
            f"{metric_value(row, 'recall')} | {metric_value(row, 'precision')} |"
        )
    lines.append("")
    lines.append("## Visualization Videos")
    lines.append("")
    lines.append("| Sequence | Frames | Resolution | FPS | File |")
    lines.append("|---|---:|---:|---:|---|")
    for seq, path, frames, width, height, fps in videos:
        lines.append(f"| {seq} | {frames} | {width}x{height} | {fps} | `{path}` |")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(f"- Markdown report: `{report_path}`")
    lines.append(f"- CSV summary: `{summary_csv}`")
    lines.append(f"- XLSX summary: `{summary_xlsx}`")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path, summary_csv, summary_xlsx


def main():
    summary = build_summary()
    videos = write_videos(
        [
            "uav0000077_00720_v",
            "uav0000120_04775_v",
            "uav0000297_02761_v",
        ]
    )
    report_path, summary_csv, summary_xlsx = write_report(summary, videos)
    print(f"report={report_path}")
    print(f"csv={summary_csv}")
    print(f"xlsx={summary_xlsx}")
    for _, path, _, _, _, _ in videos:
        print(f"video={path}")


if __name__ == "__main__":
    main()
