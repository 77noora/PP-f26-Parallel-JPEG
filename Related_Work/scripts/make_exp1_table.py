#!/usr/bin/env python3
"""Convert Experiment 1 CSV to report-ready Markdown, Word TSV, and LaTeX tables.

Run from Related_Work/:
    python3 scripts/make_exp1_table.py
    python3 scripts/make_exp1_table.py --input results/experiment1_q75.csv --out-dir runs/tables

Only the Python standard library is required.
"""

import argparse
import csv
import math
from pathlib import Path

ENCODERS = ("cpu", "ours", "gpujpeg")
NAMES = {
    "cpu": "CPU Sequential",
    "ours": "Our CUDA + OpenMP",
    "gpujpeg": "GPUJPEG",
}
PREFERRED_DATASETS = ("synthetic2048", "real2048", "synthetic8192")
COLUMNS = ("Dataset", "Encoder", "Time (ms)", "Speedup", "PSNR (dB)", "JPEG (KiB)")
REQUIRED_FIELDS = {"dataset", "quality", "encoder", "encode_time_ms", "psnr_db", "jpeg_bytes"}


def load_results(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        records = {}
        for line_no, row in enumerate(reader, start=2):
            dataset = row["dataset"].strip()
            encoder = row["encoder"].strip()
            quality = int(row["quality"])
            if quality != 75:
                raise ValueError(f"Line {line_no}: expected Quality 75, got {quality}")
            if encoder not in ENCODERS:
                raise ValueError(f"Line {line_no}: unknown encoder {encoder!r}")
            key = (dataset, encoder)
            if key in records:
                raise ValueError(f"Line {line_no}: duplicate row {key}")
            time_ms = float(row["encode_time_ms"])
            psnr = float(row["psnr_db"])
            jpeg_bytes = int(row["jpeg_bytes"])
            if not (math.isfinite(time_ms) and time_ms > 0):
                raise ValueError(f"Line {line_no}: invalid encoding time")
            if not (math.isfinite(psnr) and jpeg_bytes > 0):
                raise ValueError(f"Line {line_no}: invalid PSNR or JPEG size")
            records[key] = (time_ms, psnr, jpeg_bytes)

    if not records:
        raise ValueError("The input CSV contains no experiment rows")
    datasets = list(dict.fromkeys(dataset for dataset, _ in records))
    ordered = [d for d in PREFERRED_DATASETS if d in datasets]
    ordered += sorted(set(datasets) - set(ordered))
    for dataset in ordered:
        for encoder in ENCODERS:
            if (dataset, encoder) not in records:
                raise ValueError(f"Missing {encoder} result for dataset {dataset!r}")
    return records, ordered


def table_rows(records, datasets):
    rows = []
    for dataset in datasets:
        baseline_ms = records[(dataset, "cpu")][0]
        for encoder in ENCODERS:
            time_ms, psnr_db, jpeg_bytes = records[(dataset, encoder)]
            rows.append((
                dataset,
                NAMES[encoder],
                f"{time_ms:.4f}",
                f"{baseline_ms / time_ms:.2f}x",
                f"{psnr_db:.2f}",
                f"{jpeg_bytes / 1024:.1f}",
            ))
    return rows


def write_markdown(path, rows):
    lines = [
        "**Table 5. JPEG Encoder Comparison (RTX 3060, WSL2, Quality 75)**",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join(["---", "---", "---:", "---:", "---:", "---:"]) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    lines += [
        "",
        "Note: Time excludes file I/O. Speedup = CPU Sequential time / encoder time; "
        "JPEG size uses 1 KiB = 1024 bytes. Our CUDA + OpenMP uses 10 threads "
        "and restart per block-row; GPUJPEG uses restart interval 8 MCUs. "
        "Our encoder uses 10 post-warm-up runs; GPUJPEG averages 9 runs after skipping its first iteration.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def escape_latex(text):
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def write_latex(path, rows):
    lines = [
        r"% Wide table for a two-column ACM-style paper.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{JPEG encoder comparison on RTX 3060 (WSL2, Quality 75).}",
        r"\label{tab:jpeg-encoder-comparison}",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        " & ".join(escape_latex(x) for x in COLUMNS) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(escape_latex(x) for x in row) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/experiment1_q75.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"CSV file not found: {args.input}")
    try:
        records, datasets = load_results(args.input)
    except ValueError as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = table_rows(records, datasets)
    paths = {
        "Markdown": args.out_dir / "experiment1_table.md",
        "Word TSV": args.out_dir / "experiment1_table.tsv",
        "LaTeX": args.out_dir / "experiment1_table.tex",
    }
    write_markdown(paths["Markdown"], rows)
    write_tsv(paths["Word TSV"], rows)
    write_latex(paths["LaTeX"], rows)
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    print(f"Done: {len(datasets)} datasets, {len(rows)} encoder results")


if __name__ == "__main__":
    main()
