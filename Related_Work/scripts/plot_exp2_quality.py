#!/usr/bin/env python3
"""Draw Experiment 2 plots: JPEG quality vs time, PSNR, and compressed size.

Run from Related_Work/:
    python3 scripts/plot_exp2_quality.py
    python3 scripts/plot_exp2_quality.py --input results/experiment2_quality_sweep.csv --out-dir runs/figures

Dependency:
    python3 -m pip install matplotlib
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Render figures without a GUI or display server.
import matplotlib.pyplot as plt

ENCODERS = ("ours", "gpujpeg")
LABELS = {"ours": "Our CUDA + OpenMP", "gpujpeg": "GPUJPEG"}
STYLES = {"ours": ("o", "-"), "gpujpeg": ("s", "--")}
FIELDS = {"dataset", "quality", "encoder", "encode_time_ms", "psnr_db", "jpeg_bytes"}


def read_csv(path, dataset):
    results = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for line_no, row in enumerate(reader, start=2):
            if row["dataset"].strip() != dataset:
                continue
            encoder = row["encoder"].strip()
            if encoder not in ENCODERS:
                continue
            quality = int(row["quality"])
            time_ms = float(row["encode_time_ms"])
            psnr_db = float(row["psnr_db"])
            jpeg_bytes = int(row["jpeg_bytes"])
            if not (1 <= quality <= 100 and math.isfinite(time_ms) and time_ms > 0):
                raise ValueError(f"Line {line_no}: invalid quality or encoding time")
            if not (math.isfinite(psnr_db) and jpeg_bytes > 0):
                raise ValueError(f"Line {line_no}: invalid PSNR or size")
            if (quality, encoder) in results:
                raise ValueError(f"Line {line_no}: duplicated quality/encoder pair")
            results[(quality, encoder)] = {
                "time": time_ms,
                "psnr": psnr_db,
                "size_kib": jpeg_bytes / 1024,
            }
    if not results:
        raise ValueError(f"No rows found for dataset {dataset!r}")
    q_ours = {q for q, enc in results if enc == "ours"}
    q_gpu = {q for q, enc in results if enc == "gpujpeg"}
    if q_ours != q_gpu:
        raise ValueError(f"Quality points differ; missing ours: {sorted(q_gpu - q_ours)}, "
                         f"missing GPUJPEG: {sorted(q_ours - q_gpu)}")
    if len(q_ours) < 2:
        raise ValueError("At least two matching quality points are required")
    return results, sorted(q_ours)


def save_chart(out_dir, stem, xvalues, curves, ylabel, title, bottom_zero=False):
    fig, ax = plt.subplots(figsize=(6.7, 4.1))
    for label, values, marker, line_style, *style in curves:
        ax.plot(xvalues, values, marker=marker, linestyle=line_style,
                linewidth=1.8, markersize=5, label=label, **(style[0] if style else {}))
    ax.set(xlabel="JPEG Quality", ylabel=ylabel, title=title)
    ax.set_xticks(xvalues)
    ax.grid(True, alpha=0.25)
    if bottom_zero:
        ax.set_ylim(bottom=0)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        output = out_dir / f"{stem}.{suffix}"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Created {output}")
    plt.close(fig)


def plot_pcie(path, out_dir, qualities, figure_title):
    with path.open(encoding="utf-8", newline="") as handle:
        records = {(int(row["quality"]), row["encoder"]): row for row in csv.DictReader(handle)}
    curves = []
    for encoder, color in zip(ENCODERS, ("tab:blue", "tab:orange")):
        marker = STYLES[encoder][0]
        for column, label, line, face in (
            ("encode_time_ms", "with PCIe", "-", color),
            ("without_pcie_ms", "without PCIe", "--", "none"),
        ):
            values = [float(records[(quality, encoder)][column]) for quality in qualities]
            curves.append((f"{LABELS[encoder]} — {label}", values, marker, line,
                           {"color": color, "markerfacecolor": face}))
    save_chart(out_dir, "quality_vs_encode_time_pcie", qualities, curves,
               "Encoding Time (ms)", figure_title + "Encoding Time", bottom_zero=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/experiment2_quality_sweep.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--dataset", default="real2048")
    parser.add_argument("--pcie-input", type=Path, help="Optional PCIe time CSV from analyze_stages.py")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"CSV file not found: {args.input}")
    try:
        results, qualities = read_csv(args.input, args.dataset)
    except ValueError as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_title = f"{args.dataset}: JPEG Quality vs. "

    time_curves = [
        (LABELS[enc], [results[(q, enc)]["time"] for q in qualities], *STYLES[enc])
        for enc in ENCODERS
    ]
    save_chart(args.out_dir, "quality_vs_encode_time", qualities, time_curves,
               "Encoding Time (ms)", figure_title + "Encoding Time", bottom_zero=True)

    # Draw one PSNR curve when the values coincide at reported precision.
    psnr_equal = all(math.isclose(results[(q, "ours")]["psnr"],
                                     results[(q, "gpujpeg")]["psnr"], abs_tol=1e-9)
                     for q in qualities)
    if psnr_equal:
        psnr_curves = [("Both encoders", [results[(q, "ours")]["psnr"] for q in qualities],
                        "o", "-")]
    else:
        psnr_curves = [
            (LABELS[enc], [results[(q, enc)]["psnr"] for q in qualities], *STYLES[enc])
            for enc in ENCODERS
        ]
    save_chart(args.out_dir, "quality_vs_psnr", qualities, psnr_curves,
               "PSNR (dB)", figure_title + "PSNR")

    size_curves = [
        (LABELS[enc], [results[(q, enc)]["size_kib"] for q in qualities], *STYLES[enc])
        for enc in ENCODERS
    ]
    save_chart(args.out_dir, "quality_vs_jpeg_size", qualities, size_curves,
               "Compressed JPEG Size (KiB)", figure_title + "File Size", bottom_zero=True)

    if args.pcie_input:
        plot_pcie(args.pcie_input, args.out_dir, qualities, figure_title)

    print(f"Done: dataset={args.dataset}, qualities={qualities}")


if __name__ == "__main__":
    main()
