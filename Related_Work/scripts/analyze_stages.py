#!/usr/bin/env python3
"""Rebuild the Quality Sweep PCIe and stage breakdown data from raw logs."""

import argparse
import csv
import re
from pathlib import Path
from statistics import mean

from summarize_results import GPUJPEG_TIME_RE, OWN_TIME_RE

QUALITIES = range(10, 101, 10)
GPU_FIELDS = {
    "h2d_ms": " -Copy To Device",
    "preprocessing_ms": " -Preprocessing",
    "dct_quant_ms": " -DCT & Quantization",
    "huffman_ms": " -Huffman Encoder",
    "d2h_ms": " -Copy From Device",
    "stream_formatting_ms": " -Stream Formatter",
    "bare_ms": "Encode Image Bare",
    "total": "Encode Image",
}
STAGES = {
    "dct_quant_total_ms": "DCT + Quantization total (Ours)",
    "host_copies_ms": "Host buffer copies",
    "h2d_ms": "H2D",
    "preprocessing_ms": "Preprocessing",
    "dct_quant_ms": "DCT + Quantization (GPUJPEG)",
    "kernel_ms": "CUDA DCT + Quantization kernel (Ours)",
    "entropy_ms": "CPU entropy coding",
    "huffman_ms": "GPU Huffman coding",
    "d2h_ms": "D2H",
    "packaging_ms": "Header / packaging",
    "stream_formatting_ms": "Stream formatting",
    "encode_time_ms": "Total encoding",
    "without_pcie_ms": "Without H2D / D2H (calculated)",
}


def timings(log, label):
    pattern = rf"^{re.escape(label)}[ \t]*:[ \t]*([0-9.]+)[ \t]*ms\b"
    return [float(value) for value in re.findall(pattern, log, re.MULTILINE)]


def parse_ours(log):
    return {
        "encode_time_ms": float(OWN_TIME_RE.search(log).group(1)),
        "dct_quant_total_ms": timings(log, "DCT + Quant")[0],
        "host_copies_ms": sum(timings(log, label)[0] for label in (
            "  copy to pinned  (CPU)", "  copy from pinned(CPU)")),
        "h2d_ms": timings(log, "  H2D             (GPU)")[0],
        "kernel_ms": timings(log, "  kernel          (GPU)")[0],
        "d2h_ms": timings(log, "  D2H             (GPU)")[0],
        "entropy_ms": timings(log, "Entropy")[0],
        "packaging_ms": timings(log, "Header/pack")[0],
    }


def parse_gpujpeg(log):
    iterations = re.split(r"^ -\(Re\)initialization:", log, flags=re.MULTILINE)[1:]
    expected = 10
    if len(iterations) != expected:
        raise ValueError(f"expected {expected} GPUJPEG iterations, found {len(iterations)}")
    averages = {}
    for key, label in GPU_FIELDS.items():
        samples = [timings(iteration, label) for iteration in iterations[1:]]
        if any(len(sample) != 1 for sample in samples):
            raise ValueError(f"expected one {label.strip()} timing per measured iteration")
        averages[key] = mean(sample[0] for sample in samples)

    reported = float(GPUJPEG_TIME_RE.search(log).group(1))
    # Independently rounded 4-decimal timing fields can differ by up to 0.0002 ms.
    if abs(reported - averages.pop("total")) > 0.0002:
        raise ValueError("average Encode Image disagrees with Avg w/o 1st Iter")
    bare = reported - averages["h2d_ms"] - averages["d2h_ms"]
    if abs(bare - averages["bare_ms"]) > 0.0002:
        raise ValueError("transfer-subtracted time disagrees with average Encode Image Bare")
    return {"encode_time_ms": reported, **averages}


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: f"{value:.6f}" if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)


def write_table(path, records, qualities):
    columns = [records[(quality, encoder)] for quality in qualities
               for encoder in ("ours", "gpujpeg")]
    labels = [f"Q{row['quality']} {'GPUJPEG' if row['encoder'] == 'gpujpeg' else 'Ours'}"
              for row in columns]
    lines = ["| Stage (ms) | " + " | ".join(labels) + " |",
             "|---|" + "---:|" * len(columns)]
    for key, label in STAGES.items():
        values = [f"{row[key]:.3f}" if key in row else "—" for row in columns]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines.extend(["", "GPUJPEG stages are averaged across iterations 2–10. "
                  "Ours reports DCT + Quantization total and nested CUDA timings. "
                  "Without H2D / D2H subtracts measured transfers from the total. "
                  "Host copies remain included. Stage timing scopes differ."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    records = {}
    for quality in QUALITIES:
        for encoder, parse in (("ours", parse_ours), ("gpujpeg", parse_gpujpeg)):
            path = args.logs / f"{encoder}_real2048_q{quality}.txt"
            try:
                row = parse(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, IndexError, AttributeError) as exc:
                parser.error(f"{path}: incomplete or inconsistent stage timings ({exc})")
            row["without_pcie_ms"] = row["encode_time_ms"] - row["h2d_ms"] - row["d2h_ms"]
            records[(quality, encoder)] = {"quality": quality, "encoder": encoder, **row}

    tables = args.output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fields = ["quality", "encoder", "encode_time_ms", "h2d_ms", "d2h_ms", "without_pcie_ms"]
    write_csv(args.output / "experiment2_pcie.csv", records.values(), fields + ["bare_ms"])
    write_csv(args.output / "experiment2_stages.csv", records.values(), [
        "quality", "encoder", *STAGES, "bare_ms",
    ])
    write_table(tables / "experiment2_q100_stages.md", records, [100])
    write_table(tables / "experiment2_q10_q100_stages.md", records, [10, 100])


if __name__ == "__main__":
    main()
