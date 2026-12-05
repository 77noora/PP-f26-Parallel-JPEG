#!/usr/bin/env python3
"""Extract JPEG benchmark metrics from encoder logs and verification reports.

Usage:
    python3 scripts/summarize_results.py
    python3 scripts/summarize_results.py --logs logs --output runs/analysis

The script does not re-run any benchmark. It only summarizes existing logs.
"""

import argparse
import csv
import re
from pathlib import Path

ENCODERS = ("cpu", "ours", "gpujpeg")
LOG_RE = re.compile(r"^(cpu|ours|gpujpeg)_(.+)_q(\d+)\.txt$")
VERIFY_RE = re.compile(r"^verify_(.+)_q(\d+)\.txt$")
OWN_TIME_RE = re.compile(r"^encode total\s*:\s*([0-9.]+)\s*ms", re.MULTILINE)
GPUJPEG_TIME_RE = re.compile(r"^Avg w/o 1st Iter:\s*([0-9.]+)\s*ms", re.MULTILINE)
PSNR_RE = re.compile(r"^decode OK\s+size=\S+\s+PSNR=([0-9.]+)\s*dB")
SIZE_RE = re.compile(r"^outputs/(cpu|ours|gpujpeg)_(.+)_q(\d+)\.jpg\s+(\d+)\s+bytes$")

FIELDS = ["dataset", "quality", "encoder", "encode_time_ms",
          "speedup_vs_cpu", "psnr_db", "jpeg_bytes"]


def read_text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def collect_times(log_dir):
    records = {}
    for path in sorted(log_dir.glob("*.txt")):
        match = LOG_RE.fullmatch(path.name)
        if not match:
            continue
        encoder, dataset, q_text = match.groups()
        content = read_text(path)
        timing = GPUJPEG_TIME_RE if encoder == "gpujpeg" else OWN_TIME_RE
        time_match = timing.search(content)
        if not time_match:
            print(f"WARNING: no comparable encode time found in {path}")
            continue
        key = (dataset, int(q_text), encoder)
        records[key] = {"encode_time_ms": float(time_match.group(1))}
    return records


def attach_verification(log_dir, records):
    for path in sorted(log_dir.glob("verify_*.txt")):
        match = VERIFY_RE.fullmatch(path.name)
        if not match:
            continue
        dataset, quality = match.group(1), int(match.group(2))
        last_psnr = None
        for line in read_text(path).splitlines():
            psnr_match = PSNR_RE.match(line)
            if psnr_match:
                last_psnr = float(psnr_match.group(1))
                continue
            size_match = SIZE_RE.match(line)
            if size_match:
                encoder, output_dataset, output_quality, byte_count = size_match.groups()
                key = (dataset, quality, encoder)
                if output_dataset != dataset or int(output_quality) != quality:
                    print(f"WARNING: unexpected filename inside {path}: {line}")
                    continue
                if key in records:
                    records[key]["psnr_db"] = last_psnr
                    records[key]["jpeg_bytes"] = int(byte_count)
                last_psnr = None
    return records


def rows_for_keys(records, selected_keys):
    for dataset, quality, encoder in selected_keys:
        metric = records[(dataset, quality, encoder)]
        cpu = records.get((dataset, quality, "cpu"), {}).get("encode_time_ms")
        current = metric["encode_time_ms"]
        yield {
            "dataset": dataset,
            "quality": quality,
            "encoder": encoder,
            "encode_time_ms": f"{current:.4f}",
            "speedup_vs_cpu": f"{cpu/current:.4f}" if cpu else "",
            "psnr_db": f"{metric['psnr_db']:.2f}" if metric.get("psnr_db") is not None else "",
            "jpeg_bytes": metric.get("jpeg_bytes", ""),
        }


def write_csv(path, records, selected_keys):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows_for_keys(records, selected_keys))
    print(f"Created {path} ({len(selected_keys)} records)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", default="logs", type=Path, help="Input log directory")
    parser.add_argument("--output", default="results", type=Path, help="Output CSV directory")
    args = parser.parse_args()
    if not args.logs.is_dir():
        parser.error(f"log directory does not exist: {args.logs}")

    records = attach_verification(args.logs, collect_times(args.logs))
    ordering = {name: index for index, name in enumerate(ENCODERS)}
    exp1_keys = sorted((key for key in records if key[1] == 75),
                       key=lambda k: (k[0], ordering[k[2]]))
    exp2_keys = sorted((key for key in records
                        if key[0] == "real2048" and key[1] in range(10, 101, 10)
                        and key[2] in ("ours", "gpujpeg")),
                       key=lambda k: (k[1], ordering[k[2]]))

    if exp1_keys:
        write_csv(args.output / "experiment1_q75.csv", records, exp1_keys)
    else:
        print("WARNING: no Quality 75 results found")
    if exp2_keys:
        write_csv(args.output / "experiment2_quality_sweep.csv", records, exp2_keys)
    else:
        print("INFO: no Quality Sweep results yet")

    for key, metric in records.items():
        if "psnr_db" not in metric or "jpeg_bytes" not in metric:
            print(f"WARNING: PSNR or JPEG file size missing for {key}; check verify logs")


if __name__ == "__main__":
    main()
