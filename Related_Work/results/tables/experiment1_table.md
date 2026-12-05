**Table 5. JPEG Encoder Comparison (RTX 3060, WSL2, Quality 75)**

| Dataset | Encoder | Time (ms) | Speedup | PSNR (dB) | JPEG (KiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| synthetic2048 | CPU Sequential | 46.7580 | 1.00x | 34.06 | 540.5 |
| synthetic2048 | Our CUDA + OpenMP | 4.5780 | 10.21x | 34.06 | 541.0 |
| synthetic2048 | GPUJPEG | 0.6152 | 76.00x | 34.06 | 562.0 |
| real2048 | CPU Sequential | 42.9550 | 1.00x | 40.18 | 360.7 |
| real2048 | Our CUDA + OpenMP | 3.5370 | 12.14x | 40.18 | 361.3 |
| real2048 | GPUJPEG | 0.5891 | 72.92x | 40.18 | 385.3 |
| synthetic8192 | CPU Sequential | 753.8890 | 1.00x | 34.06 | 8635.2 |
| synthetic8192 | Our CUDA + OpenMP | 54.6270 | 13.80x | 34.06 | 8636.5 |
| synthetic8192 | GPUJPEG | 8.3201 | 90.61x | 34.06 | 8980.3 |

Note: Time excludes file I/O. Speedup = CPU Sequential time / encoder time; JPEG size uses 1 KiB = 1024 bytes. Our CUDA + OpenMP uses 10 threads and restart per block-row; GPUJPEG uses restart interval 8 MCUs. Our encoder uses 10 post-warm-up runs; GPUJPEG averages 9 runs after skipping its first iteration.
