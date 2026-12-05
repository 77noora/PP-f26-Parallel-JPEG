| Stage (ms) | Q100 Ours | Q100 GPUJPEG |
|---|---:|---:|
| DCT + Quantization total (Ours) | 1.826 | — |
| Host buffer copies | 1.043 | — |
| H2D | 0.193 | 0.179 |
| Preprocessing | — | 0.063 |
| DCT + Quantization (GPUJPEG) | — | 0.042 |
| CUDA DCT + Quantization kernel (Ours) | 0.108 | — |
| CPU entropy coding | 5.348 | — |
| GPU Huffman coding | — | 0.260 |
| D2H | 0.350 | 0.190 |
| Header / packaging | 0.150 | — |
| Stream formatting | — | 0.136 |
| Total encoding | 7.323 | 0.892 |
| Without H2D / D2H (calculated) | 6.780 | 0.523 |

GPUJPEG stages are averaged across iterations 2–10. Ours reports DCT + Quantization total and nested CUDA timings. Without H2D / D2H subtracts measured transfers from the total. Host copies remain included. Stage timing scopes differ.
