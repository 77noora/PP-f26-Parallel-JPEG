| Stage (ms) | Q10 Ours | Q10 GPUJPEG | Q100 Ours | Q100 GPUJPEG |
|---|---:|---:|---:|---:|
| DCT + Quantization total (Ours) | 1.615 | — | 1.826 | — |
| Host buffer copies | 0.899 | — | 1.043 | — |
| H2D | 0.185 | 0.173 | 0.193 | 0.179 |
| Preprocessing | — | 0.054 | — | 0.063 |
| DCT + Quantization (GPUJPEG) | — | 0.042 | — | 0.042 |
| CUDA DCT + Quantization kernel (Ours) | 0.106 | — | 0.108 | — |
| CPU entropy coding | 0.653 | — | 5.348 | — |
| GPU Huffman coding | — | 0.136 | — | 0.260 |
| D2H | 0.348 | 0.053 | 0.350 | 0.190 |
| Header / packaging | 0.005 | — | 0.150 | — |
| Stream formatting | — | 0.045 | — | 0.136 |
| Total encoding | 2.272 | 0.525 | 7.323 | 0.892 |
| Without H2D / D2H (calculated) | 1.739 | 0.299 | 6.780 | 0.523 |

GPUJPEG stages are averaged across iterations 2–10. Ours reports DCT + Quantization total and nested CUDA timings. Without H2D / D2H subtracts measured transfers from the total. Host copies remain included. Stage timing scopes differ.
