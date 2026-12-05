# JPEG 於影像壓縮的平行化設計與效能分析

NYCU Parallel Programming (2026 Fall) Final Project — Group 12

| 成員 | 學號 |
|---|---|
| 仲音綺 | 315560008 |
| 楊貽婷 | 314551075 |
| 林均豪 | 315551070 |

8-bit 灰階 Baseline JPEG 編碼器的平行化：GPU（CUDA）負責 DCT＋量化，CPU（OpenMP）以 Restart Markers 將 Entropy Coding 分段平行編碼。在 RTX 3060 與 10 執行緒 CPU 上，8192×8192 影像的整體編碼比序列版快 13.81 倍。

## 資料夾

| 資料夾 | 內容 | 負責人 |
|---|---|---|
| [`Parallelization/`](Parallelization/) | 完整的編碼器（CPU 序列版、OpenMP 版、CUDA＋OpenMP 最終版）、DCT＋量化 kernel 的三個版本、所有平行化實驗與原始數據 | 仲音綺（平行化、整合與實驗）、林均豪（CPU 序列編碼器） |
| [`Related_Work/`](Related_Work/) | GPUJPEG／nvJPEG 架構研究，以及與 GPUJPEG 的效能比較實驗 | 楊貽婷 |

`Related_Work/` 的重測需要用到的自製編碼器，即 `Parallelization/jpeg_encoder/`。

## 快速開始

編譯方式、命令列參數與各項實驗的重現步驟，請見各資料夾內的 README：

- [`Parallelization/README.md`](Parallelization/README.md)
- [`Related_Work/README.md`](Related_Work/README.md)
