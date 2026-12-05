# JPEG 平行編碼效能比較

NYCU 2026 平行程式設計期末專題第 12 組的 Related Work benchmark。本目錄包含 GPUJPEG／nvJPEG 的架構研究，以及自製 JPEG 編碼器與 GPUJPEG 的效能比較、實驗驗證與結果分析。  

自製 CPU 與 CUDA + OpenMP 編碼器由組員實作，原始碼位於 [`Parallelization/jpeg_encoder/`](../Parallelization/jpeg_encoder/)。  

## 編碼架構

| 編碼器 | DCT／量化 | Entropy coding 與 JPEG 組裝 |
|---|---|---|
| CPU 序列版 | CPU | 在 CPU 序列編碼，無 Restart Markers |
| 自製 CUDA + OpenMP | GPU | 將量化後的 `int16` 係數傳回 CPU，用 10 個 OpenMP 執行緒動態分配 restart segments，每個 block row 一段 |
| CESNET GPUJPEG | GPU | 啟用 Restart Markers 時在 GPU 平行執行 Huffman coding，將壓縮資料與段落資訊傳回 CPU 組裝 JPEG |

nvJPEG 提供 GPU 加速 JPEG 編解碼 API、記憶體管理及 CUDA Stream 介面，在本專題中用於架構研究。實測採用上表的三種編碼器。[NVIDIA nvJPEG 文件](https://docs.nvidia.com/cuda/nvjpeg/index.html)

## 實驗環境與資料

原始量測使用 WSL2／Ubuntu 24.04、Intel Core i5-13400F、RTX 3060 12 GB（`sm_86`）、CUDA Toolkit 12.8、GCC 13.3 和 CMake 3.28.3。GPUJPEG 採 Release build，固定 commit 為 `4bc73e16de2d148111d0ac22d6ea84f83bde4e5c`。[環境紀錄](logs/environment.txt) · [GPUJPEG commit](logs/gpujpeg_commit.txt)

| 共用輸入 | 來源 |
|---|---|
| `inputs/synthetic2048.pgm` | 固定種子的合成灰階圖，2048 × 2048 |
| `inputs/synthetic8192.pgm` | 固定種子的合成灰階圖，8192 × 8192 |
| `inputs/real2048.pgm` | 原始實驗使用的實景照片灰階 PGM，2048 × 2048 |

三種編碼器共用相同的 8-bit PGM。`inputs/real_photo.jpg` 是手機拍攝的原始照片，重新執行實驗時直接使用既有的 PGM。本目錄保留原始照片、實驗輸入 PGM、輸出 JPEG、完整量測日誌及驗證資料，以利實驗重現與結果分析。  

`outputs/` 保存歷史 JPEG，`logs/` 保存原始量測、解碼驗證及環境紀錄，`results/` 保存 CSV、表格與圖，`scripts/` 保存重現腳本。

## Experiment 1 · 三種編碼器，Q75

| 輸入 | CPU 序列版 | CUDA + OpenMP | GPUJPEG |
|---|---:|---:|---:|
| Synthetic 2048 × 2048 | 46.758 ms | 4.578 ms（10.21×） | 0.6152 ms（76.00×） |
| Real 2048 × 2048 | 42.955 ms | 3.537 ms（12.14×） | 0.5891 ms（72.92×） |
| Synthetic 8192 × 8192 | 753.889 ms | 54.627 ms（13.80×） | 8.3201 ms（90.61×） |

加速比以同一輸入的 CPU 序列編碼時間為分子。GPUJPEG 的編碼時間約為自製平行版的 1/6 至 1/7.4。每個輸入的三種輸出 PSNR 在小數點後兩位一致，JPEG 大小仍有差異。[完整 Table 5](results/tables/experiment1_table.md) · [CSV](results/experiment1_q75.csv)

自製編碼器於正式量測前先進行暖機，使用 `--runs 10` 取 10 次編碼的平均時間（`encode total`）。GPUJPEG 固定 `--restart=8`，共執行 10 次，排除第一次迭代後取其餘 9 次的平均時間（`Avg w/o 1st Iter`）。  

兩者的計時均排除檔案 I/O。驗證工具檢查 JPEG 解碼後的影像尺寸並計算 PSNR，實驗腳本另行記錄輸出檔案大小。  

## Experiment 2 · Quality Sweep，Q10–Q100

固定 Real 2048 灰階圖，以 10 為步長比較自製平行版與 GPUJPEG。自製版使用 `--restart row --sched dynamic`。GPUJPEG 使用原始實驗的自動 restart 設定，在此灰階輸入上選用 8 MCUs。重複次數與計時欄位沿用 Experiment 1。[Quality Sweep CSV](results/experiment2_quality_sweep.csv)

![JPEG Quality 與編碼時間，包含實測總時間及扣除 H2D 和 D2H 的曲線](results/figures/quality_vs_encode_time_pcie.png)

隨著 JPEG Quality 提高，兩種編碼器的 PSNR 與輸出檔案大小均呈上升趨勢。自製平行版的編碼時間整體呈上升趨勢，尤其在 Q100 時明顯增加；GPUJPEG 的編碼時間則相對穩定。為進一步分析兩者的效能差異，以下將總編碼時間拆解為資料傳輸與各編碼階段的執行時間。  

[原始編碼時間](results/figures/quality_vs_encode_time.png) · [PSNR](results/figures/quality_vs_psnr.png) · [JPEG 大小](results/figures/quality_vs_jpeg_size.png) · [PCIe 曲線 CSV](results/experiment2_pcie.csv)

### PCIe 與分階段分析

Without PCIe 曲線為總編碼時間扣除實測 H2D 與 D2H 傳輸時間後的估計值，而非實際停用資料傳輸後的量測結果。原始實驗仍正常執行 CPU 與 GPU 之間的資料傳輸，且 Host Buffer Copies 仍包含於計算結果中。  
GPUJPEG 分階段時間取第 2–10 次平均，並用 `Avg w/o 1st Iter` 與這九次的 `Encode Image Bare` 平均值交叉核對。

Q10 到 Q100，自製平行版的 CPU entropy coding 從 0.653 ms 增到 5.348 ms，約占總時間增量的 93%，在 Q100 約占總時間的 73%。GPUJPEG 的 Huffman coding、D2H 與 stream formatting 也隨之增加。自製版的 DCT＋量化總時間涵蓋巢狀的 CUDA 計時項目，各階段數字也受計時範圍與四捨五入影響。[Q100 表](results/tables/experiment2_q100_stages.md) · [Q10／Q100 比較表](results/tables/experiment2_q10_q100_stages.md) · [完整階段 CSV](results/experiment2_stages.csv)

## 重現歷史結果

以下指令皆從 Related_Work/ 目錄執行。此流程只需要 Bash、Python 3、Matplotlib 及既有的 logs/，不需要 NVIDIA GPU 或重新編譯編碼器。  

```bash
python3 -m pip install -r requirements.txt
bash scripts/generate_results.sh
```

結果寫入 `runs/historical-results/`。可另外指定日誌與輸出目錄。四組圖均提供 300 DPI PNG 與 PDF。

## 重新執行 benchmark

需要 Linux／WSL2、支援 CUDA 的 NVIDIA GPU 與驅動程式、CUDA Toolkit、Git、CMake、GNU C++／OpenMP、Make 及 Python 3。  

自製編碼器位於 Parallelization/jpeg_encoder/。實驗腳本透過該目錄的 Makefile 編譯所需版本，並使用 verify.py 驗證編碼結果。所有實驗皆使用 inputs/ 中既有的 PGM。  

CESNET GPUJPEG 的原始碼及編譯產物不納入本 Repository 的版本控制。Setup 腳本會自動下載 GPUJPEG、切換至原始實驗使用的 Git commit，並建立 Release build。  

以下指令皆從 Related_Work/ 目錄執行：  
```bash
# download python dependencies
python3 -m pip install -r requirements.txt numpy pillow
# git clone with GPUJPEG and compile with it
bash scripts/setup_gpujpeg.sh
# Experiment 1: Encoder comparison at Q75
bash scripts/run_exp1.sh
# Experiment 2: Quality sweep from Q10 to Q100
bash scripts/run_exp2.sh
```

GPUJPEG 預設使用 CUDA Architecture 86（RTX 3060），其他 GPU 可透過 CUDA_ARCHITECTURES 指定 GPUJPEG 的 CMake 編譯架構。  

若搬移既有的 GPUJPEG 目錄後遇到 CMake Cache 路徑錯誤，可移除 GPUJPEG/build/ 後重新執行 Setup。  

自製編碼器預設位於 `../Parallelization/jpeg_encoder/`，也可手動指定其他路徑，例如：

```bash
bash scripts/run_exp1.sh /path/to/jpeg_encoder
bash scripts/run_exp2.sh /path/to/jpeg_encoder
```

每次量測建立新的 `runs/exp1-*/` 或 `runs/exp2-*/`，其中有 JPEG、量測日誌與驗證紀錄。

將實驗腳本印出的實際目錄帶入以下指令，即可產生對應的 CSV、表格及圖表：  

```bash
bash scripts/generate_results.sh runs/exp1-XXXXXXXX/logs runs/exp1-XXXXXXXX/results exp1
bash scripts/generate_results.sh runs/exp2-XXXXXXXX/logs runs/exp2-XXXXXXXX/results exp2
```

## 比較限制與參考

- 此處使用 WSL2 的原始量測。專題另有 Windows／Core Ultra 5 225F 的平行化實驗，兩組數字各自解讀。
- Restart interval、CPU／GPU 工作分配、暫存區策略與計時範圍各異。結果反映各自配置下的完整編碼流程，宜與 PSNR 和檔案大小一起比較。
- Quality Sweep 使用一張照片。扣除 PCIe 傳輸的曲線是根據實測階段時間計算的估值。
- [CESNET GPUJPEG](https://github.com/CESNET/GPUJPEG) · [ITU-T T.81 JPEG 規格](https://www.itu.int/rec/T-REC-T.81)
