# JPEG 於影像壓縮的平行化設計與效能分析 — 平行化實作與實驗（Parallelization）

NYCU Parallel Programming (2026 Fall) Final Project

| 成員 | 學號 |
|---|---|
| 仲音綺 | 315560008 |
| 楊貽婷 | 314551075 |
| 林均豪 | 315551070 |

8-bit 灰階 Baseline JPEG 編碼器的三種實作：CPU 序列版（baseline）、以 OpenMP 平行化的 CPU 版，
以及「GPU（CUDA）做 DCT＋量化、CPU（OpenMP）以 Restart Markers 平行做 Entropy Coding」的最終版本。
平行化部分全部自行以 CUDA 與 OpenMP 實作，沒有使用任何已內建平行化的 JPEG 函式庫。

本資料夾為 CUDA＋OpenMP 平行化、整合後的完整編碼器與所有平行實驗（仲音綺）。GPUJPEG／nvJPEG 的比較實驗在其他資料夾。

## 資料夾

| 資料夾 | 內容 |
|---|---|
| `jpeg_encoder/` | 完整的編碼器（CPU 版與 CUDA 版共用同一份主程式），以及驗證工具、測試影像產生器、實驗批次檔 |
| `kernel_experiments/` | DCT＋量化 kernel 的前兩個版本（Step 1 naive、Step 2 shared memory），獨立的量測程式 |
| `results/` | 報告中數據的原始輸出 |

## 分工

| 檔案 | 負責人 |
|---|---|
| `jpeg_encoder/main.cpp`、`jpeg.h`、`dct_quant.cpp`、`entropy.cpp`、`verify.py`（CPU 序列編碼器與介面） | 林均豪 |
| 上述檔案中的平行化與量測相關修改：`entropy_encode_rst`（Restart Markers＋OpenMP）、`--restart`／`--sched`、暖機、`USE_CUDA_DCT`／`PARALLEL_DCT` 開關、NVTX 標記、`verify.py same` | 仲音綺 |
| `jpeg_encoder/dct_quant_cuda_coarse.cu`、`dct_quant_cuda.cu`、`nvtx_ranges.h` | 仲音綺 |
| `jpeg_encoder/gen_imbalanced.py`、`make_pgm.py`、`*.bat`、`Makefile` | 仲音綺 |
| `kernel_experiments/` | 仲音綺 |

## CPU 序列編碼器（林均豪）

整個專題的正確性與效能基準。從零實作 8-bit 灰階 Baseline JPEG 編碼器（C++17），不依賴任何外部函式庫；平行化版本都是在這份程式上修改，並以它的輸出作為比對標準。

| 階段 | 位置 | 內容 |
|---|---|---|
| 讀檔 | `main.cpp`：`read_pgm` | 讀取 PGM（P5、maxval 255） |
| 量化表 | `dct_quant.cpp`：`build_quant_table` | T.81 Annex K 標準亮度表，依 IJG 公式由 quality（1–100）縮放 |
| DCT＋量化 | `dct_quant.cpp`：`dct_quantize` | 邊緣像素複製補齊到 8 的倍數 → 減 128 → 浮點可分離 8×8 DCT → 除以量化值並四捨五入 |
| Entropy | `entropy.cpp`：`entropy_encode` | Zigzag → DC 差分 → AC Run-Length → 標準 Huffman 表編碼，含 byte stuffing |
| 寫檔 | `entropy.cpp`：`build_jpeg_file` | 組出 SOI、APP0（JFIF）、DQT、SOF0、DHT、SOS、EOI 等標記與檔頭 |
| 計時 | `main.cpp` | 各階段分別計時，輸出所占比例 |

另外定義了 CPU 與 GPU 共用的介面（`jpeg.h`）：係數的資料格式、block 順序與 `dct_quantize` 的函式簽名。CUDA 版只要提供相同簽名的函式，`main.cpp` 與 `entropy.cpp` 不需修改。

`verify.py` 提供格式轉換（`topgm`）、以標準解碼器解碼並計算 PSNR（`check`），以及比對 CPU／GPU 量化係數（`diff`）。

驗證結果：

- Pillow（libjpeg）可正常解碼，包含寬高非 8 倍數的影像（637×451、5×3）與 quality 1／50／75／100
- 與 libjpeg 同 quality 相比，量化表相同，PSNR 相差 0.01 dB 以內，檔案大小相差 1% 以內

## 環境

報告中的數據在以下環境量測：

- CPU：Intel Core Ultra 5 225F（6 P-core＋4 E-core，10 執行緒）
- GPU：NVIDIA GeForce RTX 3060 12GB（sm_86）
- Windows 11、CUDA 13.5、Visual Studio 2026（MSVC，OpenMP 2.0）
- Python 3（`pip install pillow numpy`，只有驗證與產生測試影像需要）

CPU 版也可以在 Linux 上用 `make` 編譯（g++、OpenMP）。`Makefile` 裡的 `jpeg_cuda` 目標沒有在 Linux 上實測過。

## 編譯（Windows）

開啟「x64 Native Tools Command Prompt for VS」：

```
cd jpeg_encoder
build_windows.bat
```

會產生五個執行檔：

| 執行檔 | DCT＋量化 | 用途 |
|---|---|---|
| `jpeg_cpu.exe` | CPU 單執行緒 | baseline；加 `--restart row` 則只平行化 Entropy |
| `jpeg_cpu_mt.exe` | CPU，OpenMP | 多核心 CPU 對照組 |
| `jpeg_cuda.exe` | GPU，Step 3 kernel | **最終版本** |
| `jpeg_cuda_step2.exe` | GPU，Step 2 kernel | kernel 版本比較 |
| `jpeg_nvtx.exe` | GPU，Step 3 kernel | 加上 NVTX 標記，供 Nsight Systems 使用 |

GPU 不是 RTX 30 系列時，請修改 `build_windows.bat` 裡的 `-arch=sm_86`。

## 執行

```
jpeg_cuda.exe input.pgm output.jpg 75 --restart row --runs 5
```

| 參數 | 說明 |
|---|---|
| `75` | quality（1–100，預設 75） |
| `--restart row` | 每一列 block 一個 Restart 段落，Entropy 以 OpenMP 平行編碼；不加則為序列 Entropy |
| `--sched static\|dynamic` | 平行 Entropy 的排程方式，預設 dynamic |
| `--runs N` | 重複 N 次取平均（不含檔案 I/O 與第一次暖機） |
| `--dump 檔名` | 輸出量化後的係數，供 CPU／GPU 比對 |

執行緒數用環境變數 `OMP_NUM_THREADS` 設定。輸入只接受 8-bit 灰階 PGM（P5），其他格式先用 `python verify.py topgm 圖檔 輸出.pgm` 轉檔。

## 重現報告中的實驗

以下都在 `jpeg_encoder/` 內執行。

1. 產生測試影像：

```
python make_pgm.py --synthetic 2048 test2048.pgm
python make_pgm.py --synthetic 8192 test8192.pgm
python gen_imbalanced.py 8192 imb8192.pgm
```

2. 執行批次檔：

| 批次檔 | 實驗 | 對應報告 | 原始輸出 |
|---|---|---|---|
| `rerun_all.bat` | 2048 四種組合、Entropy 執行緒擴展、static vs dynamic | 表 1、圖 2、表 4 | `results/01_…txt` |
| `bench_mt.bat` | 多核心 CPU DCT、DCT 執行緒擴展 | 表 1、5.1 節 | `results/04_…txt` |
| `bench_real.bat a.pgm b.pgm c.pgm` | 真實照片的五種組合 | 表 2 | `results/03_…txt` |

8192 的端到端數據（`results/02_…txt`）是直接執行：

```
jpeg_cpu.exe  test8192.pgm a.jpg 75 --runs 3
jpeg_cuda.exe test8192.pgm b.jpg 75 --runs 3
jpeg_cuda.exe test8192.pgm c.jpg 75 --runs 3 --restart row
```

報告中使用的三張真實照片是個人拍攝的照片，沒有放進來；`bench_real.bat` 可以用任何轉成 PGM 的照片執行。

3. Nsight Compute（kernel 指標，需以系統管理員身分執行；`results/ncu_*.txt`）：

```
ncu jpeg_cuda.exe test2048.pgm out.jpg 75
```

4. Nsight Systems（時間軸，圖 3）：以 `nsys profile` 執行 `jpeg_nvtx.exe`，再匯出 NVTX push/pop 區間。

## 驗證

```
python verify.py check input.pgm output.jpg     # 標準解碼器可解碼，並計算 PSNR
python verify.py same  seq.jpg par.jpg          # 兩張 JPEG 解碼後像素是否完全相同
python verify.py diff  cpu.bin gpu.bin          # 比對 --dump 輸出的量化係數
```

- 平行 Entropy（Restart Markers）與序列版解碼後像素完全相同。
- GPU 與 CPU 的量化係數只有浮點捨入造成的 ±1 差異，解碼 PSNR 相同。

## 沒有包含的檔案

執行檔、輸出的 `.jpg`、測試影像（可用上面的指令重新產生）、真實照片，以及 Nsight 的報告檔。
