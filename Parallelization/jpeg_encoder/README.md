# JPEG Encoder（CPU 序列版、OpenMP 平行版、CUDA 版）

8-bit 灰階 Baseline JPEG 編碼器（C++17）。同一份 `main.cpp`／`entropy.cpp` 可編譯成 CPU 版或 CUDA 版：
CUDA 版只在編譯時把 `dct_quantize()` 換成 GPU 實作。CPU 序列版不需要任何外部函式庫，是專題的正確性與效能基準。

整體說明、分工與實驗重現方式請看上一層的 `README.md`。

## 快速開始

```bash
make                                            # Linux；Windows 用 build_windows.bat
python3 verify.py topgm photo.png photo.pgm     # 沒有 PGM 時先轉檔
./jpeg_cpu photo.pgm out.jpg 75                 # 序列編碼，quality = 75
./jpeg_cpu photo.pgm out.jpg 75 --restart row   # Entropy 以 OpenMP 平行編碼
python3 verify.py check photo.pgm out.jpg       # 確認可解碼並計算 PSNR
```

`verify.py` 需要 `pip install pillow numpy`；編碼器本身不需要。

## 命令列參數

```
./jpeg_cpu input.pgm output.jpg [quality] [--dump coeffs.bin] [--runs N]
           [--restart N | --restart row] [--sched static|dynamic]
```

| 參數 | 說明 |
|---|---|
| `quality` | 1~100，預設 75 |
| `--dump 檔名` | 把量化後的係數寫成二進位檔（int16），供 CPU / GPU 比對 |
| `--runs N` | 編碼重複 N 次取平均時間（不含檔案 I/O 與一次暖機） |
| `--restart N` | 每 N 個 block 插入一個 Restart Marker，各段以 OpenMP 平行編碼；0（預設）為序列 Entropy |
| `--restart row` | 每一列 block 一段（報告中使用的設定） |
| `--sched static\|dynamic` | 平行 Entropy 的 OpenMP 排程，預設 dynamic（chunk 4） |

執行緒數由環境變數 `OMP_NUM_THREADS` 控制。所有執行檔的參數相同。

輸入只接受 PGM（P5、maxval 255），寬高上限 65535。

## 檔案說明

| 檔案 | 內容 |
|---|---|
| `jpeg.h` | 共用介面與資料格式約定 |
| `dct_quant.cpp` | 量化表產生、CPU 的 DCT + 量化（`PARALLEL_DCT` 時以 OpenMP 平行化） |
| `dct_quant_cuda_coarse.cu` | GPU 的 DCT + 量化，Step 3 thread coarsening kernel **（最終版本）** |
| `dct_quant_cuda.cu` | GPU 的 DCT + 量化，Step 2 kernel（對照用） |
| `entropy.cpp` | Zigzag、DC 差分、AC Run-Length、Huffman、Restart Markers 平行編碼、JPEG 檔頭 |
| `main.cpp` | 讀 PGM、呼叫各階段、暖機、計時、寫檔 |
| `nvtx_ranges.h` | Nsight Systems 時間軸標記（`USE_NVTX` 時啟用） |
| `verify.py` | 轉檔、解碼驗證（PSNR）、係數比對、兩張 JPEG 解碼後是否相同 |
| `make_pgm.py`、`gen_imbalanced.py` | 產生合成測試影像／負載不平均的測試影像 |
| `bench_real.bat`、`rerun_all.bat`、`bench_mt.bat` | 報告中各項實驗的批次檔 |
| `Makefile`、`build_windows.bat` | 編譯 |

## 編譯出的執行檔

| 執行檔 | 編譯開關 | DCT + 量化 |
|---|---|---|
| `jpeg_cpu` | （無） | CPU 單執行緒 |
| `jpeg_cpu_mt` | `PARALLEL_DCT` | CPU，OpenMP |
| `jpeg_cuda` | `USE_CUDA_DCT` + `dct_quant_cuda_coarse.cu` | GPU，Step 3 kernel |
| `jpeg_cuda_step2` | `USE_CUDA_DCT` + `dct_quant_cuda.cu` | GPU，Step 2 kernel |
| `jpeg_nvtx` | `USE_CUDA_DCT`、`USE_NVTX` | 同 `jpeg_cuda`，加上 NVTX 標記 |

Entropy 是否平行由執行時的 `--restart` 決定，和執行檔無關。

## CPU／GPU 共用介面：`dct_quantize`

```cpp
void dct_quantize(const uint8_t* image, int width, int height,
                  const uint16_t qtable[64], int16_t* coeffs);
```

| 項目 | 規格 |
|---|---|
| `image` | 灰階影像，`width * height` 個 uint8，row-major |
| `qtable` | 量化表，64 個值，**自然順序**（由 `build_quant_table` 產生） |
| `coeffs` | 輸出，`blocks_w(width) * blocks_h(height) * 64` 個 int16，由呼叫端配置 |
| block 順序 | 由左到右、由上到下；第 `b` 個 block 在 `coeffs[b*64 .. b*64+63]` |
| block 內順序 | 自然順序 `v*8 + u`（不做 zigzag，zigzag 在 `entropy.cpp`） |

函式內部要做的事：

1. 寬高不是 8 的倍數時，用邊緣像素複製補齊
2. 每個像素減 128
3. 浮點數（`float`）8×8 DCT
4. 除以量化值，四捨五入（0.5 往遠離 0 的方向，等同 `lround`）

DCT 的正規化採 JPEG 標準定義（T.81 A.3.3）：

```
F(u,v) = 1/4 · C(u) · C(v) · ΣΣ f(x,y) · cos((2x+1)uπ/16) · cos((2y+1)vπ/16)
C(0) = 1/√2，其餘 C = 1
```

全為同一數值 `p` 的 block，DC 係數會是 `8 · (p - 128)`，可用來快速檢查正規化是否一致。

量化表設定：T.81 Annex K 標準亮度表，IJG 公式縮放。
quality 先限制在 1~100；`quality < 50` 時 `scale = 5000 / quality`，否則 `scale = 200 - 2 * quality`；
`q = (表值 * scale + 50) / 100`，再限制在 1~255。兩個除法都是整數除法（無條件捨去）。

### GPU 版的接法

`.cu` 檔裡有相同簽名的 `dct_quantize`。編譯時定義 `USE_CUDA_DCT`，`dct_quant.cpp` 裡的 CPU 版就不會被編進來（`build_quant_table` 保留）。`main.cpp` 和 `entropy.cpp` 不需要改。

### 比對 CPU 與 GPU 的結果

```bash
./jpeg_cpu  photo.pgm cpu.jpg 75 --dump cpu.bin
./jpeg_cuda photo.pgm gpu.jpg 75 --dump gpu.bin
python3 verify.py diff cpu.bin gpu.bin
```

會列出不同的係數數量、最大差值，以及前 10 個不同的 block 與位置。

**注意**：CPU 與 GPU 的浮點運算順序不同（GPU 可能使用 FMA），剛好落在 0.5 邊界的係數可能差 ±1。少量（千分之幾以內）且最大差值為 1 屬正常；差值大於 1 或數量很多才是 bug。

## 輸出範例

```
image        : 3840 x 2160 (129600 blocks), quality 75, runs 5
output       : 1277769 bytes (ratio 6.49)
read PGM     :    32.831 ms
DCT + Quant  :   104.232 ms ( 65.5%)
Entropy      :    54.373 ms ( 34.2%)
Header/pack  :     0.533 ms (  0.3%)
encode total :   159.139 ms
write JPEG   :     0.907 ms
```

百分比以 `encode total` 為分母，不含讀檔與寫檔。

## 已驗證項目

- Pillow（libjpeg）可正常解碼：640×480、637×451、5×3、3840×2160，quality 1 / 50 / 75 / 100
- 平行 Entropy（Restart Markers）與序列版解碼後像素完全相同；`jpeg_cpu_mt` 與 `jpeg_cpu` 輸出檔完全相同
- GPU 版與 CPU 版的量化係數只有 ±1 的捨入差異（2048×2048 約 0.04%），解碼 PSNR 相同
- 與 libjpeg 同 quality 比較：量化表相同，PSNR 相差 0.01 dB 以內（quality 100 除外，本實作略高），檔案大小相差 1% 以內

## 目前的限制

- 只支援 8-bit 灰階、Baseline、單一 scan
- 使用標準 Huffman 表（Annex K），不做最佳化 Huffman
- Restart interval 上限 65535 個 block（DRI 欄位為 16 bits）
- CPU 的 DCT 為直接的浮點可分離實作，未使用 SIMD 或快速 DCT 演算法
