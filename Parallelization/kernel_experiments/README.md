# Kernel 實驗（Step 1、Step 2）

這裡是 DCT＋量化 kernel 的前兩個版本，各自是獨立的小程式（輸入 PGM、輸出量化係數的二進位檔），
用來單獨量測 kernel 與資料傳輸，不含 Entropy Coding。最終版本（Step 3）在 `../jpeg_encoder/dct_quant_cuda_coarse.cu`。

| 資料夾 | 內容 |
|---|---|
| `step1_naive/` | Naive kernel：一個 CUDA block 處理一個 8×8 區塊，每個 thread 算一個係數 |
| `step2_optimized/` | Shared memory＋可分離 DCT；同一支程式內比較 naive／優化版、pageable／pinned、K=1/2/4/8 |

## 編譯與執行（Windows，x64 Native Tools Command Prompt）

```
cd step1_naive
python make_pgm.py --synthetic 2048 test_2048.pgm
nvcc -O2 -arch=sm_86 dct_quant_naive.cu -o dct_quant_naive.exe
dct_quant_naive.exe test_2048.pgm out.bin 50
python verify.py test_2048.pgm out.bin 50

cd ..\step2_optimized
nvcc -O2 -arch=sm_86 -Xcompiler "/utf-8 /wd4819" dct_quant_v2.cu -o dct_v2.exe
dct_v2.exe ..\step1_naive\test_2048.pgm out.bin 50
python ..\step1_naive\verify.py ..\step1_naive\test_2048.pgm out.bin 50
```

`step1_naive/verify.py` 是以 float64 計算的參考實作，用來比對 kernel 輸出的係數
（和 `jpeg_encoder/verify.py` 是不同的工具）。float32 與 float64 在 .5 邊界上可能差 ±1，屬正常現象。
