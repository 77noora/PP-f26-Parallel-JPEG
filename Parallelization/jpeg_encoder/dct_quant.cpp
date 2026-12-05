// dct_quant.cpp - 量化表產生 + DCT/量化 (CUDA 版要替換的就是這個檔案的 dct_quantize)
// 編譯開關：USE_CUDA_DCT（改用 .cu 裡的 GPU 版）、PARALLEL_DCT（OpenMP 多核心對照組）
#include "jpeg.h"

#include <cmath>

// T.81 Annex K, Table K.1：標準亮度量化表（自然順序）
static const uint8_t STD_LUMA_QTABLE[64] = {
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99};

void build_quant_table(int quality, uint16_t qtable[64]) {
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;
    int scale = (quality < 50) ? 5000 / quality : 200 - 2 * quality;
    for (int i = 0; i < 64; i++) {
        int q = (STD_LUMA_QTABLE[i] * scale + 50) / 100;  // 整數除法
        if (q < 1) q = 1;
        if (q > 255) q = 255;
        qtable[i] = (uint16_t)q;
    }
}

// 編譯 CUDA 版時定義 USE_CUDA_DCT，改用 dct_quant_cuda.cu 裡的 dct_quantize
#ifndef USE_CUDA_DCT

// DCT 基底：C[u][x] = 0.5 * c(u) * cos((2x+1) u pi / 16)，c(0)=1/sqrt(2)，其餘為 1
// 2D DCT:  F = C * f * C^T
struct DctBasis {
    float c[8][8];
    DctBasis() {
        const double PI = 3.14159265358979323846;
        for (int u = 0; u < 8; u++) {
            double cu = (u == 0) ? std::sqrt(0.5) : 1.0;
            for (int x = 0; x < 8; x++)
                c[u][x] = (float)(0.5 * cu * std::cos((2 * x + 1) * u * PI / 16.0));
        }
    }
};
static const DctBasis BASIS;

void dct_quantize(const uint8_t* image, int width, int height,
                  const uint16_t qtable[64], int16_t* coeffs) {
    const int bw = blocks_w(width);
    const int bh = blocks_h(height);

    // 多核心 CPU 對照組：編譯時加 /DPARALLEL_DCT（並開 /openmp）才會平行化，
    // 每一列 block 互相獨立、工作量相同，用 static 排程即可。
    // 沒加 PARALLEL_DCT 時和原本的序列版完全相同（baseline 不受影響）。
#ifdef PARALLEL_DCT
    #pragma omp parallel for schedule(static)
#endif
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            // 1. 取出 8x8 block：邊緣複製補齊 + level shift (-128)
            float f[8][8];
            for (int y = 0; y < 8; y++) {
                int sy = by * 8 + y;
                if (sy >= height) sy = height - 1;
                for (int x = 0; x < 8; x++) {
                    int sx = bx * 8 + x;
                    if (sx >= width) sx = width - 1;
                    f[y][x] = (float)image[(size_t)sy * width + sx] - 128.0f;
                }
            }

            // 2. 可分離 2D DCT：先對每一列做 1D DCT，再對每一行做 1D DCT
            float tmp[8][8];
            for (int y = 0; y < 8; y++)
                for (int u = 0; u < 8; u++) {
                    float s = 0.0f;
                    for (int x = 0; x < 8; x++) s += BASIS.c[u][x] * f[y][x];
                    tmp[y][u] = s;
                }

            int16_t* out = coeffs + (size_t)(by * bw + bx) * 64;
            for (int v = 0; v < 8; v++)
                for (int u = 0; u < 8; u++) {
                    float s = 0.0f;
                    for (int y = 0; y < 8; y++) s += BASIS.c[v][y] * tmp[y][u];

                    // 3. 量化：除以量化值後四捨五入 (0.5 遠離 0)
                    out[v * 8 + u] = (int16_t)std::lround(s / (float)qtable[v * 8 + u]);
                }
        }
    }
}

#endif  // USE_CUDA_DCT
