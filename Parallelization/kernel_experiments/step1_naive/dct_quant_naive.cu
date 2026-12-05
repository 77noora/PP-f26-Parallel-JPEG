// Step 1: naive CUDA 8x8 DCT + JPEG quantization (grayscale)
//
// Mapping: one CUDA thread block = one 8x8 image block (8x8 = 64 threads).
//          thread (tx, ty) computes ONE output coefficient F(u=tx, v=ty),
//          reading the 64 input pixels straight from global memory.
//          (Deliberately naive: no shared memory yet. That is Step 2.)
//
// Usage:   dct_quant_naive.exe input.pgm output.bin [quality=50] [--zigzag]
// Output:  raw int16 file, layout [block_row][block_col][64]
//          (64 coefficients per block, natural row-major (v*8+u) order,
//           or JPEG zigzag order with --zigzag)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <cuda_runtime.h>

// pi constant (M_PI is not reliably defined with nvcc + MSVC)
static const double kPi = 3.14159265358979323846;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                               \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------- constants
// cosTable[x][u] = cos((2x+1) * u * pi / 16)
__constant__ float c_cos[8][8];
// quantization table in natural order (index = v*8 + u), already quality-scaled
__constant__ int c_quant[64];
// c_zz_pos[nat] = position of natural index 'nat' in zigzag order
__constant__ int c_zz_pos[64];

static const int kStdLumaQuant[64] = {
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99};

static const int kZigzag[64] = {
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63};

// ------------------------------------------------------------------- kernel
// img   : padded image, width = padded_w (multiple of 8), uint8
// out   : int16, layout [blockIdx.y][blockIdx.x][64]
__global__ void dct_quant_naive(const uint8_t* __restrict__ img, int padded_w,
                                int16_t* __restrict__ out, int use_zigzag) {
    const int u = threadIdx.x;  // horizontal frequency
    const int v = threadIdx.y;  // vertical frequency

    const int base_x = blockIdx.x * 8;
    const int base_y = blockIdx.y * 8;

    // F(u,v) = 1/4 * C(u) * C(v) * sum_y sum_x (p(x,y)-128) *
    //          cos((2x+1)u pi/16) * cos((2y+1)v pi/16)
    float sum = 0.0f;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float p = (float)img[(base_y + y) * padded_w + (base_x + x)] - 128.0f;
            sum += p * c_cos[x][u] * c_cos[y][v];
        }
    }
    const float cu = (u == 0) ? 0.70710678118f : 1.0f;
    const float cv = (v == 0) ? 0.70710678118f : 1.0f;
    float F = 0.25f * cu * cv * sum;

    // quantize: round half away from zero (same rule as the Python reference)
    const int nat = v * 8 + u;
    float q = F / (float)c_quant[nat];
    int qi = (int)(q >= 0.0f ? floorf(q + 0.5f) : -floorf(-q + 0.5f));

    // find output slot
    const int slot = use_zigzag ? c_zz_pos[nat] : nat;
    const int block_id = blockIdx.y * gridDim.x + blockIdx.x;
    out[block_id * 64 + slot] = (int16_t)qi;
}

// ------------------------------------------------------------------ helpers
static bool read_pgm(const char* path, std::vector<uint8_t>& data, int& w, int& h) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char magic[3] = {0};
    int maxv = 0;
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) { fclose(f); return false; }
    // skip comments / whitespace while reading w, h, maxv
    int vals[3], got = 0;
    while (got < 3) {
        int c = fgetc(f);
        if (c == '#') { while (c != '\n' && c != EOF) c = fgetc(f); }
        else if (c >= '0' && c <= '9') {
            ungetc(c, f);
            if (fscanf(f, "%d", &vals[got]) != 1) { fclose(f); return false; }
            ++got;
        } else if (c == EOF) { fclose(f); return false; }
    }
    w = vals[0]; h = vals[1]; maxv = vals[2];
    fgetc(f);  // single whitespace after maxval
    if (maxv != 255) { fclose(f); return false; }
    data.resize((size_t)w * h);
    size_t n = fread(data.data(), 1, data.size(), f);
    fclose(f);
    return n == data.size();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s input.pgm output.bin [quality=50] [--zigzag]\n", argv[0]);
        return 1;
    }
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    int quality = 50;
    int use_zigzag = 0;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--zigzag") == 0) use_zigzag = 1;
        else quality = atoi(argv[i]);
    }
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;

    // ---- read image, pad to multiple of 8 by replicating edge pixels
    std::vector<uint8_t> img;
    int w, h;
    if (!read_pgm(in_path, img, w, h)) {
        fprintf(stderr, "failed to read binary PGM (P5, maxval 255): %s\n", in_path);
        return 1;
    }
    const int pw = (w + 7) / 8 * 8;
    const int ph = (h + 7) / 8 * 8;
    std::vector<uint8_t> padded((size_t)pw * ph);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x)
            padded[(size_t)y * pw + x] = img[(size_t)std::min(y, h - 1) * w + std::min(x, w - 1)];
    const int bx = pw / 8, by = ph / 8;
    const size_t n_blocks = (size_t)bx * by;
    printf("image %dx%d -> padded %dx%d, blocks %dx%d (%zu), quality %d, %s order\n",
           w, h, pw, ph, bx, by, n_blocks, quality, use_zigzag ? "zigzag" : "natural");

    // ---- tables -> constant memory
    float cosTab[8][8];
    for (int x = 0; x < 8; ++x)
        for (int u = 0; u < 8; ++u)
            cosTab[x][u] = (float)cos((2 * x + 1) * u * kPi / 16.0);
    int scale = (quality < 50) ? (5000 / quality) : (200 - 2 * quality);
    int quant[64];
    for (int i = 0; i < 64; ++i) {
        int q = (kStdLumaQuant[i] * scale + 50) / 100;
        quant[i] = q < 1 ? 1 : (q > 255 ? 255 : q);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_cos, cosTab, sizeof(cosTab)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_quant, quant, sizeof(quant)));
    int zzPos[64];
    for (int k = 0; k < 64; ++k) zzPos[kZigzag[k]] = k;
    CUDA_CHECK(cudaMemcpyToSymbol(c_zz_pos, zzPos, sizeof(zzPos)));

    // ---- device buffers
    uint8_t* d_img = nullptr;
    int16_t* d_out = nullptr;
    const size_t img_bytes = padded.size();
    const size_t out_bytes = n_blocks * 64 * sizeof(int16_t);
    CUDA_CHECK(cudaMalloc(&d_img, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));

    dim3 block(8, 8);
    dim3 grid(bx, by);

    // warm-up (first launch includes context / module load cost)
    CUDA_CHECK(cudaMemcpy(d_img, padded.data(), img_bytes, cudaMemcpyHostToDevice));
    dct_quant_naive<<<grid, block>>>(d_img, pw, d_out, use_zigzag);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // timed run: H2D, kernel (averaged over iters), D2H
    std::vector<int16_t> h_out(n_blocks * 64);
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(d_img, padded.data(), img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    const int iters = 20;
    for (int i = 0; i < iters; ++i)
        dct_quant_naive<<<grid, block>>>(d_img, pw, d_out, use_zigzag);
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    float t_h2d, t_kernel, t_d2h;
    CUDA_CHECK(cudaEventElapsedTime(&t_h2d, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&t_kernel, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(&t_d2h, e2, e3));
    t_kernel /= iters;
    printf("H2D copy      : %8.3f ms\n", t_h2d);
    printf("kernel (avg)  : %8.3f ms  (%d runs)\n", t_kernel, iters);
    printf("D2H copy      : %8.3f ms\n", t_d2h);
    printf("kernel throughput: %.1f Mpixel/s\n", (double)pw * ph / (t_kernel * 1e3));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "cannot open %s for writing\n", out_path); return 1; }
    fwrite(h_out.data(), sizeof(int16_t), h_out.size(), fo);
    fclose(fo);
    printf("wrote %s (%zu int16 values)\n", out_path, h_out.size());

    cudaFree(d_img);
    cudaFree(d_out);
    return 0;
}
