// =============================================================================
// dct_quant_cuda.cu - dct_quantize() 的 CUDA 版本
//
// 和 dct_quant.cpp 裡的 CPU 版有相同的函式簽名（見 jpeg.h），
// 編譯時加 -DUSE_CUDA_DCT 讓 CPU 版的 dct_quantize 不被編進來，
// main.cpp 和 entropy.cpp 完全不用改，就變成「GPU 做 DCT + 量化、
// CPU 做 Entropy」的 CUDA 版 JPEG Encoder。
//
// Kernel 用的是 Step 2 的優化版（shared memory + 可分離 DCT），差別：
//   1. 輸入影像不必是 8 的倍數：讀像素時把座標夾在邊界內，
//      等同 CPU 版的「邊緣像素複製補齊」，不用另外在 CPU 補邊。
//   2. 四捨五入用 lroundf，和 CPU 版的 std::lround 一致。
//   3. 量化表由呼叫端傳入（build_quant_table 產生），不在這裡重算。
//
// 資料流程（每次呼叫）：
//   image (pageable) --memcpy--> pinned 暫存區 --H2D--> GPU
//   GPU kernel
//   GPU --D2H--> pinned 暫存區 --memcpy--> coeffs (pageable)
// 呼叫端給的是一般記憶體（pageable），所以先在 CPU 複製到 pinned 暫存區，
// 再用 DMA 傳到 GPU；Step 2 量到 pinned 傳輸快很多（D2H 約 2.3 倍），
// 多一次 CPU 複製通常還是划算。這兩段 CPU 複製的時間也會分開統計。
//
// GPU 記憶體和 pinned 暫存區只在第一次（或影像變大時）配置，之後重複使用。
// 程式結束時會印出各段平均時間（不含第一次暖機呼叫）。
// =============================================================================

#include "jpeg.h"
#include "nvtx_ranges.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,\
                         cudaGetErrorString(err__));                          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// 一個 CUDA block 處理 K 個相鄰的 8x8 影像區塊（64*K 個 thread）。
// Step 2 的 Thread Mapping 實驗中 K=8 最快。
static const int K = 8;

__constant__ float c_cos[8][8];  // c_cos[x][u] = cos((2x+1) u pi / 16)
__constant__ float c_q[64];      // 量化表（自然順序）

// -----------------------------------------------------------------------------
// Kernel：shared memory + 可分離 DCT + 量化
//   (0) 前 64 個 thread 把 cos 表、量化表搬進 shared memory
//   (1) 每個 thread 從 global memory 讀 1 個像素（coalesced），座標夾在邊界內
//   (2) row pass   : T[y][u] = sum_x P[y][x] * cos(x,u)
//   (3) column pass: F[v][u] = sum_y T[y][u] * cos(y,v)，再除以量化值、四捨五入
// 詳細的設計原因見 Step 2 的 dct_quant_v2.cu 註解。
// -----------------------------------------------------------------------------
__global__ void dct_quant_kernel(const uint8_t* __restrict__ img, int width,
                                 int height, int bw, int16_t* __restrict__ out) {
    __shared__ float s_pix[K][8][9];  // 寬度 9 = padding，避免 bank conflict
    __shared__ float s_tmp[K][8][9];
    __shared__ float s_cos[8][8];
    __shared__ float s_q[64];

    const int tid = threadIdx.x;

    if (tid < 64) {
        s_cos[tid / 8][tid % 8] = c_cos[tid / 8][tid % 8];
        s_q[tid] = c_q[tid];
    }

    // (1) 載入像素：thread t 讀第 row 列、第 col 欄
    {
        const int row = tid / (8 * K);
        const int col = tid % (8 * K);
        const int k = col / 8;
        if (blockIdx.x * K + k < bw) {
            // 超出影像的部分用邊緣像素（和 CPU 版的補齊方式相同）
            const int gx = min((int)blockIdx.x * 8 * K + col, width - 1);
            const int gy = min((int)blockIdx.y * 8 + row, height - 1);
            s_pix[k][row][col % 8] = (float)img[(size_t)gy * width + gx] - 128.0f;
        }
    }
    __syncthreads();

    const int k = tid / 64;
    const int a = (tid % 64) / 8;  // row pass 時是 y，column pass 時是 v
    const int u = tid % 8;
    const int gbx = blockIdx.x * K + k;
    const bool valid = gbx < bw;

    // (2) row pass
    if (valid) {
        float t = 0.0f;
#pragma unroll
        for (int x = 0; x < 8; ++x) t += s_pix[k][a][x] * s_cos[x][u];
        s_tmp[k][a][u] = t;
    }
    __syncthreads();  // 所有 thread 都要執行到，不能放在 if 裡

    // (3) column pass + 量化
    if (valid) {
        const int v = a;
        float f = 0.0f;
#pragma unroll
        for (int y = 0; y < 8; ++y) f += s_tmp[k][y][u] * s_cos[y][v];
        const float cu = (u == 0) ? 0.70710678118f : 1.0f;
        const float cv = (v == 0) ? 0.70710678118f : 1.0f;
        f *= 0.25f * cu * cv;

        const int nat = v * 8 + u;
        const size_t block_id = (size_t)blockIdx.y * bw + gbx;
        out[block_id * 64 + nat] = (int16_t)lroundf(f / s_q[nat]);
    }
}

// -----------------------------------------------------------------------------
// 重複使用的資源與時間統計
// -----------------------------------------------------------------------------
namespace {

struct CudaState {
    bool initialized = false;
    uint8_t* d_img = nullptr;
    int16_t* d_out = nullptr;
    uint8_t* h_img = nullptr;  // pinned 暫存區
    int16_t* h_out = nullptr;  // pinned 暫存區
    size_t img_cap = 0, out_cap = 0;
    uint16_t last_q[64] = {0};
    bool q_loaded = false;
    cudaEvent_t ev[4];

    // 時間統計（毫秒），不含第一次呼叫
    int calls = 0;
    double copy_in = 0, h2d = 0, kernel = 0, d2h = 0, copy_out = 0;
};

CudaState g;

double ms_between(std::chrono::steady_clock::time_point a,
                  std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void print_summary() {
    const int n = g.calls - 1;  // 第一次是暖機
    if (n < 1) return;
    const double total = (g.copy_in + g.h2d + g.kernel + g.d2h + g.copy_out) / n;
    std::printf("\n[CUDA dct_quantize breakdown, avg of %d calls, warm-up excluded]\n", n);
    std::printf("  copy to pinned  (CPU): %9.3f ms\n", g.copy_in / n);
    std::printf("  H2D             (GPU): %9.3f ms\n", g.h2d / n);
    std::printf("  kernel          (GPU): %9.3f ms\n", g.kernel / n);
    std::printf("  D2H             (GPU): %9.3f ms\n", g.d2h / n);
    std::printf("  copy from pinned(CPU): %9.3f ms\n", g.copy_out / n);
    std::printf("  total                : %9.3f ms  (transfer + copies %.1f%%)\n", total,
                100.0 * (total - g.kernel / n) / total);
}

void init_once() {
    if (g.initialized) return;
    float cosTab[8][8];
    const double PI = 3.14159265358979323846;
    for (int x = 0; x < 8; ++x)
        for (int u = 0; u < 8; ++u)
            cosTab[x][u] = (float)std::cos((2 * x + 1) * u * PI / 16.0);
    CUDA_CHECK(cudaMemcpyToSymbol(c_cos, cosTab, sizeof(cosTab)));
    for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventCreate(&g.ev[i]));
    std::atexit(print_summary);
    g.initialized = true;
}

void ensure_capacity(size_t img_bytes, size_t out_bytes) {
    if (img_bytes > g.img_cap) {
        if (g.d_img) { cudaFree(g.d_img); cudaFreeHost(g.h_img); }
        CUDA_CHECK(cudaMalloc(&g.d_img, img_bytes));
        CUDA_CHECK(cudaMallocHost(&g.h_img, img_bytes));
        g.img_cap = img_bytes;
    }
    if (out_bytes > g.out_cap) {
        if (g.d_out) { cudaFree(g.d_out); cudaFreeHost(g.h_out); }
        CUDA_CHECK(cudaMalloc(&g.d_out, out_bytes));
        CUDA_CHECK(cudaMallocHost(&g.h_out, out_bytes));
        g.out_cap = out_bytes;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// 和 CPU 版相同簽名的 dct_quantize
// -----------------------------------------------------------------------------
void dct_quantize(const uint8_t* image, int width, int height,
                  const uint16_t qtable[64], int16_t* coeffs) {
    init_once();

    const int bw = blocks_w(width);
    const int bh = blocks_h(height);
    const size_t img_bytes = (size_t)width * height;
    const size_t out_bytes = (size_t)bw * bh * 64 * sizeof(int16_t);
    ensure_capacity(img_bytes, out_bytes);

    // 量化表有變才重新上傳
    if (!g.q_loaded || std::memcmp(g.last_q, qtable, sizeof(g.last_q)) != 0) {
        float q[64];
        for (int i = 0; i < 64; ++i) q[i] = (float)qtable[i];
        CUDA_CHECK(cudaMemcpyToSymbol(c_q, q, sizeof(q)));
        std::memcpy(g.last_q, qtable, sizeof(g.last_q));
        g.q_loaded = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    RANGE_PUSH("copy to pinned");
    std::memcpy(g.h_img, image, img_bytes);
    RANGE_POP();
    auto t1 = std::chrono::steady_clock::now();

    dim3 grid((bw + K - 1) / K, bh);
    dim3 block(64 * K);
    CUDA_CHECK(cudaEventRecord(g.ev[0]));
    CUDA_CHECK(cudaMemcpyAsync(g.d_img, g.h_img, img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(g.ev[1]));
    dct_quant_kernel<<<grid, block>>>(g.d_img, width, height, bw, g.d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(g.ev[2]));
    CUDA_CHECK(cudaMemcpyAsync(g.h_out, g.d_out, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(g.ev[3]));
    CUDA_CHECK(cudaEventSynchronize(g.ev[3]));

    auto t2 = std::chrono::steady_clock::now();
    RANGE_PUSH("copy from pinned");
    std::memcpy(coeffs, g.h_out, out_bytes);
    RANGE_POP();
    auto t3 = std::chrono::steady_clock::now();

    float h2d, ker, d2h;
    CUDA_CHECK(cudaEventElapsedTime(&h2d, g.ev[0], g.ev[1]));
    CUDA_CHECK(cudaEventElapsedTime(&ker, g.ev[1], g.ev[2]));
    CUDA_CHECK(cudaEventElapsedTime(&d2h, g.ev[2], g.ev[3]));

    if (g.calls > 0) {  // 第一次呼叫是暖機，不列入統計
        g.copy_in += ms_between(t0, t1);
        g.h2d += h2d;
        g.kernel += ker;
        g.d2h += d2h;
        g.copy_out += ms_between(t2, t3);
    }
    ++g.calls;
}
