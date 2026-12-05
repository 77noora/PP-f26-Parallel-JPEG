// =============================================================================
// dct_quant_cuda_coarse.cu - dct_quantize() 的 CUDA 版本（Step 3：thread coarsening）
//
// 和 dct_quant.cpp 裡的 CPU 版有相同的函式簽名（見 jpeg.h），
// 編譯時加 -DUSE_CUDA_DCT 讓 CPU 版的 dct_quantize 不被編進來，
// main.cpp 和 entropy.cpp 完全不用改，就變成「GPU 做 DCT + 量化、
// CPU 做 Entropy」的 CUDA 版 JPEG Encoder。
//
// 這是最終版本使用的 kernel（Step 3）。Step 2 的版本在 dct_quant_cuda.cu，
// 兩者的 host 端流程（記憶體重複使用、pinned 暫存區、計時）相同，只有 kernel 不同。
// 與 CPU 版一致的規格：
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

// =============================================================================
// Step 3：thread coarsening（每個 thread 多做一點事）
//
// Step 2 的問題（Nsight Compute）：每個 thread 只算 1 個係數，
//   每個係數要從 shared memory 讀 32 次（像素 8、中間值 8、cos 16），
//   MIO（shared memory 指令佇列）塞車 → MIO throttle。
//   而且每個值在 thread 內只用一次，放 register 也省不到讀取次數。
//
// Step 3 的做法：每個 8x8 區塊只用 8 個 thread
//   row pass   : thread r 負責第 r 列，讀進 8 個像素（8 次讀取），
//                一次算出這列的 8 個輸出 T[r][0..7]
//                → 每個像素在 register 裡被重複使用 8 次
//   column pass: thread r 負責第 r 行，讀進 8 個中間值，
//                一次算出這行的 8 個輸出 F[0..7][r]
//   每個輸出係數的 DCT 運算只需讀 shared memory 2 次（原本 32 次）；
//   加上量化表與最後寫回前的讀取，整個 kernel 平均約 4 次。
//
// cos 係數不再放 shared memory：
//   迴圈完全展開後，c_cos[x][u] 的 x、u 都是編譯期常數，
//   整個 warp 讀的是「同一個位址」→ constant memory 最擅長的情況（broadcast），
//   編譯器還能把它直接當成 FMA 指令的運算元（c[bank][offset]），
//   不需要另外的讀取指令，也不經過 MIO。
//
// 代價：每個區塊只有 8 個 thread，所以一個 CUDA block 要放 K=32 個區塊
//   （256 個 thread）才夠大；每個 thread 做 8 倍的工作，指令層級平行度（ILP）也變高。
// =============================================================================
static const int K = 32;          // 每個 CUDA block 處理 32 個相鄰 8x8 區塊
static const int THREADS = 8 * K; // 256 個 thread

__constant__ float c_cos[8][8];  // c_cos[x][u] = cos((2x+1) u pi / 16)
__constant__ float c_q[64];      // 量化表（自然順序）

__global__ void dct_quant_kernel(const uint8_t* __restrict__ img, int width,
                                 int height, int bw, int16_t* __restrict__ out) {
    __shared__ float s_pix[K][8][9];   // 像素（已減 128），寬度 9 = padding
    __shared__ float s_tmp[K][8][9];   // row pass 的中間結果
    __shared__ int16_t s_out[K * 64];  // 量化後係數，最後一次 coalesced 寫回
    __shared__ float s_q[64];

    const int tid = threadIdx.x;
    if (tid < 64) s_q[tid] = c_q[tid];

    // (1) 載入像素：8 列 x (8K) 欄，每個 thread 每列讀 1 個（共 8 個）
    //     同一列上連續的 thread 讀連續的位元組 → coalesced
    {
        const int col = tid;              // 0 .. 8K-1
        const int k = col / 8;
        if (blockIdx.x * K + k < bw) {
            const int gx = min((int)blockIdx.x * 8 * K + col, width - 1);
#pragma unroll
            for (int row = 0; row < 8; ++row) {
                const int gy = min((int)blockIdx.y * 8 + row, height - 1);
                s_pix[k][row][col % 8] = (float)img[(size_t)gy * width + gx] - 128.0f;
            }
        }
    }
    __syncthreads();

    const int k = tid / 8;   // 第幾個 8x8 區塊
    const int r = tid % 8;   // row pass：第 r 列；column pass：第 r 行
    const int gbx = blockIdx.x * K + k;
    const bool valid = gbx < bw;

    // (2) row pass：thread 讀一整列 8 個像素，算出 T[r][0..7]
    if (valid) {
        float p[8];
#pragma unroll
        for (int x = 0; x < 8; ++x) p[x] = s_pix[k][r][x];      // 8 次 shared 讀取
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            float t = 0.0f;
#pragma unroll
            for (int x = 0; x < 8; ++x) t += p[x] * c_cos[x][u];  // x、u 為常數
            s_tmp[k][r][u] = t;
        }
    }
    __syncthreads();

    // (3) column pass：thread 讀一整行 8 個中間值，算出 F[0..7][r]，再量化
    if (valid) {
        const int u = r;  // 這個 thread 負責第 u 行（水平頻率 u）
        float q[8];
#pragma unroll
        for (int y = 0; y < 8; ++y) q[y] = s_tmp[k][y][u];      // 8 次 shared 讀取
        const float cu = (u == 0) ? 0.70710678118f : 1.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float f = 0.0f;
#pragma unroll
            for (int y = 0; y < 8; ++y) f += q[y] * c_cos[y][v];  // y、v 為常數
            const float cv = (v == 0) ? 0.70710678118f : 1.0f;
            f *= 0.25f * cu * cv;
            const int nat = v * 8 + u;
            s_out[k * 64 + nat] = (int16_t)lroundf(f / s_q[nat]);
        }
    }
    __syncthreads();

    // (4) 寫回 global memory：s_out 裡 K 個區塊的係數在 out 中是連續的，
    //     thread t 依序寫第 t, t+256, t+512, ... 個 → coalesced
    {
        const size_t base = ((size_t)blockIdx.y * bw + (size_t)blockIdx.x * K) * 64;
        const int nvalid = min(K, bw - (int)blockIdx.x * K) * 64;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * THREADS;
            if (idx < nvalid) out[base + idx] = s_out[idx];
        }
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
    dim3 block(THREADS);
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
