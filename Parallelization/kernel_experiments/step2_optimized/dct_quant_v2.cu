// =============================================================================
// Step 2: 優化版 CUDA 8x8 DCT + JPEG 量化（灰階）
//
// 這支程式會把 Step 1 的 naive 版本和優化版本放在一起跑，直接印出對照：
//
//   [A] 資料搬移：pageable memory  vs  pinned memory
//   [B] kernel  ：naive            vs  shared memory + 可分離 DCT
//   [C] 執行緒配置實驗：每個 CUDA block 處理 K = 1, 2, 4, 8 個影像區塊
//   [D] GPU 端總時間（H2D + kernel + D2H）：Step 1 組合 vs Step 2 組合
//
// 用法:   dct_v2.exe input.pgm output.bin [quality=50] [--zigzag] [--k=4]
// 輸出:   output.bin 是「優化版 kernel」的結果，格式和 Step 1 完全相同
//         （int16，[block 列][block 行][64]，自然順序或 zigzag），
//         所以可以直接用同一支 verify.py 驗證。
// =============================================================================

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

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

// ------------------------------------------------------------ 共用的常數表
// c_cos[x][u] = cos((2x+1) u pi / 16)
__constant__ float c_cos[8][8];
// 量化表（自然順序 index = v*8+u），已依 quality 縮放
__constant__ int c_quant[64];
// c_zz_pos[nat] = 自然順序 index 'nat' 在 zigzag 順序中的位置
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

// 四捨五入：0.5 往遠離 0 的方向進位（和 verify.py、規格一致）
__device__ __forceinline__ int round_half_away(float q) {
    return (int)(q >= 0.0f ? floorf(q + 0.5f) : -floorf(-q + 0.5f));
}

// =============================================================================
// Kernel 1：naive（和 Step 1 相同，留著當對照組）
//   一個 CUDA block = 一個 8x8 影像區塊，64 個 thread 各算一個係數。
//   每個 thread 做 64 次乘加，像素直接從 global memory 讀。
//   另一個隱藏問題：c_cos[x][u] 在同一個 warp 裡 u 不同 → 讀 constant memory
//   的位址不同，constant memory 只有在「整個 warp 讀同一個位址」時最快，
//   不同位址會被拆成多次讀取（serialization）。
// =============================================================================
__global__ void dct_quant_naive(const uint8_t* __restrict__ img, int padded_w,
                                int16_t* __restrict__ out, int use_zigzag) {
    const int u = threadIdx.x;
    const int v = threadIdx.y;
    const int base_x = blockIdx.x * 8;
    const int base_y = blockIdx.y * 8;

    float sum = 0.0f;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            float p = (float)img[(base_y + y) * padded_w + (base_x + x)] - 128.0f;
            sum += p * c_cos[x][u] * c_cos[y][v];
        }
    const float cu = (u == 0) ? 0.70710678118f : 1.0f;
    const float cv = (v == 0) ? 0.70710678118f : 1.0f;
    const float F = 0.25f * cu * cv * sum;

    const int nat = v * 8 + u;
    const int qi = round_half_away(F / (float)c_quant[nat]);
    const int slot = use_zigzag ? c_zz_pos[nat] : nat;
    const int block_id = blockIdx.y * gridDim.x + blockIdx.x;
    out[block_id * 64 + slot] = (int16_t)qi;
}

// =============================================================================
// Kernel 2：優化版（shared memory + 可分離 DCT）
//
// 一個 CUDA block 處理「同一列上相鄰的 K 個」8x8 影像區塊，共 64*K 個 thread。
//
// 優化 1：可分離（separable）DCT
//   2D DCT 可以拆成「先對 8 個 row 做 1D DCT，再對 8 個 column 做 1D DCT」。
//     row pass   : T[y][u] = sum_x P[y][x] * cos(x,u)        （8 次乘加）
//     column pass: F[v][u] = sum_y T[y][u] * cos(y,v)        （8 次乘加）
//   每個係數從 64 次乘加降到 16 次，計算量變成 1/4。
//   代價：row pass 的結果要給別的 thread 用，所以要存到 shared memory，
//   中間要 __syncthreads() 等所有 thread 算完。
//
// 優化 2：shared memory
//   - 像素只從 global memory 讀一次（每個 thread 讀 1 個），之後都讀 shared。
//   - cos 表、量化表、zigzag 表也先搬到 shared memory，避開上面提到的
//     constant memory「不同位址被拆成多次讀取」的問題。
//
// 優化 3：coalesced（合併）的 global memory 存取
//   - 讀像素時，連續的 thread 讀「同一列上連續的位元組」：
//     thread t 讀第 (t / 8K) 列、第 (t % 8K) 欄。K=4 時一個 warp 剛好讀
//     一列上連續 32 bytes，一次記憶體交易就搞定。
//   - 寫結果時，同一個影像區塊的 64 個係數是連續位址，由連續的 thread 寫入。
//
// 優化 4：避免 shared memory bank conflict
//   陣列寬度用 9（8+1 padding），讓同一個 warp 存取不同影像區塊時
//   落在不同的 bank，不會互相排隊。
//
// 為什麼一個 block 處理 K 個影像區塊？
//   K=1 時每個 block 只有 64 個 thread，RTX 3060 每個 SM 最多同時跑 16 個
//   block，64 x 16 = 1024 個 thread，只用到 SM 上限 1536 的 2/3。
//   K 越大 block 越大，可以塞滿 SM，但也更吃 shared memory。
//   這就是 proposal 裡說的「Thread Mapping 對效能的影響」，程式會把
//   K = 1, 2, 4, 8 都跑一次給你比較。
// =============================================================================
template <int K>
__global__ void dct_quant_smem(const uint8_t* __restrict__ img, int padded_w,
                               int blocks_x, int16_t* __restrict__ out,
                               int use_zigzag) {
    __shared__ float s_pix[K][8][9];  // 像素（已減 128），寬度 9 = padding
    __shared__ float s_tmp[K][8][9];  // row pass 的中間結果
    __shared__ float s_cos[8][8];
    __shared__ float s_q[64];
    __shared__ int s_zz[64];

    const int tid = threadIdx.x;  // 0 .. 64*K-1

    // ---- (0) 常數表搬到 shared memory（前 64 個 thread 負責）
    if (tid < 64) {
        s_cos[tid / 8][tid % 8] = c_cos[tid / 8][tid % 8];
        s_q[tid] = (float)c_quant[tid];
        s_zz[tid] = c_zz_pos[tid];
    }

    // ---- (1) 載入像素：coalesced，thread t 讀第 row 列、第 col 欄
    {
        const int row = tid / (8 * K);       // 0..7
        const int col = tid % (8 * K);       // 0..8K-1
        const int k = col / 8;               // 第幾個影像區塊
        const int x = col % 8;
        const int gbx = blockIdx.x * K + k;  // 影像區塊在整張圖的 x 編號
        if (gbx < blocks_x) {
            const int gx = blockIdx.x * 8 * K + col;
            const int gy = blockIdx.y * 8 + row;
            s_pix[k][row][x] = (float)img[gy * padded_w + gx] - 128.0f;
        }
    }
    __syncthreads();

    // 計算階段的 thread 對應：每 64 個 thread 負責一個影像區塊
    const int k = tid / 64;
    const int w = tid % 64;
    const int a = w / 8;  // row pass 時代表 y，column pass 時代表 v
    const int u = w % 8;
    const bool valid = (blockIdx.x * K + k) < blocks_x;

    // ---- (2) row pass：T[y][u] = sum_x P[y][x] * cos(x,u)
    if (valid) {
        float t = 0.0f;
#pragma unroll
        for (int x = 0; x < 8; ++x) t += s_pix[k][a][x] * s_cos[x][u];
        s_tmp[k][a][u] = t;
    }
    __syncthreads();  // 注意：__syncthreads 不能放在 if 裡面，所有 thread 都要到

    // ---- (3) column pass：F[v][u] = sum_y T[y][u] * cos(y,v)，再量化
    if (valid) {
        const int v = a;
        float f = 0.0f;
#pragma unroll
        for (int y = 0; y < 8; ++y) f += s_tmp[k][y][u] * s_cos[y][v];
        const float cu = (u == 0) ? 0.70710678118f : 1.0f;
        const float cv = (v == 0) ? 0.70710678118f : 1.0f;
        f *= 0.25f * cu * cv;

        const int nat = v * 8 + u;
        const int qi = round_half_away(f / s_q[nat]);
        const int slot = use_zigzag ? s_zz[nat] : nat;
        const int block_id = blockIdx.y * blocks_x + (blockIdx.x * K + k);
        out[block_id * 64 + slot] = (int16_t)qi;
    }
}

// 依 K 啟動對應的 template kernel
static void launch_smem(int K, const uint8_t* d_img, int pw, int bx, int by,
                        int16_t* d_out, int use_zigzag) {
    dim3 grid((bx + K - 1) / K, by);
    dim3 block(64 * K);
    switch (K) {
        case 1: dct_quant_smem<1><<<grid, block>>>(d_img, pw, bx, d_out, use_zigzag); break;
        case 2: dct_quant_smem<2><<<grid, block>>>(d_img, pw, bx, d_out, use_zigzag); break;
        case 4: dct_quant_smem<4><<<grid, block>>>(d_img, pw, bx, d_out, use_zigzag); break;
        case 8: dct_quant_smem<8><<<grid, block>>>(d_img, pw, bx, d_out, use_zigzag); break;
        default: fprintf(stderr, "K must be 1, 2, 4 or 8\n"); exit(1);
    }
}

// ------------------------------------------------------------------ 工具函式
static bool read_pgm(const char* path, std::vector<uint8_t>& data, int& w, int& h) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char magic[3] = {0};
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) { fclose(f); return false; }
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
    w = vals[0]; h = vals[1];
    fgetc(f);
    if (vals[2] != 255) { fclose(f); return false; }
    data.resize((size_t)w * h);
    size_t n = fread(data.data(), 1, data.size(), f);
    fclose(f);
    return n == data.size();
}

// 用 CUDA Events 量一段 GPU 工作的時間（毫秒）
struct GpuTimer {
    cudaEvent_t a, b;
    GpuTimer() { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
    ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { CUDA_CHECK(cudaEventRecord(a)); }
    float stop() {
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

static const int kIters = 20;  // 每個量測重複次數，取平均

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s input.pgm output.bin [quality=50] [--zigzag] [--k=4]\n", argv[0]);
        return 1;
    }
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    int quality = 50, use_zigzag = 0, K = 4;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--zigzag") == 0) use_zigzag = 1;
        else if (strncmp(argv[i], "--k=", 4) == 0) K = atoi(argv[i] + 4);
        else quality = atoi(argv[i]);
    }
    quality = std::max(1, std::min(100, quality));
    if (K != 1 && K != 2 && K != 4 && K != 8) { fprintf(stderr, "--k must be 1, 2, 4 or 8\n"); return 1; }

    // ---- 讀圖、補邊到 8 的倍數
    std::vector<uint8_t> img;
    int w, h;
    if (!read_pgm(in_path, img, w, h)) {
        fprintf(stderr, "failed to read binary PGM (P5, maxval 255): %s\n", in_path);
        return 1;
    }
    const int pw = (w + 7) / 8 * 8, ph = (h + 7) / 8 * 8;
    const int bx = pw / 8, by = ph / 8;
    const size_t n_blocks = (size_t)bx * by;
    const size_t img_bytes = (size_t)pw * ph;
    const size_t out_bytes = n_blocks * 64 * sizeof(int16_t);

    std::vector<uint8_t> h_img_pageable(img_bytes);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x)
            h_img_pageable[(size_t)y * pw + x] =
                img[(size_t)std::min(y, h - 1) * w + std::min(x, w - 1)];
    std::vector<int16_t> h_out_pageable(n_blocks * 64);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("image %dx%d -> padded %dx%d, %zu blocks, quality %d, %s order, K=%d\n\n",
           w, h, pw, ph, n_blocks, quality, use_zigzag ? "zigzag" : "natural", K);

    // ---- 常數表
    float cosTab[8][8];
    for (int x = 0; x < 8; ++x)
        for (int u = 0; u < 8; ++u)
            cosTab[x][u] = (float)cos((2 * x + 1) * u * kPi / 16.0);
    const int scale = (quality < 50) ? (5000 / quality) : (200 - 2 * quality);
    int quant[64], zzPos[64];
    for (int i = 0; i < 64; ++i) {
        int q = (kStdLumaQuant[i] * scale + 50) / 100;
        quant[i] = q < 1 ? 1 : (q > 255 ? 255 : q);
    }
    for (int i = 0; i < 64; ++i) zzPos[kZigzag[i]] = i;
    CUDA_CHECK(cudaMemcpyToSymbol(c_cos, cosTab, sizeof(cosTab)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_quant, quant, sizeof(quant)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_zz_pos, zzPos, sizeof(zzPos)));

    // ---- device 記憶體
    uint8_t* d_img = nullptr;
    int16_t *d_out_naive = nullptr, *d_out_smem = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_naive, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_smem, out_bytes));

    // ---- pinned（page-locked）host 記憶體
    // 一般的 malloc/vector 是 pageable memory：作業系統可能把它換出到硬碟，
    // GPU 的 DMA 不能直接讀，所以 CUDA 要先複製到一塊內部的 pinned 暫存區再傳。
    // cudaMallocHost 直接配置 pinned memory，省掉這次複製，傳輸更快。
    uint8_t* h_img_pinned = nullptr;
    int16_t* h_out_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_img_pinned, img_bytes));
    CUDA_CHECK(cudaMallocHost(&h_out_pinned, out_bytes));
    memcpy(h_img_pinned, h_img_pageable.data(), img_bytes);

    GpuTimer timer;

    // 暖機：第一次呼叫 CUDA 會有初始化成本，不要算進量測
    CUDA_CHECK(cudaMemcpy(d_img, h_img_pageable.data(), img_bytes, cudaMemcpyHostToDevice));
    dct_quant_naive<<<dim3(bx, by), dim3(8, 8)>>>(d_img, pw, d_out_naive, use_zigzag);
    for (int kk : {1, 2, 4, 8}) launch_smem(kk, d_img, pw, bx, by, d_out_smem, use_zigzag);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ================================================== [A] 資料搬移
    float h2d_page = 0, d2h_page = 0, h2d_pin = 0, d2h_pin = 0;
    for (int i = 0; i < kIters; ++i) {
        timer.start();
        CUDA_CHECK(cudaMemcpy(d_img, h_img_pageable.data(), img_bytes, cudaMemcpyHostToDevice));
        h2d_page += timer.stop();
        timer.start();
        CUDA_CHECK(cudaMemcpy(h_out_pageable.data(), d_out_naive, out_bytes, cudaMemcpyDeviceToHost));
        d2h_page += timer.stop();
        timer.start();
        CUDA_CHECK(cudaMemcpy(d_img, h_img_pinned, img_bytes, cudaMemcpyHostToDevice));
        h2d_pin += timer.stop();
        timer.start();
        CUDA_CHECK(cudaMemcpy(h_out_pinned, d_out_naive, out_bytes, cudaMemcpyDeviceToHost));
        d2h_pin += timer.stop();
    }
    h2d_page /= kIters; d2h_page /= kIters; h2d_pin /= kIters; d2h_pin /= kIters;
    auto gbps = [](size_t bytes, float ms) { return bytes / (ms * 1e6); };

    printf("[A] Data transfer (avg of %d)            pageable      pinned   speedup\n", kIters);
    printf("    H2D  %7.1f MB                     %8.3f ms %8.3f ms   %5.2fx\n",
           img_bytes / 1e6, h2d_page, h2d_pin, h2d_page / h2d_pin);
    printf("    D2H  %7.1f MB                     %8.3f ms %8.3f ms   %5.2fx\n",
           out_bytes / 1e6, d2h_page, d2h_pin, d2h_page / d2h_pin);
    printf("    bandwidth H2D                      %6.1f GB/s  %6.1f GB/s\n",
           gbps(img_bytes, h2d_page), gbps(img_bytes, h2d_pin));
    printf("    bandwidth D2H                      %6.1f GB/s  %6.1f GB/s\n\n",
           gbps(out_bytes, d2h_page), gbps(out_bytes, d2h_pin));

    // ================================================== [B][C] kernel
    timer.start();
    for (int i = 0; i < kIters; ++i)
        dct_quant_naive<<<dim3(bx, by), dim3(8, 8)>>>(d_img, pw, d_out_naive, use_zigzag);
    const float t_naive = timer.stop() / kIters;
    CUDA_CHECK(cudaGetLastError());

    float t_smem[9] = {0};
    for (int kk : {1, 2, 4, 8}) {
        timer.start();
        for (int i = 0; i < kIters; ++i) launch_smem(kk, d_img, pw, bx, by, d_out_smem, use_zigzag);
        t_smem[kk] = timer.stop() / kIters;
        CUDA_CHECK(cudaGetLastError());
    }

    const double mpix = (double)img_bytes / 1e6;
    printf("[B] Kernel time (avg of %d)\n", kIters);
    printf("    naive  (Step 1)                     %8.3f ms   %8.1f Mpixel/s\n",
           t_naive, mpix / (t_naive / 1e3));
    printf("    shared + separable, K=%d            %8.3f ms   %8.1f Mpixel/s   %5.2fx vs naive\n\n",
           K, t_smem[K], mpix / (t_smem[K] / 1e3), t_naive / t_smem[K]);

    printf("[C] Thread mapping: image blocks per CUDA block (K)\n");
    for (int kk : {1, 2, 4, 8})
        printf("    K=%d  (%3d threads/block)           %8.3f ms   %5.2fx vs naive%s\n",
               kk, 64 * kk, t_smem[kk], t_naive / t_smem[kk], kk == K ? "   <- used for output" : "");
    printf("\n");

    // ================================================== [D] GPU 端總時間
    const float total1 = h2d_page + t_naive + d2h_page;
    const float total2 = h2d_pin + t_smem[K] + d2h_pin;
    printf("[D] GPU-side total = H2D + kernel + D2H\n");
    printf("    Step 1 (pageable + naive)           %8.3f ms   (transfer %4.1f%%)\n",
           total1, 100.0f * (h2d_page + d2h_page) / total1);
    printf("    Step 2 (pinned + shared, K=%d)       %8.3f ms   (transfer %4.1f%%)\n",
           K, total2, 100.0f * (h2d_pin + d2h_pin) / total2);
    printf("    speedup                             %8.2fx\n\n", total1 / total2);

    // ================================================== 輸出 + 兩版互相比對
    launch_smem(K, d_img, pw, bx, by, d_out_smem, use_zigzag);
    dct_quant_naive<<<dim3(bx, by), dim3(8, 8)>>>(d_img, pw, d_out_naive, use_zigzag);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out_pinned, d_out_smem, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pageable.data(), d_out_naive, out_bytes, cudaMemcpyDeviceToHost));

    size_t diff = 0, big = 0;
    for (size_t i = 0; i < n_blocks * 64; ++i) {
        int d = std::abs((int)h_out_pinned[i] - (int)h_out_pageable[i]);
        if (d > 0) ++diff;
        if (d > 1) ++big;
    }
    printf("naive vs optimized: %zu coefficients differ by 1, %zu differ by more than 1%s\n",
           diff - big, big, big ? "   <-- BUG!" : "");

    FILE* fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "cannot open %s for writing\n", out_path); return 1; }
    fwrite(h_out_pinned, sizeof(int16_t), n_blocks * 64, fo);
    fclose(fo);
    printf("wrote %s (optimized kernel output)\n", out_path);

    cudaFreeHost(h_img_pinned);
    cudaFreeHost(h_out_pinned);
    cudaFree(d_img);
    cudaFree(d_out_naive);
    cudaFree(d_out_smem);
    return 0;
}
