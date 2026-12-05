// main.cpp - 讀 PGM、編碼、寫 JPEG，並輸出各階段時間
// 用法: ./jpeg_cpu input.pgm output.jpg [quality=75] [--dump coeffs.bin] [--runs N]
//                  [--restart N | --restart row] [--sched static|dynamic]
//   --restart 0（預設）：序列 Entropy；--restart row：每一列 block 一段，以 OpenMP 平行編碼
#include "jpeg.h"
#include "nvtx_ranges.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#ifdef _OPENMP
#include <omp.h>
#endif

bool read_pgm(const std::string& path, std::vector<uint8_t>& image,
              int& width, int& height) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    // 讀 header 的一個 token，略過空白與 # 註解
    auto token = [&in]() {
        std::string t;
        int c;
        while ((c = in.get()) != EOF) {
            if (c == '#') { while ((c = in.get()) != EOF && c != '\n') {} continue; }
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                if (!t.empty()) break;
                continue;
            }
            t.push_back((char)c);
        }
        return t;
    };

    if (token() != "P5") return false;
    width = std::atoi(token().c_str());
    height = std::atoi(token().c_str());
    int maxval = std::atoi(token().c_str());
    if (width <= 0 || height <= 0 || maxval != 255) return false;
    if (width > 65535 || height > 65535) return false;

    image.resize((size_t)width * height);
    in.read((char*)image.data(), (std::streamsize)image.size());
    return (size_t)in.gcount() == image.size();
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "usage: %s input.pgm output.jpg [quality=75] [--dump coeffs.bin] [--runs N]"
            " [--restart N | --restart row] [--sched static|dynamic]\n",
            argv[0]);
        return 1;
    }
    int quality = 75, runs = 1;
    int restart = 0;            // 0 = 不用 Restart Markers（原本的單執行緒 Entropy）
    bool restart_row = false;   // --restart row：每一列 block 一段
    bool dynamic_sched = true;  // --sched static|dynamic：平行 Entropy 的 OpenMP 排程方式
    const char* dump_path = nullptr;
    for (int i = 3; i < argc; i++) {
        if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
        else if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--restart") && i + 1 < argc) {
            ++i;
            if (!std::strcmp(argv[i], "row")) restart_row = true;
            else restart = std::atoi(argv[i]);
        }
        else if (!std::strcmp(argv[i], "--sched") && i + 1 < argc)
            dynamic_sched = std::strcmp(argv[++i], "static") != 0;
        else if (argv[i][0] == '-') {  // 打錯的選項直接報錯，避免被當成 quality
            std::fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 1;
        }
        else quality = std::atoi(argv[i]);
    }
    if (runs < 1) runs = 1;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> image;
    int width, height;
    if (!read_pgm(argv[1], image, width, height)) {
        std::fprintf(stderr, "cannot read PGM (need P5, maxval 255): %s\n", argv[1]);
        return 1;
    }
    double t_read = ms_since(t0);

    const int num_blocks = blocks_w(width) * blocks_h(height);
    if (restart_row) restart = blocks_w(width);
    if (restart < 0) restart = 0;
    if (restart > 65535) restart = 65535;  // DRI 欄位是 16 bits
    uint16_t qtable[64];
    build_quant_table(quality, qtable);

    std::vector<int16_t> coeffs((size_t)num_blocks * 64);
    std::vector<uint8_t> scan, file;
    EntropyStats estats;
    double t_dctq = 0, t_entropy = 0, t_pack = 0;

    // 暖機：先呼叫一次、不計時。GPU 版第一次呼叫要初始化 CUDA（可能數百 ms），
    // 不暖機會灌進平均時間；CPU 版也一起暖機，兩邊條件相同。
    dct_quantize(image.data(), width, height, qtable, coeffs.data());
    // 平行 Entropy 也要暖機：OpenMP 第一次進入 parallel region 才建立執行緒，
    // 建立執行緒的成本（數 ms）不應算進計時。
    if (restart > 0) entropy_encode_rst(coeffs.data(), num_blocks, restart, dynamic_sched);

    // 重複 runs 次取平均（不含檔案 I/O）
    for (int r = 0; r < runs; r++) {
        RANGE_PUSH("encode");
        t0 = std::chrono::steady_clock::now();
        RANGE_PUSH("DCT + Quant");
        dct_quantize(image.data(), width, height, qtable, coeffs.data());
        RANGE_POP();
        t_dctq += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        RANGE_PUSH("Entropy");
        scan = entropy_encode_rst(coeffs.data(), num_blocks, restart, dynamic_sched, &estats);
        RANGE_POP();
        t_entropy += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        RANGE_PUSH("Header/pack");
        file = build_jpeg_file(width, height, qtable, scan, restart);
        RANGE_POP();
        t_pack += ms_since(t0);
        RANGE_POP();
    }
    t_dctq /= runs; t_entropy /= runs; t_pack /= runs;

    t0 = std::chrono::steady_clock::now();
    std::ofstream out(argv[2], std::ios::binary);
    out.write((const char*)file.data(), (std::streamsize)file.size());
    out.close();
    double t_write = ms_since(t0);

    if (dump_path) {  // 量化後係數 (int16, 自然順序)，供 CUDA 版逐 block 比對
        std::ofstream d(dump_path, std::ios::binary);
        d.write((const char*)coeffs.data(),
                (std::streamsize)(coeffs.size() * sizeof(int16_t)));
    }

    double t_enc = t_dctq + t_entropy + t_pack;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("image        : %d x %d (%d blocks), quality %d, runs %d\n",
                width, height, num_blocks, quality, runs);
    if (restart > 0) {
        std::printf("entropy      : restart interval %d blocks (%d segments), %d threads, %s schedule\n",
                    restart, (num_blocks + restart - 1) / restart, threads,
                    dynamic_sched ? "dynamic" : "static");
        std::printf("segment size : min %zu / avg %.0f / max %zu bytes (max/avg %.2f)\n",
                    estats.min_bytes, estats.avg_bytes, estats.max_bytes,
                    estats.avg_bytes > 0 ? estats.max_bytes / estats.avg_bytes : 0.0);
    }
    else
        std::printf("entropy      : sequential (no restart markers)\n");
    std::printf("output       : %zu bytes (ratio %.2f)\n", file.size(),
                (double)image.size() / (double)file.size());
    std::printf("read PGM     : %9.3f ms\n", t_read);
    std::printf("DCT + Quant  : %9.3f ms (%5.1f%%)\n", t_dctq, 100 * t_dctq / t_enc);
    std::printf("Entropy      : %9.3f ms (%5.1f%%)\n", t_entropy, 100 * t_entropy / t_enc);
    std::printf("Header/pack  : %9.3f ms (%5.1f%%)\n", t_pack, 100 * t_pack / t_enc);
    std::printf("encode total : %9.3f ms\n", t_enc);
    std::printf("write JPEG   : %9.3f ms\n", t_write);
    return 0;
}
