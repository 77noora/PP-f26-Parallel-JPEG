// jpeg.h - 8-bit Grayscale Baseline JPEG Encoder (CPU Sequential)
// 共用介面：CPU 版與 CUDA 版都依照這份宣告。
#ifndef JPEG_H
#define JPEG_H

#include <cstdint>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// 資料格式約定（CPU / CUDA 兩邊一致）
//   影像     : uint8_t，row-major，width * height
//   係數     : int16_t，每個 block 64 個值，「自然順序」(row-major, 不做 zigzag)
//   block 順序: 由左到右、由上到下 (raster order)
//               第 b 個 block 的係數位於 coeffs[b*64 .. b*64+63]
//   寬高不是 8 的倍數時，以邊緣像素複製補到 8 的倍數
// ---------------------------------------------------------------------------

inline int blocks_w(int width)  { return (width  + 7) / 8; }
inline int blocks_h(int height) { return (height + 7) / 8; }

// 依 IJG 公式由 quality (1~100) 產生量化表（自然順序，值域 1~255）
void build_quant_table(int quality, uint16_t qtable[64]);

// ★ 要被 CUDA 版整個替換的函式 ★
// 輸入整張影像，輸出所有 block 量化後的係數。
//   coeffs 需事先配置 blocks_w(width) * blocks_h(height) * 64 個 int16_t
// 流程：邊緣補齊 -> 像素減 128 -> 浮點 8x8 DCT -> 除以量化值 -> 四捨五入
//       (0.5 往遠離 0 的方向進位)
void dct_quantize(const uint8_t* image, int width, int height,
                  const uint16_t qtable[64], int16_t* coeffs);

// Zigzag + DC 差分 + AC Run-Length + Huffman，回傳含 byte stuffing 的 scan data
std::vector<uint8_t> entropy_encode(const int16_t* coeffs, int num_blocks);

// 平行化 Entropy（Restart Markers + OpenMP）
//   restart_interval = 每幾個 block 插一個 Restart Marker（RSTn）。
//   每一段的 DC 差分都從 0 重新開始，所以各段可以由不同執行緒同時編碼，
//   最後依序接起來，段與段之間放 RST0~RST7 標記。
//   restart_interval <= 0 時直接呼叫原本的 entropy_encode（單執行緒）。
//   dynamic_sched = true  : schedule(dynamic, 4)，做完的執行緒再去拿下一批（負載平衡較好）
//                   false : schedule(static)，事先平均切給每個執行緒（負載可能不平均）
//   stats 不為 nullptr 時，回傳各段壓縮後大小的統計，用來分析負載平衡
struct EntropyStats {
    int segments = 0;
    size_t min_bytes = 0, max_bytes = 0;
    double avg_bytes = 0.0;
};
std::vector<uint8_t> entropy_encode_rst(const int16_t* coeffs, int num_blocks,
                                        int restart_interval, bool dynamic_sched = true,
                                        EntropyStats* stats = nullptr);

// 組出完整 JPEG 檔案內容 (SOI ... EOI)
//   restart_interval > 0 時會多寫一個 DRI 標記，告訴解碼器每幾個 block 有 RST
std::vector<uint8_t> build_jpeg_file(int width, int height,
                                     const uint16_t qtable[64],
                                     const std::vector<uint8_t>& scan_data,
                                     int restart_interval = 0);

// PGM (P5, maxval 255) 讀檔
bool read_pgm(const std::string& path, std::vector<uint8_t>& image,
              int& width, int& height);

#endif
