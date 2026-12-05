// entropy.cpp - Zigzag、DC 差分、AC Run-Length、Huffman 編碼，以及 JPEG 檔案組裝
#include "jpeg.h"
#include "nvtx_ranges.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

// ZIGZAG[i] = zigzag 順序第 i 個係數在自然順序中的位置
static const uint8_t ZIGZAG[64] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

// T.81 Annex K, Table K.3：亮度 DC Huffman 表
static const uint8_t DC_BITS[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
static const uint8_t DC_VALS[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

// T.81 Annex K, Table K.5：亮度 AC Huffman 表
static const uint8_t AC_BITS[16] = {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
static const uint8_t AC_VALS[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
    0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
    0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
    0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9,
    0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4,
    0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

// 由 BITS / HUFFVAL 產生每個 symbol 的 (code, length)（T.81 Annex C）
struct HuffTable {
    uint16_t code[256];
    uint8_t len[256];
    HuffTable(const uint8_t bits[16], const uint8_t* vals) {
        for (int i = 0; i < 256; i++) { code[i] = 0; len[i] = 0; }
        uint16_t c = 0;
        int k = 0;
        for (int l = 1; l <= 16; l++) {
            for (int i = 0; i < bits[l - 1]; i++) {
                code[vals[k]] = c++;
                len[vals[k]] = (uint8_t)l;
                k++;
            }
            c <<= 1;
        }
    }
};
static const HuffTable DC_TABLE(DC_BITS, DC_VALS);
static const HuffTable AC_TABLE(AC_BITS, AC_VALS);

// 位元輸出：MSB first，輸出 0xFF 後自動補 0x00 (byte stuffing)
class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}
    void put(uint32_t bits, int n) {
        acc_ = (acc_ << n) | (bits & ((1u << n) - 1));
        cnt_ += n;
        while (cnt_ >= 8) {
            uint8_t b = (uint8_t)(acc_ >> (cnt_ - 8));
            out_.push_back(b);
            if (b == 0xFF) out_.push_back(0x00);
            cnt_ -= 8;
        }
    }
    void flush() {  // 不足一個 byte 的部分補 1
        if (cnt_ > 0) put((1u << (8 - cnt_)) - 1, 8 - cnt_);
    }
private:
    std::vector<uint8_t>& out_;
    uint64_t acc_ = 0;
    int cnt_ = 0;
};

// category = 表示 |v| 所需的 bit 數
static inline int category(int v) {
    int a = std::abs(v), n = 0;
    while (a) { n++; a >>= 1; }
    return n;
}
// 附加位元：正數直接寫，負數寫 (v - 1) 的低 n 位
static inline uint32_t extra_bits(int v, int n) {
    return (uint32_t)(v >= 0 ? v : v - 1) & ((1u << n) - 1);
}

// 編碼第 begin ~ end-1 個 block 成一段獨立的位元流：
// DC 預測值從 0 開始，結尾補 1 對齊到 byte。
// 序列版（整張影像一段）與平行版（每個 restart interval 一段）共用這個函式。
static void encode_segment(const int16_t* coeffs, int begin, int end,
                           std::vector<uint8_t>& out) {
    BitWriter bw(out);
    int prev_dc = 0;  // 每一段開頭，DC 預測值為 0
    for (int b = begin; b < end; b++) {
        const int16_t* blk = coeffs + (size_t)b * 64;

        // Zigzag 重排
        int zz[64];
        for (int i = 0; i < 64; i++) zz[i] = blk[ZIGZAG[i]];

        // DC：與前一個 block 的 DC 做差分
        int diff = zz[0] - prev_dc;
        prev_dc = zz[0];
        int n = category(diff);
        bw.put(DC_TABLE.code[n], DC_TABLE.len[n]);
        if (n) bw.put(extra_bits(diff, n), n);

        // AC：(run, size) + 附加位元
        int run = 0;
        for (int i = 1; i < 64; i++) {
            int v = zz[i];
            if (v == 0) { run++; continue; }
            while (run >= 16) {  // ZRL：連續 16 個 0
                bw.put(AC_TABLE.code[0xF0], AC_TABLE.len[0xF0]);
                run -= 16;
            }
            if (v > 1023) v = 1023;    // Baseline AC 最大為 10 bits
            if (v < -1023) v = -1023;
            n = category(v);
            int sym = (run << 4) | n;
            bw.put(AC_TABLE.code[sym], AC_TABLE.len[sym]);
            bw.put(extra_bits(v, n), n);
            run = 0;
        }
        if (run > 0) bw.put(AC_TABLE.code[0x00], AC_TABLE.len[0x00]);  // EOB
    }
    bw.flush();
}

// 序列版：整張影像當成一段（不使用 Restart Markers）
std::vector<uint8_t> entropy_encode(const int16_t* coeffs, int num_blocks) {
    std::vector<uint8_t> out;
    out.reserve((size_t)num_blocks * 16);
    encode_segment(coeffs, 0, num_blocks, out);
    return out;
}

// ------------------- 平行化 Entropy（Restart Markers + OpenMP） -------------------

std::vector<uint8_t> entropy_encode_rst(const int16_t* coeffs, int num_blocks,
                                        int restart_interval, bool dynamic_sched,
                                        EntropyStats* stats) {
    if (restart_interval <= 0) return entropy_encode(coeffs, num_blocks);

    const int ri = restart_interval;
    const int nseg = (num_blocks + ri - 1) / ri;
    std::vector<std::vector<uint8_t>> seg(nseg);

    // 每一段互相獨立 → 交給多個執行緒同時編碼。
    // 各段的壓縮後長度不同（平滑區域短、細節多的區域長），工作量不平均：
    //   dynamic：執行緒做完一批（4 段）就再去拿下一批，自動平衡負載
    //   static ：開始前就把段數平均切給每個執行緒，可能有人先做完在等
    if (dynamic_sched) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int s = 0; s < nseg; s++) {
            const int b0 = s * ri;
            const int b1 = (std::min)(b0 + ri, num_blocks);
            seg[s].reserve((size_t)(b1 - b0) * 16);
            RANGE_PUSH("segment");  // 時間軸上每個執行緒處理每一段的區間
            encode_segment(coeffs, b0, b1, seg[s]);
            RANGE_POP();
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < nseg; s++) {
            const int b0 = s * ri;
            const int b1 = (std::min)(b0 + ri, num_blocks);
            seg[s].reserve((size_t)(b1 - b0) * 16);
            RANGE_PUSH("segment");  // 時間軸上每個執行緒處理每一段的區間
            encode_segment(coeffs, b0, b1, seg[s]);
            RANGE_POP();
        }
    }

    if (stats) {
        stats->segments = nseg;
        stats->min_bytes = seg[0].size();
        stats->max_bytes = seg[0].size();
        size_t sum = 0;
        for (const auto& v : seg) {
            stats->min_bytes = (std::min)(stats->min_bytes, v.size());
            stats->max_bytes = (std::max)(stats->max_bytes, v.size());
            sum += v.size();
        }
        stats->avg_bytes = (double)sum / nseg;
    }

    // 依序接起來，段與段之間插入 RST0, RST1, ..., RST7, RST0, ...
    RANGE_PUSH("concat segments");
    size_t total = 0;
    for (const auto& v : seg) total += v.size() + 2;
    std::vector<uint8_t> out;
    out.reserve(total);
    for (int s = 0; s < nseg; s++) {
        out.insert(out.end(), seg[s].begin(), seg[s].end());
        if (s + 1 < nseg) {
            out.push_back(0xFF);
            out.push_back((uint8_t)(0xD0 + (s & 7)));
        }
    }
    RANGE_POP();
    return out;
}

// ----------------------------- JPEG 檔案組裝 -----------------------------

static void put16(std::vector<uint8_t>& f, int v) {
    f.push_back((uint8_t)(v >> 8));
    f.push_back((uint8_t)(v & 0xFF));
}

static void put_dht(std::vector<uint8_t>& f, int table_class, const uint8_t bits[16],
                    const uint8_t* vals, int nvals) {
    put16(f, 0xFFC4);
    put16(f, 2 + 1 + 16 + nvals);
    f.push_back((uint8_t)(table_class << 4));  // Tc | Th(=0)
    f.insert(f.end(), bits, bits + 16);
    f.insert(f.end(), vals, vals + nvals);
}

std::vector<uint8_t> build_jpeg_file(int width, int height,
                                     const uint16_t qtable[64],
                                     const std::vector<uint8_t>& scan_data,
                                     int restart_interval) {
    std::vector<uint8_t> f;
    f.reserve(scan_data.size() + 400);

    put16(f, 0xFFD8);  // SOI

    put16(f, 0xFFE0);  // APP0 (JFIF)
    put16(f, 16);
    const uint8_t jfif[] = {'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    f.insert(f.end(), jfif, jfif + sizeof(jfif));

    put16(f, 0xFFDB);  // DQT：表值必須以 zigzag 順序寫入
    put16(f, 67);
    f.push_back(0x00);  // 8-bit 精度, table id 0
    for (int i = 0; i < 64; i++) f.push_back((uint8_t)qtable[ZIGZAG[i]]);

    put16(f, 0xFFC0);  // SOF0 (Baseline)
    put16(f, 11);
    f.push_back(8);     // 取樣精度
    put16(f, height);   // 注意：高度在前
    put16(f, width);
    f.push_back(1);     // 1 個 component (灰階)
    f.push_back(1);     // component id
    f.push_back(0x11);  // 取樣因子 1x1
    f.push_back(0);     // 量化表 id

    put_dht(f, 0, DC_BITS, DC_VALS, 12);
    put_dht(f, 1, AC_BITS, AC_VALS, 162);

    if (restart_interval > 0) {  // DRI：每 restart_interval 個 MCU（灰階 = 1 個 block）一個 RST
        put16(f, 0xFFDD);
        put16(f, 4);
        put16(f, restart_interval);
    }

    put16(f, 0xFFDA);  // SOS
    put16(f, 8);
    f.push_back(1);     // 1 個 component
    f.push_back(1);     // component id
    f.push_back(0x00);  // DC table 0 / AC table 0
    f.push_back(0);     // Ss
    f.push_back(63);    // Se
    f.push_back(0);     // Ah/Al

    f.insert(f.end(), scan_data.begin(), scan_data.end());

    put16(f, 0xFFD9);  // EOI
    return f;
}
