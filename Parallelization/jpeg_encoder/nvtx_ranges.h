// nvtx_ranges.h - 在 Nsight Systems 時間軸上標出各階段（NVTX ranges）
//
// 編譯時加 -DUSE_NVTX 才會啟用；沒加的話這些巨集什麼都不做，
// 不影響一般版本的效能與編譯（CPU 版用 cl 編譯也不需要 CUDA）。
//
// NVTX 是 header-only（nvtx3），nvcc 編譯時會自動找到 CUDA 的 include 路徑，
// 不需要額外連結函式庫。
#ifndef NVTX_RANGES_H
#define NVTX_RANGES_H

#ifdef USE_NVTX
// Windows 上 nvtx3 會引入 windows.h，它把 min/max 定義成巨集，
// 會弄壞 std::min / std::max；NOMINMAX 可以關掉這兩個巨集。
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>
#define RANGE_PUSH(name) nvtxRangePushA(name)
#define RANGE_POP() nvtxRangePop()
#else
#define RANGE_PUSH(name) ((void)0)
#define RANGE_POP() ((void)0)
#endif

#endif
