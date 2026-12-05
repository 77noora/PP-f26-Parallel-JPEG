# Linux / g++ 用的 Makefile（Windows 請用 build_windows.bat）
#   make            -> jpeg_cpu      CPU 版（序列 DCT；Entropy 可用 --restart 平行化）
#   make jpeg_cpu_mt-> jpeg_cpu_mt   CPU 版，DCT 也用 OpenMP 平行化（多核心對照組）
#   make jpeg_cuda  -> jpeg_cuda     GPU DCT（Step 3 kernel）+ CPU Entropy，需要 nvcc
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -fopenmp
NVCC     ?= nvcc
SRC      = main.cpp dct_quant.cpp entropy.cpp
HDR      = jpeg.h nvtx_ranges.h

jpeg_cpu: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

jpeg_cpu_mt: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -DPARALLEL_DCT -o $@ $(SRC)

jpeg_cuda: $(SRC) $(HDR) dct_quant_cuda_coarse.cu
	$(NVCC) -O2 -std=c++17 -DUSE_CUDA_DCT -Xcompiler -fopenmp -o $@ $(SRC) dct_quant_cuda_coarse.cu

clean:
	rm -f jpeg_cpu jpeg_cpu_mt jpeg_cuda

.PHONY: clean
