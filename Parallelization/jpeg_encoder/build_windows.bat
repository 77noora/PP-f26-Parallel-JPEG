@echo off
rem build_windows.bat - build every executable used in the report
rem run inside "x64 Native Tools Command Prompt for VS" (needs cl and nvcc on PATH)
rem GPU arch: sm_86 = RTX 30 series; change -arch for other GPUs

echo [1/5] jpeg_cpu.exe      CPU sequential DCT (entropy: sequential or --restart parallel)
cl /O2 /std:c++17 /EHsc /utf-8 /openmp /nologo main.cpp dct_quant.cpp entropy.cpp /Fe:jpeg_cpu.exe

echo [2/5] jpeg_cpu_mt.exe   CPU with OpenMP DCT (multi-core reference)
cl /O2 /std:c++17 /EHsc /utf-8 /openmp /DPARALLEL_DCT /nologo main.cpp dct_quant.cpp entropy.cpp /Fe:jpeg_cpu_mt.exe

echo [3/5] jpeg_cuda.exe     GPU DCT, Step 3 kernel (final version)
nvcc -O2 -arch=sm_86 -std=c++17 -DUSE_CUDA_DCT -Xcompiler "/O2 /EHsc /utf-8 /wd4819 /openmp" main.cpp dct_quant.cpp entropy.cpp dct_quant_cuda_coarse.cu -o jpeg_cuda.exe

echo [4/5] jpeg_cuda_step2.exe  GPU DCT, Step 2 kernel (for comparison)
nvcc -O2 -arch=sm_86 -std=c++17 -DUSE_CUDA_DCT -Xcompiler "/O2 /EHsc /utf-8 /wd4819 /openmp" main.cpp dct_quant.cpp entropy.cpp dct_quant_cuda.cu -o jpeg_cuda_step2.exe

echo [5/5] jpeg_nvtx.exe     final version with NVTX ranges (for Nsight Systems)
nvcc -O2 -arch=sm_86 -std=c++17 -DUSE_CUDA_DCT -DUSE_NVTX -Xcompiler "/O2 /EHsc /utf-8 /wd4819 /openmp" main.cpp dct_quant.cpp entropy.cpp dct_quant_cuda_coarse.cu -o jpeg_nvtx.exe

del *.obj 2>nul
echo done
