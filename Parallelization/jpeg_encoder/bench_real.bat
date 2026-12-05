@echo off
rem bench_real.bat - run all configurations on each image
rem usage: bench_real.bat real1.pgm real2.pgm real3.pgm
set OMP_NUM_THREADS=10
for %%f in (%*) do (
  echo.
  echo ================ %%f ================
  echo [1] CPU sequential
  jpeg_cpu.exe %%f s.jpg 75 --runs 5 | findstr /C:"image" /C:"output" /C:"DCT" /C:"Entropy" /C:"encode total"
  echo [2] CPU + parallel entropy, static
  jpeg_cpu.exe %%f t.jpg 75 --runs 5 --restart row --sched static | findstr /C:"segment" /C:"Entropy" /C:"encode total"
  echo [3] CPU + parallel entropy, dynamic
  jpeg_cpu.exe %%f d.jpg 75 --runs 5 --restart row --sched dynamic | findstr /C:"Entropy" /C:"encode total"
  echo [4] GPU DCT + sequential entropy
  jpeg_cuda.exe %%f g.jpg 75 --runs 5 | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
  echo [5] GPU DCT + parallel entropy, dynamic
  jpeg_cuda.exe %%f h.jpg 75 --runs 5 --restart row --sched dynamic | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
  echo [check]
  python verify.py same s.jpg d.jpg
  python verify.py same g.jpg h.jpg
  python verify.py check %%f h.jpg
)
