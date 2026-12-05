@echo off
rem rerun_all.bat - re-measure the three older experiments with the OpenMP warm-up fix
rem usage: rerun_all.bat > rerun_results.txt
rem needs: jpeg_cpu.exe, jpeg_cuda.exe, test2048.pgm, test8192.pgm, imb8192.pgm

echo ===== [A] 2048 four combinations (10 threads, runs 5) =====
set OMP_NUM_THREADS=10
echo [A1] CPU DCT + sequential entropy
jpeg_cpu.exe test2048.pgm a1.jpg 75 --runs 5 | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo [A2] CPU DCT + parallel entropy (dynamic)
jpeg_cpu.exe test2048.pgm a2.jpg 75 --runs 5 --restart row | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo [A3] GPU DCT + sequential entropy
jpeg_cuda.exe test2048.pgm a3.jpg 75 --runs 5 | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo [A4] GPU DCT + parallel entropy (dynamic)
jpeg_cuda.exe test2048.pgm a4.jpg 75 --runs 5 --restart row | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
python verify.py same a1.jpg a2.jpg
python verify.py same a3.jpg a4.jpg

echo.
echo ===== [B] 8192 thread scaling (dynamic, runs 3) =====
echo [B0] sequential, no restart markers
jpeg_cpu.exe test8192.pgm b.jpg 75 --runs 3 | findstr /C:"Entropy"
for %%t in (1 2 4 6 8 10) do (
  set OMP_NUM_THREADS=%%t
  echo [B] threads=%%t
  jpeg_cpu.exe test8192.pgm b.jpg 75 --runs 3 --restart row | findstr /C:"Entropy"
)

echo.
echo ===== [C] 8192 load balance, imbalanced image (10 threads, runs 3) =====
set OMP_NUM_THREADS=10
echo [C0] sequential, no restart markers
jpeg_cpu.exe imb8192.pgm c0.jpg 75 --runs 3 | findstr /C:"Entropy"
echo [C1] static
jpeg_cpu.exe imb8192.pgm c1.jpg 75 --runs 3 --restart row --sched static | findstr /C:"segment" /C:"Entropy"
echo [C2] dynamic
jpeg_cpu.exe imb8192.pgm c2.jpg 75 --runs 3 --restart row --sched dynamic | findstr /C:"Entropy"
python verify.py same c0.jpg c2.jpg
echo.
echo ===== done =====
