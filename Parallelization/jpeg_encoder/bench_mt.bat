@echo off
rem bench_mt.bat - multi-core CPU DCT (OpenMP) + fill the 8192 blank in Table 1
rem usage: bench_mt.bat > mt_results.txt
rem needs: jpeg_cpu.exe, jpeg_cpu_mt.exe, test2048.pgm, test8192.pgm
set OMP_NUM_THREADS=10
echo ===== [M1] 2048 CPU sequential (reference) =====
jpeg_cpu.exe test2048.pgm m_seq.jpg 75 --runs 5 | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo ===== [M2] 2048 multi-core DCT + parallel entropy =====
jpeg_cpu_mt.exe test2048.pgm m_2048.jpg 75 --runs 5 --restart row | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo ===== [M3] 2048 multi-core DCT + sequential entropy =====
jpeg_cpu_mt.exe test2048.pgm m_2048s.jpg 75 --runs 5 | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo ===== [M4] 8192 single-thread DCT + parallel entropy (Table 1 blank) =====
jpeg_cpu.exe test8192.pgm m_8192a.jpg 75 --runs 3 --restart row | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo ===== [M5] 8192 multi-core DCT + parallel entropy =====
jpeg_cpu_mt.exe test8192.pgm m_8192.jpg 75 --runs 3 --restart row | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo ===== [M6] 8192 multi-core DCT + sequential entropy =====
jpeg_cpu_mt.exe test8192.pgm m_8192s.jpg 75 --runs 3 | findstr /C:"DCT" /C:"Entropy" /C:"encode total"
echo ===== [M7] DCT thread scaling, 8192 =====
for %%t in (1 2 4 6 8 10) do (
  set OMP_NUM_THREADS=%%t
  echo [M7] threads=%%t
  jpeg_cpu_mt.exe test8192.pgm m_t.jpg 75 --runs 3 | findstr /C:"DCT"
)
echo ===== [check] =====
python verify.py same m_seq.jpg m_2048.jpg
python verify.py same m_seq.jpg m_2048s.jpg
echo ===== done =====
