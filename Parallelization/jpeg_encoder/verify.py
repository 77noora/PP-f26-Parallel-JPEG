#!/usr/bin/env python3
"""驗證工具
  轉檔 : python3 verify.py topgm input.png output.pgm
  驗證 : python3 verify.py check original.pgm encoded.jpg
  比對 : python3 verify.py diff cpu_coeffs.bin gpu_coeffs.bin
  同圖 : python3 verify.py same a.jpg b.jpg      (兩張 JPEG 解碼後像素是否完全相同)
需要: pip install pillow numpy
"""
import sys
import numpy as np
from PIL import Image


def topgm(src, dst):
    Image.open(src).convert("L").save(dst)
    print("saved", dst)


def check(pgm, jpg):
    a = np.asarray(Image.open(pgm).convert("L"), dtype=np.float64)
    im = Image.open(jpg)
    im.load()  # 解碼失敗會在這裡丟例外
    b = np.asarray(im.convert("L"), dtype=np.float64)
    assert a.shape == b.shape, f"size mismatch {a.shape} vs {b.shape}"
    mse = np.mean((a - b) ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    print(f"decode OK  size={b.shape[1]}x{b.shape[0]}  PSNR={psnr:.2f} dB")


def diff(f1, f2):
    a = np.fromfile(f1, dtype=np.int16).astype(np.int32)
    b = np.fromfile(f2, dtype=np.int16).astype(np.int32)
    assert a.size == b.size, f"length mismatch {a.size} vs {b.size}"
    d = np.abs(a - b)
    bad = np.nonzero(d)[0]
    print(f"coefficients: {a.size}, different: {bad.size}, max |diff|: {d.max()}")
    for i in bad[:10]:
        print(f"  block {i // 64}, index {i % 64}: {a[i]} vs {b[i]}")


def same(j1, j2):
    a = np.asarray(Image.open(j1).convert("L"), dtype=np.int32)
    b = np.asarray(Image.open(j2).convert("L"), dtype=np.int32)
    assert a.shape == b.shape, f"size mismatch {a.shape} vs {b.shape}"
    n = int(np.count_nonzero(a != b))
    print(f"decoded pixels: {a.size}, different: {n}  ->  {'IDENTICAL' if n == 0 else 'DIFFERENT'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "topgm" and len(sys.argv) == 4:
        topgm(sys.argv[2], sys.argv[3])
    elif cmd == "check" and len(sys.argv) == 4:
        check(sys.argv[2], sys.argv[3])
    elif cmd == "diff" and len(sys.argv) == 4:
        diff(sys.argv[2], sys.argv[3])
    elif cmd == "same" and len(sys.argv) == 4:
        same(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(1)
