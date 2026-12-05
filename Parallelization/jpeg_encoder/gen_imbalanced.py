"""產生「工作量不平均」的測試影像，用來做負載平衡實驗。

用法:
    python gen_imbalanced.py 8192 imbalanced8192.pgm

影像上半部是平滑的漸層（像天空，壓縮後很短，Entropy 編碼很快），
下半部是細節很多的雜訊紋理（壓縮後很長，Entropy 編碼很慢）。

static 排程會把連續的段落平均切給每個執行緒：
拿到上半部的執行緒很快做完、閒著等；拿到下半部的執行緒要做很久。
dynamic 排程讓做完的執行緒繼續去拿下一批，可以把工作量攤平。
"""
import sys
import numpy as np


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:n, 0:n]
    img = np.empty((n, n), dtype=np.float64)
    half = n // 2
    # 上半部：平滑漸層
    img[:half] = 100 + 80 * (y[:half] / n) + 20 * np.sin(x[:half] / 300.0)
    # 下半部：高頻紋理 + 雜訊
    yb, xb = y[half:], x[half:]
    img[half:] = (128 + 50 * np.sin(xb / 2.3) * np.cos(yb / 1.7)
                  + rng.normal(0, 30, (n - half, n)))
    img = np.clip(img, 0, 255).astype(np.uint8)
    with open(out, "wb") as f:
        f.write(f"P5\n{n} {n}\n255\n".encode())
        f.write(img.tobytes())
    print(f"wrote {n}x{n} imbalanced test image -> {out}")


if __name__ == "__main__":
    main()
