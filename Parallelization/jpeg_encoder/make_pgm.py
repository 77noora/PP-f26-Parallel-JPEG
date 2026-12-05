"""Convert any image to a grayscale binary PGM (P5) for the CUDA program.

Usage:
    python make_pgm.py input.jpg output.pgm [size]

If size is given (e.g. 2048), the image is resized to size x size.
No input image? Use:  python make_pgm.py --synthetic 2048 test_2048.pgm
"""
import sys
import numpy as np
from PIL import Image


def save_pgm(arr, path):
    h, w = arr.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(arr.astype(np.uint8).tobytes())


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--synthetic":
        n = int(sys.argv[2])
        rng = np.random.default_rng(0)
        y, x = np.mgrid[0:n, 0:n]
        # smooth gradients + sine texture + a little noise (JPEG-like content)
        img = (
            128
            + 60 * np.sin(x / 37.0)
            + 40 * np.cos(y / 23.0)
            + 25 * np.sin((x + y) / 9.0)
            + rng.normal(0, 6, (n, n))
        )
        save_pgm(np.clip(img, 0, 255), sys.argv[3])
        print(f"wrote synthetic {n}x{n} -> {sys.argv[3]}")
        return
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    im = Image.open(sys.argv[1]).convert("L")
    if len(sys.argv) >= 4:
        n = int(sys.argv[3])
        im = im.resize((n, n), Image.LANCZOS)
    save_pgm(np.array(im), sys.argv[2])
    print(f"wrote {im.size[0]}x{im.size[1]} -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
