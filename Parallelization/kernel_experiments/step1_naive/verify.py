"""Reference 8x8 DCT + quantization (float64) and comparison with the CUDA output.

Usage:
    python verify.py input.pgm output.bin [quality=50] [--zigzag]

The CUDA kernel uses float32, so a few coefficients may differ by +-1 when the
exact value sits right on a .5 rounding boundary. That is expected. Anything
larger than 1 means a real bug.
"""
import sys
import numpy as np

STD_LUMA_Q = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=np.int64)

ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63])


def read_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    # parse header tokens (skip comments)
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while data[pos:pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    pos += 1
    assert tokens[0] == b"P5", "need binary PGM (P5)"
    w, h = int(tokens[1]), int(tokens[2])
    return np.frombuffer(data[pos:pos + w * h], dtype=np.uint8).reshape(h, w)


def dct_matrix():
    # T[u, x] = c(u) * cos((2x+1) u pi / 16) / 2,  F = T @ block @ T.T
    T = np.zeros((8, 8))
    for u in range(8):
        for x in range(8):
            c = np.sqrt(0.5) if u == 0 else 1.0
            T[u, x] = 0.5 * c * np.cos((2 * x + 1) * u * np.pi / 16)
    return T


def reference(img, quality, zigzag):
    h, w = img.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    padded = np.pad(img, ((0, ph - h), (0, pw - w)), mode="edge").astype(np.float64) - 128.0
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    q = np.clip((STD_LUMA_Q * scale + 50) // 100, 1, 255).astype(np.float64).reshape(8, 8)
    T = dct_matrix()
    by, bx = ph // 8, pw // 8
    blocks = padded.reshape(by, 8, bx, 8).transpose(0, 2, 1, 3)   # [by, bx, y, x]
    F = T @ blocks @ T.T                                        # [by, bx, v, u]  (rows = v, cols = u)
    qf = F / q
    qi = np.sign(qf) * np.floor(np.abs(qf) + 0.5)               # round half away from zero
    qi = qi.reshape(by, bx, 64).astype(np.int16)
    if zigzag:
        qi = qi[:, :, ZIGZAG]
    return qi


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    quality, zigzag = 50, False
    for a in sys.argv[3:]:
        if a == "--zigzag":
            zigzag = True
        else:
            quality = int(a)
    quality = max(1, min(100, quality))

    img = read_pgm(sys.argv[1])
    ref = reference(img, quality, zigzag)
    got = np.fromfile(sys.argv[2], dtype=np.int16)
    if got.size != ref.size:
        print(f"SIZE MISMATCH: cuda has {got.size} values, reference has {ref.size}")
        sys.exit(1)
    got = got.reshape(ref.shape)

    diff = np.abs(got.astype(np.int32) - ref.astype(np.int32))
    n_bad = int((diff > 0).sum())
    n_big = int((diff > 1).sum())
    print(f"blocks: {ref.shape[0]} x {ref.shape[1]}, coefficients: {ref.size}")
    print(f"exact matches : {ref.size - n_bad} ({100.0 * (ref.size - n_bad) / ref.size:.4f}%)")
    print(f"off by 1      : {n_bad - n_big}   (float32 rounding boundary, acceptable)")
    print(f"off by > 1    : {n_big}")
    print(f"max abs diff  : {int(diff.max())}")
    if n_big == 0:
        print("RESULT: PASS")
    else:
        idx = np.argwhere(diff > 1)[0]
        print(f"RESULT: FAIL  (first bad block row={idx[0]} col={idx[1]} coeff={idx[2]}: "
              f"cuda={got[tuple(idx)]} ref={ref[tuple(idx)]})")
        sys.exit(1)


if __name__ == "__main__":
    main()
