#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

revision=4bc73e16de2d148111d0ac22d6ea84f83bde4e5c
if [[ ! -d GPUJPEG/.git ]]; then
    git clone --no-checkout https://github.com/CESNET/GPUJPEG.git GPUJPEG
    git -C GPUJPEG checkout --detach "$revision"
fi

# Preserve existing checkouts, including local changes.
if [[ $(git -C GPUJPEG rev-parse HEAD) != "$revision" ]] ||
   [[ -n $(git -C GPUJPEG status --porcelain) ]]; then
    printf 'GPUJPEG checkout must be clean and at %s.\n' "$revision" >&2
    exit 1
fi
cmake -S GPUJPEG -B GPUJPEG/build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-86}"
cmake --build GPUJPEG/build --config Release -j
