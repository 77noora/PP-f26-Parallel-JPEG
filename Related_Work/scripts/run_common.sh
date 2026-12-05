# Shared implementation for the Linux/WSL experiment entry points.
prepare_run() {
    local experiment=$1 encoder_dir=$2
    local root run_dir
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
    encoder_dir=${encoder_dir:-"$root/../Parallelization/jpeg_encoder"}
    encoder_dir=$(cd -- "$encoder_dir" && pwd)
    cd -- "$root"
    gpujpeg="$root/GPUJPEG/build/gpujpegtool"
    verifier="$encoder_dir/verify.py"
    cpu_encoder="$encoder_dir/jpeg_cpu"
    cuda_encoder="$encoder_dir/jpeg_cuda"
    if [[ ! -x "$gpujpeg" || ! -f "$verifier" ]]; then
        printf 'Expected %s and %s. See the README build instructions.\n' "$gpujpeg" "$verifier" >&2
        exit 1
    fi

    if [[ "$experiment" == exp1 ]]; then
        make -C "$encoder_dir" jpeg_cpu jpeg_cuda
    else
        make -C "$encoder_dir" jpeg_cuda
    fi
    export OMP_NUM_THREADS=10
    mkdir -p runs
    run_dir=$(mktemp -d "runs/${experiment}-XXXXXXXX")
    cd -- "$run_dir"
    mkdir logs outputs
    git -C "$root/GPUJPEG" rev-parse HEAD > logs/gpujpeg_commit.txt
    "$gpujpeg" --help > logs/gpujpeg_help.txt 2>&1
    { date -Is; uname -a; nvidia-smi; nvcc --version; g++ --version; cmake --version; } > logs/environment.txt 2>&1
}

benchmark_image() {
    local dataset=$1 quality=$2 encoder output input log
    shift 2
    input="../../inputs/${dataset}.pgm"
    for encoder in "$@"; do
        output="outputs/${encoder}_${dataset}_q${quality}.jpg"
        log="logs/${encoder}_${dataset}_q${quality}.txt"
        case "$encoder" in
            cpu) "$cpu_encoder" "$input" "$output" "$quality" --runs 10 2>&1 | tee "$log" ;;
            ours) "$cuda_encoder" "$input" "$output" "$quality" --restart row --sched dynamic --runs 10 2>&1 | tee "$log" ;;
            gpujpeg)
                if [[ "$quality" == 75 ]]; then
                    "$gpujpeg" --encode --quality="$quality" --restart=8 -v -n 10 "$input" "$output" 2>&1 | tee "$log"
                else
                    "$gpujpeg" -v -e -q "$quality" -n 10 "$input" "$output" 2>&1 | tee "$log"
                fi
                ;;
        esac
    done
    {
        for encoder in "$@"; do
            output="outputs/${encoder}_${dataset}_q${quality}.jpg"
            python3 "$verifier" check "$input" "$output"
            stat -c '%n %s bytes' "$output"
        done
    } | tee "logs/verify_${dataset}_q${quality}.txt"
}
