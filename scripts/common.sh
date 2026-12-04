#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PATH="$PWD/${HOMEWORK_VENV:-.venv}/bin:$PATH"
if [[ -x "$PWD/.assets/nvidia-ctk/usr/bin/nvidia-ctk" ]]; then
    export PATH="$PATH:$PWD/.assets/nvidia-ctk/usr/bin"
fi
# NVIDIA exposes CUDA libraries here on WSL2. Standard Linux uses its loader cache.
if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="$PATH:/usr/lib/wsl/lib"
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
for cuda_runtime in "${VIRTUAL_ENV:-$PWD/${HOMEWORK_VENV:-.venv}}"/lib/python*/site-packages/nvidia/cuda_runtime/lib; do
    if [[ -d "$cuda_runtime" ]]; then
        export LD_LIBRARY_PATH="$cuda_runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
ulimit -s 32768
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
directory="${HOMEWORK_RUNS:-runs}"
mkdir -p "$directory"

record() {
    local log="$1"
    shift
    mkdir -p "$(dirname "$log")"
    {
        printf '$'
        printf ' %q' "$@"
        printf '\n'
        "$@"
    } 2>&1 | tee "$log"
}
