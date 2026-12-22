#!/usr/bin/env bash
# Strong and weak scaling tests.
# Usage: scripts/scaling.sh [build_dir] [out_dir]
# Parameters below can be overridden with env variables, e.g. THREADS="1 2 4 8" scripts/scaling.sh
set -euo pipefail

BUILD=${1:-build}
OUT=${2:-results}
BIN="$BUILD/scaling"
[[ -x "$BIN" ]] || { echo "error: $BIN not found, build first (cmake --build $BUILD)" >&2; exit 1; }

# physical cores: hyperthreads share the FPUs, so they add nothing to a compute-bound kernel
ncores() {
    local n
    n=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)
    (( n > 0 )) || n=$(sysctl -n hw.physicalcpu 2>/dev/null || echo 4)
    echo $(( n ))
}
default_threads() {
    local max t=1 list=""
    max=$(ncores)
    while (( t < max )); do list+="$t "; t=$(( t * 2 )); done
    echo "$list$max"
}

THREADS=${THREADS:-$(default_threads)}
STRONG_SIZE=${STRONG_SIZE:-2048}
WEAK_ROWS=${WEAK_ROWS:-256}
WEAK_NK=${WEAK_NK:-1024}
REPS=${REPS:-5}
TYPES=${TYPES:-"double float"}
KERNELS=${KERNELS:-"simd simd_blocked unrolled unrolled_blocked blas"}

# Pin threads to cores where supported.
if [[ "$(uname)" != "Darwin" ]]; then
    export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
    export OMP_PLACES=${OMP_PLACES:-cores}
fi

# OpenBLAS (pthreads) inherits the affinity of the main thread, which OMP_PROC_BIND pins to one core:
# without this all its threads share that core and it doesn't scale at all
run() {
    if [[ $kernel == blas ]]; then
        (unset OMP_PROC_BIND OMP_PLACES; OMP_NUM_THREADS=$p "$BIN" "$@")
    else
        OMP_NUM_THREADS=$p "$BIN" "$@"
    fi
}

mkdir -p "$OUT"
STRONG_CSV="$OUT/strong.csv"
WEAK_CSV="$OUT/weak.csv"
"$BIN" --header > "$STRONG_CSV"
"$BIN" --header > "$WEAK_CSV"

echo "threads: $THREADS | strong: ${STRONG_SIZE}^3 | weak: (${WEAK_ROWS}*p) x ${WEAK_NK} x ${WEAK_NK} | reps: $REPS"

for type in $TYPES; do
    for kernel in $KERNELS; do
        for p in $THREADS; do
            printf '%-8s %-6s p=%-3s strong ' "$kernel" "$type" "$p"
            run "$STRONG_SIZE" "$STRONG_SIZE" "$STRONG_SIZE" \
                "$REPS" "$type" "$kernel" | tee -a "$STRONG_CSV" | cut -d, -f7 | tr '\n' ' '
            printf 'ms | weak '
            run $(( WEAK_ROWS * p )) "$WEAK_NK" "$WEAK_NK" \
                "$REPS" "$type" "$kernel" | tee -a "$WEAK_CSV" | cut -d, -f7 | tr '\n' ' '
            echo "ms"
        done
    done
done

echo "written: $STRONG_CSV $WEAK_CSV"
