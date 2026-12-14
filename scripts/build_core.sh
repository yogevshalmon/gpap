#!/usr/bin/env bash
# Build libgpap — the GPAP engine core — in one command.
#
#   scripts/build_core.sh              # compile kernels for THIS GPU, then the library
#   scripts/build_core.sh --arch 80    # cross-compile the kernels for sm_80 (no GPU needed)
#   scripts/build_core.sh --install    # also put the .so in gpap/lib/, in place of an older one,
#                                      #   so Python finds it without the repo build directory
#
# Requirements: a C++17 compiler, cmake, and python+triton (build time only — it compiles the
# CUDA kernels ahead of time). NO CUDA toolkit, no nvcc, no NVIDIA driver: on a machine without
# a CUDA GPU the kernels are compiled for sm_80, and the engine runs through OpenCL there
# (GPAP_BACKEND=opencl, docs/OPENCL.md).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${GPAP_BUILD_DIR:-$REPO/build}"
PYTHON="${PYTHON:-}"
ARCH=""
INSTALL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch) ARCH="$2"; shift 2 ;;
        --install) INSTALL=1; shift ;;
        -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

# Prefer the repo's virtualenv, then whatever python has triton.
if [[ -z "$PYTHON" ]]; then
    for cand in "$REPO/.venv/bin/python" python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import triton" >/dev/null 2>&1; then
            PYTHON="$cand"; break
        fi
    done
fi
if [[ -z "$PYTHON" ]]; then
    echo "error: no python with triton found (needed to compile the kernels)." >&2
    echo "       pip install -e '.[build]', or set PYTHON=/path/to/python" >&2
    exit 1
fi

# This GPU's architecture, asked of the driver (cpp/tools/cuda_device.py; Triton's own query needs
# torch); sm_80 where none is visible or the probe fails.
if [[ -z "$ARCH" ]]; then
    ARCH="$("$PYTHON" "$REPO/cpp/tools/cuda_device.py" 2>/dev/null)" || ARCH=""
    if [[ -z "$ARCH" ]]; then
        ARCH=80
        echo "==> no CUDA GPU visible: compiling the CUDA kernels for sm_$ARCH (--arch to choose)"
    fi
fi
echo "==> compiling kernels ahead of time ($($PYTHON -c 'import triton;print("triton "+triton.__version__)'))"
"$PYTHON" "$REPO/cpp/tools/build_kernels.py" ${ARCH:+--arch "$ARCH"}

echo "==> configuring"
# Hand cmake the same interpreter: without a toolkit, CMakeLists gets `cuda.h` from the triton
# wheel by asking a python for it, and its own find_package(Python3) may pick one without
# triton, failing with a confusing "cuda.h not found".
cmake -S "$REPO/cpp" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DPython3_EXECUTABLE="$("$PYTHON" -c 'import sys;print(sys.executable)')" >/dev/null

echo "==> building"
cmake --build "$BUILD" -j "$(nproc 2>/dev/null || echo 4)"

if [[ "$INSTALL" == "1" ]]; then
    # Install only the library libgpap.so names (it and the links to its file), in place of what
    # gpap/lib/ held: pyproject.toml packages every lib/libgpap.so*, so an older library's files
    # would ship beside the new ones, whether left in gpap/lib/ or in a build directory cmake built
    # again (it keeps an older version's files). Nothing is removed unless the new library is there.
    f=libgpap.so
    names=("$f")
    while [[ -L "$BUILD/$f" ]]; do f="$(readlink "$BUILD/$f")"; names+=("$f"); done
    if [[ ! -f "$BUILD/$f" ]]; then
        echo "error: no library to install at $BUILD/libgpap.so" >&2
        exit 1
    fi
    mkdir -p "$REPO/gpap/lib"
    rm -f "$REPO/gpap/lib"/libgpap.so*
    for f in "${names[@]}"; do cp -a "$BUILD/$f" "$REPO/gpap/lib/"; done
    echo "==> installed -> gpap/lib/libgpap.so"
fi

echo
echo "libgpap: $BUILD/libgpap.so"
echo "try it:  $BUILD/gpap_c_api            # C, the raw ABI"
echo "         $BUILD/gpap_sample f.cnf     # C++, gpap::Sampler"
echo "         $BUILD/gpap_assumptions      # C++, gpap::AssumptionChecker"
echo "         $PYTHON -c 'from gpap.engine import core_available; print(core_available())'"
