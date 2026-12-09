#!/usr/bin/env bash
# Build the distill_cpp pybind11 extension and install it into compute/src (on sys.path).
# Usage: bash scripts/build_cpp.sh [--clean]
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
distill_python || exit 1

CPP_SRC="$ROOT_DIR/compute/src/distill/compute/cpp"
BUILD_DIR="$ROOT_DIR/build/distill_cpp"

command -v cmake &>/dev/null || { echo "ERROR: cmake not found (brew install cmake)" >&2; exit 1; }
[[ -f "$CPP_SRC/CMakeLists.txt" ]] || { echo "ERROR: no CMakeLists.txt in $CPP_SRC" >&2; exit 1; }

echo "==> distill_cpp build"
echo "    python : ${PY[*]}"
echo "    source : $CPP_SRC"
echo "    build  : $BUILD_DIR"

# A cache configured for a different source tree (e.g. before the package split) makes cmake refuse to run.
CACHED_SRC="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null || true)"
if [[ "${1:-}" == "--clean" || ( -n "$CACHED_SRC" && "$CACHED_SRC" != "$CPP_SRC" ) ]]; then
    echo "==> Cleaning $BUILD_DIR${CACHED_SRC:+ (cache was for $CACHED_SRC)}"
    rm -rf "$BUILD_DIR"
fi

"${PY[@]}" -c "import pybind11" 2>/dev/null || {
    echo "==> Installing pybind11 into the project environment ..."
    "${PY[@]}" -m pip install pybind11 --quiet
}
PYBIND11_CMAKE="$("${PY[@]}" -c "import pybind11; print(pybind11.get_cmake_dir())")"
PYTHON_EXE="$("${PY[@]}" -c "import sys; print(sys.executable)")"

cmake -S "$CPP_SRC" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$PYTHON_EXE" \
    -Dpybind11_DIR="$PYBIND11_CMAKE"
cmake --build "$BUILD_DIR" --config Release --parallel "$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
cmake --install "$BUILD_DIR"

# Import from an unrelated directory: it must resolve through sys.path, not the cwd.
cd /
"${PY[@]}" - <<'PYEOF'
import distill_cpp
print(f"  imported : {distill_cpp.__file__}")
r = distill_cpp.ThermalReading()
r.cpu_temp = 44.5
print(f"  ThermalReading: {r}")
m = distill_cpp.ModelMetrics()
m.tokens_per_sec = 125.3
print(f"  ModelMetrics:   {m}")
print(f"  MetricsHistory: len={len(distill_cpp.MetricsHistory())}")
print("  distill_cpp smoke test PASSED")
PYEOF

echo "==> Build complete."
