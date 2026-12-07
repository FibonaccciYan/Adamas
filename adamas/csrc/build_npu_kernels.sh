#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}"
PYTHON_BIN="${ADAMAS_PYTHON_BIN:-/data/envs/adamas/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="python3"
fi

source "${CANN_ROOT}/set_env.sh" 2>/dev/null || true

"${CANN_ROOT}/bin/bisheng" -x asc --npu-arch=dav-2201 -O2 -fPIC -shared \
    -I"${CANN_ROOT}/aarch64-linux/asc/include" \
    -I"${CANN_ROOT}/aarch64-linux/include" \
    -L"${CANN_ROOT}/aarch64-linux/lib64" -Wl,-rpath,"${CANN_ROOT}/aarch64-linux/lib64" \
    -lruntime -lascendcl \
    "${SCRIPT_DIR}/adamas_npu_kernels.cpp" \
    -o "${SCRIPT_DIR}/libadamas_npu_kernels.so"

readarray -t PY_FLAGS < <("${PYTHON_BIN}" - << 'PYEOF'
import os, torch, torch_npu
from torch.utils.cpp_extension import include_paths, library_paths
npu_dir = os.path.dirname(torch_npu.__file__)
incs = [f"-I{p}" for p in include_paths()] + [f"-I{os.path.join(npu_dir, 'include')}"]
libs = [f"-L{p}" for p in library_paths()] + [f"-L{os.path.join(npu_dir, 'lib')}"]
abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
print(" ".join(incs))
print(" ".join(libs))
print(f"-D_GLIBCXX_USE_CXX11_ABI={abi}")
PYEOF
)

g++ -O3 -std=c++17 -fPIC -shared ${PY_FLAGS[2]} \
    ${PY_FLAGS[0]} \
    -I"${CANN_ROOT}/aarch64-linux/include" \
    "${SCRIPT_DIR}/adamas_pta_bridge.cpp" \
    ${PY_FLAGS[1]} -L"${SCRIPT_DIR}" \
    -Wl,-rpath,"${SCRIPT_DIR}" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -ladamas_npu_kernels \
    -o "${SCRIPT_DIR}/libadamas_pta_bridge.so"

echo "Built ${SCRIPT_DIR}/libadamas_npu_kernels.so and ${SCRIPT_DIR}/libadamas_pta_bridge.so"
