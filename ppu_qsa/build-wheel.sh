#!/usr/bin/env bash
set -euo pipefail

recipe=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$recipe")
python=${PYTHON_BIN:-python3}
dist=${1:-"$root/dist"}
: "${PPU_SDK:?Set PPU_SDK to the PPU SDK 2.2 toolkit root}"
export PPU_SDK=$(cd -- "$PPU_SDK" && pwd)
export CUDA_HOME=${CUDA_HOME:-"$PPU_SDK/CUDA_SDK"}
test -x "$PPU_SDK/bin/hgcc"
export CPATH="$PPU_SDK/include${CPATH:+:$CPATH}"
for variable in "${!FLASH_ATTENTION_@}" "${!FA3_HLLM_@}" "${!FA3_HOLMES_@}"; do
    unset "$variable"
done
export CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST="8.0;8.9"
export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTENTION_ENABLE_QSA=TRUE
export MAX_JOBS=${MAX_JOBS:-6}

if [[ ! -f "$root/csrc/actlize/include/cute/tensor.hpp" ]]; then
    git -C "$root" submodule update --init --recursive csrc/actlize
fi
"$python" -c 'import platform, torch; assert platform.system() == "Linux" and platform.machine() == "x86_64"; assert torch.__version__.split("+")[0].startswith("2.11.")'
mkdir -p -- "$dist"
dist=$(cd -- "$dist" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/rtp-ppu-qsa.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/csrc"
cp -R "$root/hopper" "$work/hopper"
cp -R "$root/csrc/actlize" "$work/csrc/actlize"
cp "$root/LICENSE" "$root/AUTHORS" "$work/hopper/"
cp "$root/csrc/actlize/LICENSE.txt" "$work/hopper/LICENSE.actlize"
cp "$recipe/bridge.cpp" "$recipe/bridge.hpp" "$recipe/exports.map" "$work/hopper/"
cp -R "$recipe/rtp_ppu_qsa" "$work/hopper/"
patch -d "$work" -p1 < "$recipe/sdk-compat.patch"
patch -d "$work" -p1 < "$recipe/standalone-build.patch"
patch -d "$work" -p1 < "$recipe/selected-counts.patch"
"$python" "$recipe/prepare-source.py" "$work/hopper/flash_api.cpp" "$work/hopper/qsa_api.cpp"
export PYTORCH_NVCC="$recipe/native-compiler.py"
cd -- "$work/hopper"
"$python" setup.py bdist_wheel --dist-dir "$dist"
