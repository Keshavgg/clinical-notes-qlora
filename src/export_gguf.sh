#!/usr/bin/env bash
# Merge the adapter into the base model, convert it to GGUF and quantise it to 4 bits (Q4_K_M) with llama.cpp.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=v1.2.0  # pinned, so the run can be repeated
BUILD=b13368    # the ready-made binaries of that version
SYSTEM=ubuntu-x64
if command -v nvidia-smi > /dev/null; then SYSTEM=ubuntu-cuda-13.5-x64; fi  # Colab has CUDA 13
if [ ! -d llama.cpp ]; then
  git clone -q --depth 1 --branch "$VERSION" https://github.com/ggml-org/llama.cpp
  mkdir llama.cpp/bin
  curl -sfL "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD/llama-$BUILD-bin-$SYSTEM.tar.gz" |
    tar xz -C llama.cpp/bin --strip-components=1
fi

python src/merge.py
python llama.cpp/convert_hf_to_gguf.py outputs/merged --outtype f16 --outfile outputs/clinical-notes-f16.gguf
llama.cpp/bin/llama-quantize outputs/clinical-notes-f16.gguf outputs/clinical-notes-q4_k_m.gguf Q4_K_M
rm outputs/clinical-notes-f16.gguf
ls -lh outputs/*.gguf
