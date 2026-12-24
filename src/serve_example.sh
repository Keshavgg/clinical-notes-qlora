#!/usr/bin/env bash
# Start the llama.cpp server with the 4-bit model, send it one held-out conversation, then stop it.
set -euo pipefail
cd "$(dirname "$0")/.."

# not 8080: Colab uses that port itself
llama.cpp/bin/llama-server -m outputs/clinical-notes-q4_k_m.gguf -c 8192 --port 8099 > outputs/server.log 2>&1 &
trap "kill $!" EXIT
python src/ask_server.py || { tail -n 20 outputs/server.log; exit 1; }
