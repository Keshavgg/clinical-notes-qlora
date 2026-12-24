#!/usr/bin/env bash
# Start the llama.cpp server with the 4-bit model, send it one held-out conversation, then stop it.
# `bash src/serve.sh all` sends all of them and saves the notes for evaluate.py. Use a GPU for that.
set -euo pipefail
cd "$(dirname "$0")/.."

# not port 8080: Colab uses that one itself
llama.cpp/bin/llama-server -m outputs/clinical-notes-q4_k_m.gguf -c 8192 --parallel 1 -ngl 99 --port 8099 > outputs/server.log 2>&1 &
trap "kill $!" EXIT
python src/ask_server.py "$@" || { tail -n 20 outputs/server.log; exit 1; }
