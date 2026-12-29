#!/data/data/com.termux/files/usr/bin/bash
# JABAR own brain on your phone — no API key, works offline after download
set -e
pkg update -y && pkg install -y llama-cpp wget
mkdir -p ~/jabar-brain && cd ~/jabar-brain
[ -f Qwen3-1.7B-Q4_K_M.gguf ] || wget -c https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf
echo "JABAR brain: http://127.0.0.1:8080  (Ctrl+C to stop)"
llama-server -m Qwen3-1.7B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096 -t 4
