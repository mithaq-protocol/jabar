#!/usr/bin/env bash
# JABAR install - no API keys. Tiers: core | voice | full
set -euo pipefail
TIER="${1:-core}"
case "$TIER" in
  core)
    command -v ollama >/dev/null || { echo "Install Ollama from ollama.com first"; exit 1; }
    ollama pull qwen3:8b
    ollama pull bge-m3
    echo "Start: python3 -m jabar.cli serve  ->  http://localhost:8090"
    ;;
  voice)
    "$0" core
    echo "whisper.cpp: clone ggml-org/whisper.cpp and build; Piper: docker compose --profile voice up piper"
    ;;
  full)
    docker compose --profile full up -d
    echo "JABAR http://localhost:8090  OpenWebUI http://localhost:3000"
    ;;
  *) echo "usage: ./install.sh core|voice|full"; exit 1;;
esac
