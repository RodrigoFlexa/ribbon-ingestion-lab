#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
# Existing vLLM owns the GPU. This process only uses CPU preprocessing + HTTP.
export CUDA_VISIBLE_DEVICES=""
exec python study.py "$@"
