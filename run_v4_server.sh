#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
# vLLM already owns its GPU. Optional embedding/reranking CUDA devices must
# be explicitly selected and must be free, not the vLLM GPU.
exec python -m qa.campaign_server_v4 "$@"
