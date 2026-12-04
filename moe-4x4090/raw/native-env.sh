#!/bin/bash
set -eu
root=/root/autodl-tmp/miniep1/stage2-20261204-episode1
s1=/root/autodl-tmp/miniep1/stage1-20261204-0437
v=$s1/vllm-d7964f956acf9e871cd763fcac22d269647f820f
env1=/root/miniconda3/envs/vllm-dev
export CUDA_HOME=$env1/lib/python3.12/site-packages/nvidia/cu13
export PATH="$s1/runtime/bin:$CUDA_HOME/bin:$env1/bin:$PATH"
export LD_LIBRARY_PATH="$s1/runtime/nvidia/nccl/lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$v:$s1/runtime:$s1/service-extra/site"
if [[ -n ${EP_OBS_PATH:-} ]]; then export PYTHONPATH="$EP_OBS_PATH:$PYTHONPATH"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_PLUGINS='' VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=1
export PYTHONUNBUFFERED=1
exec "$env1/bin/python" "$@"
