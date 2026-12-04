set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" fit --mode routes
"$P" replay.py "$1" dev --mode routes

