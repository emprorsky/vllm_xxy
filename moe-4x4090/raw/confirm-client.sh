set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
# All configurations replay identical fit history (64 prompts x 8 output) first.
"$p" replay.py "$1" fit --mode warm
"$p" replay.py "$1" "$EP_HOLDOUT" --rounds 3
curl -sSf http://127.0.0.1:8137/metrics >"data/metrics-$1.txt"

