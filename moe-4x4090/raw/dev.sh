set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" fit --mode warm
"$P" replay.py "$1" correct --mode correct
"$P" replay.py "$1" dev --rounds 5
"$P" replay.py "$1" dev --mode decode --rounds 2
curl -sSf http://127.0.0.1:8137/metrics >"data/metrics-$1.txt"

