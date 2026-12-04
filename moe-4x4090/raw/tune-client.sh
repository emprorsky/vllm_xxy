set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
bash pinned-client.sh "$1"
"$P" replay.py "$1" dev --rounds 7
"$P" replay.py "$1" dev --mode decode --rounds 3
curl -sSf http://127.0.0.1:8137/metrics >"data/metrics-$1.txt"

