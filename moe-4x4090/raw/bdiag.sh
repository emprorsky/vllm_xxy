set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
for n in 0 1 2; do
 "$p" replay.py "$1" fit --mode warm --start "$n"
 if grep -Eq '"moved": [1-9]' "data/eplb-$1-rank0.jsonl"; then break; fi
done
curl -sSf http://127.0.0.1:8137/metrics >"data/metrics-$1.txt"

