set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
"$p" replay.py "$1" fit --mode warm
for domain in code math shuffled;do "$p" replay.py "$1" dev --domain "$domain" --rounds 3;done
"$p" replay.py "$1" dev --mode decode --rounds 3
curl -sSf http://127.0.0.1:8137/metrics >"data/metrics-$1.txt"

