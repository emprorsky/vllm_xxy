set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
bash pinned-client.sh "$1"
"$p" replay.py "$1" dev --rounds 7

