set -eu
bash pinned-client.sh "$1"
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" correct --mode correct
"$P" replay.py "$1" dev --rounds 5
