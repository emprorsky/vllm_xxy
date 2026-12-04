set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
"$p" replay.py "$1" fit --mode warm
"$p" replay.py "$1" dev --rounds 5
"$p" replay.py "$1" dev --mode decode --rounds 2

