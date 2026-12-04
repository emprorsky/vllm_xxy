set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" fit --mode warm
"$P" replay.py "$1" correct --mode correct

