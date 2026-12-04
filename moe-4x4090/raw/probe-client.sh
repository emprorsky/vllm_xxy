set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" fit --mode routes --limit 4
"$P" replay.py "$1" correct --mode correct --limit 2
"$P" replay.py "$1" dev --limit 8

