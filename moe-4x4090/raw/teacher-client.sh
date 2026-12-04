set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
"$p" replay.py "$1" fit --mode warm --limit 24
"$p" teacher_forced.py "$1"
