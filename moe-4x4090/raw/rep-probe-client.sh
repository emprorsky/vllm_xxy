set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
"$p" replay.py "$1" fit --mode warm --limit 16
touch "arm-$1"
EP_FIXED_DP=0 "$p" replay.py "$1-dp0" correct --mode correct --limit 2

