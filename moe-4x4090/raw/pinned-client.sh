set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" fit --mode warm
for rank in 0 1;do EP_FIXED_DP=$rank "$P" replay.py "$1-dp$rank" correct --mode correct;done
