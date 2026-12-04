set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
"$p" replay.py "$1" fit --mode warm --limit 24
touch "$EP_CAP_WINDOW"
"$p" replay.py "$1" dev --rounds 1
mv "$EP_CAP_WINDOW" "$EP_CAP_WINDOW.done"
