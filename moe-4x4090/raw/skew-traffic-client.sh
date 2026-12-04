set -eu
p=/root/miniconda3/envs/vllm-dev/bin/python
"$p" replay.py "$1" fit --mode warm --limit 32
for placement in balanced skew single;do
 EP_PIN_ARRIVAL="$placement" "$p" replay_pinned_traffic.py "$1-$placement" dev --rounds 3
done
