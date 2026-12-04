set -eu
bash pinned-client.sh "$1"
/root/miniconda3/envs/vllm-dev/bin/python replay.py "$1" dev --rounds 5
