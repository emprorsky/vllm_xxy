set -eu
P=/root/miniconda3/envs/vllm-dev/bin/python
"$P" replay.py "$1" fit --mode warm --limit 32
curl -sSf -X POST --max-time 60 http://127.0.0.1:8137/start_profile
"$P" replay.py "$1" dev --limit 16
curl -sSf -X POST --max-time 150 http://127.0.0.1:8137/stop_profile

