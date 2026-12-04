set -eu
curl -sSf --max-time 90 http://127.0.0.1:8137/v1/completions -H 'Content-Type: application/json' -d '{"model":"epstudy","prompt":[151644,2152,198,1417],"temperature":0,"max_tokens":3,"ignore_eos":true,"return_token_ids":true}' > "data/smoke-$1.json"
curl -sSf http://127.0.0.1:8137/metrics >"data/metrics-$1.txt"
