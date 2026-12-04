#!/usr/bin/env bash
# Usage: bash four-gpu-layer.sh /path/to/miniep1 [--prepare-only]
set -euo pipefail
export LC_ALL=C
dist_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
src="${1:?Pass the path to a Git checkout of hellofss/miniep1}"
mode="${2:-run}"
[[ "$mode" == run || "$mode" == --prepare-only ]] || exit 2
rev=ce31a5770131e932eadd23da48381e4c522f5692
trial="$(mktemp -d "${TMPDIR:-/tmp}/moe-4x4090-XXXXXX")"
echo "Results directory: $trial"
git -C "$src" archive "$rev" routeep/mini_ep | tar -xf - -C "$trial"
cd "$trial/routeep/mini_ep"
patch --batch --fuzz=0 -p0 < "$dist_dir/raw/data/author-sm89-port.patch"
patch --batch --fuzz=0 -p0 < "$dist_dir/raw/data/course-sm89-tiles.patch"
patch --batch --fuzz=0 -p1 < "$dist_dir/raw/data/course-per-source-capacity.patch"
[[ "$mode" == --prepare-only ]] && exit 0
cd "$trial"
mkdir data
export PYTHONPATH="$trial/routeep${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/root/miniconda3/envs/vllm-dev/bin/python
"$py" -m torch.distributed.run --standalone --nproc-per-node=4 "$dist_dir/raw/author_layer_pairs.py"
"$py" "$dist_dir/raw/score_author_layer_pairs.py"
cat data/source-cap-paired-summary.json
