set -eu -o pipefail
exec 9>gpu.lock; flock 9
root=$PWD;p=/root/miniconda3/envs/vllm-dev/bin/python
export PYTHONPATH="$root/routeep" OMP_NUM_THREADS=1
cd routeep
for mode in grouped_unfused grouped;do
 timeout -k 5 80 "$p" -m torch.distributed.run --standalone --nproc-per-node=4 benchmarks/dedup_layer_bench.py --transport nccl --tokens 4 32 128 --layers 4 --repeats 15 --warmup 5 --expert-backend "$mode" --output "$root/data/r6var-$mode.json" >"$root/logs/r6var-$mode.log" 2>&1
done
nsys=/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64/nsys
set +e
timeout -k 3 85 "$nsys" profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --force-overwrite=false -o "$root/data/r5-trace" "$p" -m torch.distributed.run --standalone --nproc-per-node=4 benchmarks/dedup_layer_bench.py --transport nccl --tokens 32 --layers 2 --repeats 3 --warmup 2 --stages --output "$root/data/r5-trace-timings.json" >"$root/logs/nsys.log" 2>&1
echo "$?" >"$root/logs/nsys.rc"
if test -f "$root/data/r5-trace.nsys-rep";then "$nsys" stats --report cuda_gpu_kern_sum --format csv "$root/data/r5-trace.nsys-rep" > "$root/data/r5-kernels.csv" 2>"$root/logs/nsys-stats.log";fi
cd "$root"
"$p" - <<'PY'
from pathlib import Path
s=Path('routeep/checks/graph_capture_probe.py').read_text()
line='        dist.barrier()';assert s.count(line)==1
s=s.replace(line,line+'\n        graph.reset()\n        del graph\n        torch.cuda.synchronize()\n        dist.barrier()')
Path('graph_release_probe.py').write_text(s)
PY
timeout -k 4 65 "$p" -m torch.distributed.run --standalone --nproc-per-node=4 graph_release_probe.py >logs/graph-release.log 2>&1
echo "$?" >logs/graph-release.rc

