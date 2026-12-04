"""Size-dependent reduce/scatter strategy for four-rank Qwen sequence parallel inference."""
import json, os
from pathlib import Path
from functools import lru_cache
from vllm.distributed.device_communicators import ep4_return

@lru_cache(1)
def table():
    return json.loads(Path(os.environ["EP_RS_TABLE"]).read_text())

def strategy(x, sizes):
    if not ep4_return.eligible(x, sizes, 8192) or sizes[0] != sizes[1] or sizes[2] != sizes[3]:
        return "native"
    a, b = sorted((sizes[0], sizes[2]))
    # Use nearest calibrated skew and size; out-of-range shapes use native.
    samples = table()
    if a < 1 or b > 512: return "native"
    from math import log2
    cost, key = min((abs(log2(a/u)) + abs(log2(b/v)), k) for k in samples for u,v in [map(int,k.split(","))])
    return samples[key] if cost <= 1.05 else "native"

def run(g, x, out, sizes, name):
    if name == "pad": return ep4_return.combine(g,x,out,sizes)
    nc = g.device_communicator.pynccl_comm
    if nc is None or nc.disabled:
        return g.reduce_scatterv_into_output(x,out,dim=0,sizes=sizes)
    tmp = nc.all_reduce(x)
    return out.copy_(tmp.narrow(0,sum(sizes[:g.rank_in_group]),sizes[g.rank_in_group]))

