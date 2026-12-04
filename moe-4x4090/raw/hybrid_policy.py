"""Use a shared threshold on the padded global DP shape so all four ranks agree."""
import os
from functools import lru_cache
import torch
from vllm.forward_context import get_forward_context
def local_choice():
    meta=get_forward_context().dp_metadata
    if meta is None:return False
    # Use the global host-side sizes established by native vLLM for this step.
    sizes=meta.num_tokens_across_dp_cpu
    cap=int(os.environ['EP_HYBRID_CAP'])
    return max((int(x)+1)//2 for x in sizes.tolist()) <= cap
@lru_cache(8)
def local_map(rank,device):
    m=torch.full((128,),-1,dtype=torch.int32,device=device);m[32*rank:32*rank+32]=torch.arange(32,dtype=torch.int32,device=device);return m

