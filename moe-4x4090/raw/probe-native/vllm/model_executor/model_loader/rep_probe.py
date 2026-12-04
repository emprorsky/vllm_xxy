import os
from pathlib import Path
import torch
def attach(model):
    from vllm.distributed import get_ep_group
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock
    rank=get_ep_group().rank_in_group
    root=Path(os.environ['EP_RESULT_DIR']);tag=os.environ['EP_TRIAL_TAG'];flag=root/('arm-'+tag)
    for name,mod in model.named_modules():
        if not isinstance(mod,Qwen3MoeSparseMoeBlock):continue
        l=int(name.split('layers.')[1].split('.')[0])
        if l not in (0,1,4,7):continue
        def hook(mt,args,out,l=l):
            dst=root/'data'/f'probe-{tag}-r{rank}-l{l}.pt'
            if not flag.exists() or dst.exists():return
            x=args[0].detach()
            if x.ndim!=2 or x.size(0)<4:return
            a=[0,x.size(0)//2,x.size(0)-1];y=out.detach()
            torch.save(dict(input=x[a].cpu(),output=y[a].cpu(),positions=a,n=x.size(0),rank=rank,l=l),dst)
        mod.register_forward_hook(hook)

