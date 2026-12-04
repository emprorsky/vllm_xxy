import os,json,hashlib,re
from pathlib import Path
import torch
def snapshot(model):
    from vllm.distributed import get_ep_group
    root=Path(os.environ['EP_RESULT_DIR']);tag=os.environ['EP_TRIAL_TAG'];rank=get_ep_group().rank_in_group;rows=[]
    for name,module in model.named_modules():
        params=dict(module.named_parameters(recurse=False))
        if 'w13_weight' not in params or 'w2_weight' not in params:continue
        layer=int(re.search(r'layers\.(\d+)',name)[1]);idx=module.expert_map_manager.expert_map
        owners=[(e,e) for e in range(128)] if idx is None else sorted((slot,e) for e,slot in enumerate(idx.cpu().tolist()) if slot>=0)
        for lab in ['w13_weight','w2_weight']:
            tensor=params[lab].detach();assert len(owners)==tensor.shape[0]
            for slot,g in owners:
                data=tensor[slot].contiguous().view(torch.uint8).cpu().numpy()
                rows.append(dict(layer=layer,expert=g,slot=slot,name=lab,sha=hashlib.sha256(data).hexdigest()))
    (root/'data'/f'full-shards-{tag}-r{rank}.json').write_text(json.dumps(rows))

