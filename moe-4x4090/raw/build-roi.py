"""Guard asynchronous EPLB relocation when current placement is already close to ideal."""
from pathlib import Path
import difflib,subprocess
root=Path.cwd(); src=next((root.parent/'stage1-20261204-0437').glob('vllm-d79*/vllm'))
dst=root/'roi-overlay'/'vllm';dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
p=Path('distributed/eplb/eplb_state.py')
old=(src/p).read_text();anchor='        # TODO(bowen): Treat differently for prefill and decode nodes'
body="""        # The existing all-reduce has produced the same logical loads for every rank.
        # Decide on one rank, then publish a single decision before any worker starts.
        if (not is_profile and rank_mapping is None and not use_last_expert_load
                and self.is_async and len(self.model_states) == 1):
            import os as _os
            import torch.distributed as _dist
            ms = next(iter(self.model_states.values()))
            if ms.model.num_physical_experts == ms.model.num_logical_experts:
                load = global_expert_load_windows[0]
                flag = torch.zeros(1, device=load.device, dtype=torch.int32)
                if ep_rank == 0:
                    with gpu_sync_allowed():
                        mapping = ms.physical_to_logical_map.cpu()
                        loads = load.cpu()
                    if (mapping >= 0).all():
                        ratio = _rank_load_imbalance(loads, mapping, ep_group.size())
                        cap = float(_os.environ['EP_ROI_LIMIT'])
                        skip = ratio < cap
                        flag.fill_(int(skip))
                        logger.info("EP4 ROI cap=%.3f imbalance=%.4f skip=%s", cap, ratio, skip)
                _dist.broadcast(flag, group=ep_group, group_src=0)
                with gpu_sync_allowed():
                    skip_here = bool(flag.item())
                if skip_here:
                    ms.last_expert_load = load
                    return None

"""
assert old.count(anchor)==1
s=old.replace(anchor,body+anchor);tmp=(dst/p).with_suffix('.tmp');tmp.write_text(s);tmp.replace(dst/p)
(root/'data/eplb-roi.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='a/'+str(p),tofile='b/'+str(p))))

