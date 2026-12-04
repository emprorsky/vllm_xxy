from pathlib import Path
import subprocess,difflib
root=Path.cwd();src=root/'author-sm89-v2'/'mini_ep';dst=root/'source-capacity'/'mini_ep'
dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
patch=[]
def save(rel,old,new):
 assert new!=old
 f=dst/rel;tmp=f.with_suffix('.new');tmp.write_text(new);tmp.replace(f)
 patch.append(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel)))
rel='model/deduplicated_moe.py';old=(src/rel).read_text();s=old.replace('    fixed_capacity: int | None = None,','    fixed_capacity: int | None = None,\n    source_capacities: list[int] | None = None,')
a='    with stages.stage("DISPATCH"):'
code="""    if source_capacities is not None:
        if not fused_bytes or len(source_capacities) != topology.ep_size:
            raise ValueError("per-source capacity requires fused CUDA owner packing")
        caps = [max(1, v) for v in source_capacities]
        cap = caps[dist.get_rank(group)]
        if cap < tokens.shape[0]:
            raise ValueError("local token rows exceed declared host-side bound")
        send_splits = [cap] * topology.ep_size
    else:
        cap = fixed_capacity
"""
s=s.replace(a,code+a).replace('topology.num_local_experts, topology.ep_size, fixed_capacity)','topology.num_local_experts, topology.ep_size, cap)')
a='            received_buffer = equal_split_all_to_all(send_buffer, group)'
s=s.replace(a,"""            if source_capacities is not None:
                send, recv = send_splits, caps
                received_buffer = variable_split_all_to_all(send_buffer, send, recv, group)
            else:
                received_buffer = equal_split_all_to_all(send_buffer, group)""")
s=s.replace('        if fixed:\n            returned = equal_split_all_to_all(owner_partials, group)','        if source_capacities is not None:\n            returned = variable_split_all_to_all(owner_partials, recv, send, group)\n        elif fixed:\n            returned = equal_split_all_to_all(owner_partials, group)')
s=s.replace('    return result, dict(', '    sent_rows = (sum(send_splits) if source_capacities is not None else received.shape[0]) if fixed else packed.packed_tokens.shape[0]\n    return result, dict(\n        per_source_capacities=source_capacities,').replace('send_rows=received.shape[0] if fixed else packed.packed_tokens.shape[0],','send_rows=sent_rows,').replace('input_send_bytes=received.shape[0]','input_send_bytes=sent_rows').replace('weight_send_bytes=received.shape[0]','weight_send_bytes=sent_rows').replace('id_send_bytes=received.shape[0]','id_send_bytes=sent_rows')
save(rel,old,s)
rel='integration/runner.py';old=(src/rel).read_text();s=old
a='        gate_up_weights = self.routed_experts.w13_weight'
ix=s.index(a,s.index('        owner_capacity = ('))
s=s[:ix]+"""        source_caps = None
        if owner_capacity is not None and not torch.cuda.is_current_stream_capturing():
            # Host metadata and threshold are identical across ranks.
            occupancy = sum(max(1, n) for n in ep_sizes) / (max(ep_sizes) * len(ep_sizes))
            if occupancy < float(os.environ.get("EP_SOURCE_CAP_OCC", "0.80")):
                source_caps = ep_sizes
                if not getattr(MiniEPRunner, "_logged_source_caps", False):
                    MiniEPRunner._logged_source_caps = True
                    logger.info("RouteEP per-source NCCL capacity sizes=%s", ep_sizes)
"""+s[ix:]
a='                fixed_capacity=owner_capacity,';assert s.count(a)==1
s=s.replace(a,a+'\n                source_capacities=source_caps,');save(rel,old,s)
(root/'data/course-per-source-capacity.patch').write_text('\n'.join(patch))

