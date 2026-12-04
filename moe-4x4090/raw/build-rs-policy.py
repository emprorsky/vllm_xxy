from pathlib import Path
import subprocess,difflib
root=Path('rsp-overlay/vllm');root.parent.mkdir(exist_ok=True)
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
if not root.exists():subprocess.run(['cp','-as',str(base),str(root)],check=True)
rel=Path('distributed/device_communicators/all2all.py');src=(base/rel).read_text()
anchor='        return dist_group.reduce_scatterv_into_output('
code="""        from vllm.distributed.device_communicators import rs_policy
        strategy = rs_policy.strategy(hidden_states, sizes)
        if strategy != "native":
            if not getattr(self, "_rsp_seen", None):
                self._rsp_seen = set()
            if strategy not in self._rsp_seen:
                self._rsp_seen.add(strategy)
                logger.info("EP4 calibrated return name=%s sizes=%s", strategy, sizes)
            return rs_policy.run(dist_group, hidden_states, output, sizes, strategy)
"""
assert src.count(anchor)==1;f=root/rel;t=f.with_suffix('.rsp');d=src.replace(anchor,code+anchor);t.write_text(d);t.replace(f)
for n in ['ep4_return.py','rs_policy.py']:(root/rel.parent/n).write_text(Path(n).read_text())
Path('data/ep4-rsp.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),d.splitlines(True))))
sel=Path('select_comm.py').read_text().replace('comm-screen','rs-screen').replace("['variable','pad','metadata']","['pad','all']").replace('comm-policy','rs-policy');Path('select_rs.py').write_text(sel)

