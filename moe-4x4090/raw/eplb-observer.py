"""Prepare a diagnostic-only checkout. Timed servers use pristine upstream."""
from pathlib import Path
import os,subprocess
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
dest=Path('eplb-observation')/'vllm';dest.parent.mkdir(exist_ok=True)
if not dest.exists():subprocess.run(['cp','-as',str(src),str(dest)],check=True)
rel=Path('distributed/eplb/eplb_state.py');path=dest/rel
txt=(src/rel).read_text()
at='        self._commit_eplb_maps_for_layer(\n'
before="""        import os as _os, json as _json
        from pathlib import Path as _Path
        capture = _Path(_os.environ['EP_RESULT_DIR']) / 'data' / ('eplb-' + _os.environ['EP_TRIAL_TAG'] + '-rank' + str(ep_rank) + '.jsonl')
        audit = ep_rank == 0 and (not capture.exists() or capture.stat().st_size < 16000)
        if audit:
            old = self.physical_to_logical_map[result.layer_idx].detach().cpu().tolist()
"""
after="""        if audit:
            active = self.physical_to_logical_map[result.layer_idx].detach().cpu().tolist()
            with capture.open('a') as _out:
                print(_json.dumps(dict(layer=result.layer_idx, old=old, active=active, moved=sum(i!=j for i,j in zip(old,active)))), file=_out)
"""
assert txt.count(at)==1
txt=txt.replace(at,before+at).replace('        self.num_committed_layers = result.layer_idx + 1',after+'        self.num_committed_layers = result.layer_idx + 1')
tmp=path.with_suffix('.new');tmp.write_text(txt);tmp.replace(path)

