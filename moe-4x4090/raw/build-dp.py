from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('dp-debt/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
r=Path('v1/engine/core_client.py');orig=(src/r).read_text();a,b=orig.split('class DPLBAsyncMPClient',1)
k='        self.engine_inflight: Counter[EngineIdentity] = Counter()'
assert b.count(k)==1
b=b.replace(k,k+"\n        import os\n        from vllm.v1.engine.prefill_debt import PrefillDebt\n        self.prefill_debt=PrefillDebt(int(os.environ.get('EP_DEBT_UNIT','96')))\n        self.record_debt=bool(os.environ.get('EP_DEBT_AUDIT'))")
k='                score: float = max(self.client_count * inflight, waiting + running)'
assert b.count(k)==1;b=b.replace(k,k+'\n                score += self.prefill_debt.score(self.core_engines[idx],self.client_count)')
k='        self.engine_inflight[chosen_engine] += 1'
b=b.replace(k,k+"""
        length=len(request.prompt_token_ids) if request.prompt_token_ids is not None else 0
        self.prefill_debt.add(request.request_id,chosen_engine,length)
        if self.record_debt:
            import os,json,time
            from pathlib import Path
            with (Path(os.environ['EP_RESULT_DIR'])/'data'/('dp-decisions-'+os.environ['EP_TRIAL_TAG']+'-'+str(os.getpid())+'.jsonl')).open('a') as f:
                print(json.dumps(dict(ts=time.time(),engine=eng_index,length=length,debts=[self.prefill_debt.engines[x] for x in self.core_engines])),file=f)
""")
k='        if outputs.finished_requests and self.reqs_in_flight:'
assert b.count(k)==1;b=b.replace(k,"        for item in outputs.outputs:\n            if item.new_token_ids:\n                self.prefill_debt.retire(item.request_id)\n        for rid in outputs.finished_requests or ():\n            self.prefill_debt.retire(rid)\n"+k)
new=a+'class DPLBAsyncMPClient'+b;p=dst/r;t=p.with_suffix('.new');t.write_text(new);t.replace(p)
(dst/r.parent/'prefill_debt.py').write_text(Path('prefill_debt.py').read_text());Path('data/dp-debt.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile=str(r),tofile=str(r))))
from prefill_debt import PrefillDebt
d=PrefillDebt(64);d.add('a',0,128);d.add('a',1,230);d.add('b',1,80);assert d.score(0,2)==2 and d.score(1,2)==.5
d.retire('a');d.retire('a');d.retire('b');d.retire('unknown');assert not d.engines and not d.requests

