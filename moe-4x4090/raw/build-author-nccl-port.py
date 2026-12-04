from pathlib import Path
import subprocess,difflib
src=Path('routeep/mini_ep').resolve();dst=Path('author-sm89/mini_ep');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
r=Path('integration/runner.py');s=(src/r).read_text();old='        if p.all2all_backend != "deepep_high_throughput":'
assert s.count(old)==1
edit=s.replace(old,'''        standalone_agrs = (
            p.all2all_backend == "allgather_reducescatter"
            and os.environ.get("MINIEP_TRANSPORT") == "nccl"
            and p.tensor_parallel_size == p.data_parallel_size == 2
            and cfg.model_config.hf_text_config.model_type == "qwen3_moe"
        )
        if p.all2all_backend != "deepep_high_throughput" and not standalone_agrs:''')
f=dst/r;t=f.with_suffix('.new');t.write_text(edit);t.replace(f)
Path('data/author-sm89-port.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),edit.splitlines(True),fromfile=str(r),tofile=str(r))))

