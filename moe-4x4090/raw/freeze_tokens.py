import json,hashlib
from pathlib import Path
from tokenizers import Tokenizer
p=Path('data');tok=Tokenizer.from_file(str(p/'qwen3-8layer/tokenizer.json'))
for key in ['fit','dev','H1','H2','correct']:
 src=json.loads((p/f'workload-{key}.json').read_text())
 out=[dict(domain=r['domain'],id=r['id'],tokens=tok.encode(r['prompt'],add_special_tokens=False).ids[:512]) for r in src]
 assert all(r['tokens'] for r in out)
 f=p/f'tokens-{key}.json';f.write_text(json.dumps(out))
 print(key,len(out),sum(len(r['tokens']) for r in out),hashlib.sha256(f.read_bytes()).hexdigest())

