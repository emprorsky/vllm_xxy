from pathlib import Path
import sys
s=Path('replica_oracle_check.py').read_text()
s=s.replace('import replicate_tree','import replicate_tree\nimport random,sys\nlabel=sys.argv[1]')
s=s.replace("p=Path(f'data/replica-canonical-raw-rank{r}.json')","p=Path(f'data/replica-stress-{label}-rank{r}.json')")
i=s.index('for a,b in [');j=s.index(':\n',i)
s=s[:i]+"""rng=random.Random(521017)
if label=='shapes':
 pairs=[(n,n) for n in (5,8,9,15,16,17,32,64,128,256,512,513,767,1023,1024)]
 pairs+=[(1,511),(511,1),(513,1),(1,513),(1023,2),(2,1023),(256,257),(257,256)]
 pairs+=[(rng.randint(1,666),rng.randint(1,666)) for i in range(22)]
else:
 pairs=[(1,1),(1,3),(3,1),(3,3),(7,13),(13,7),(31,33),(63,115),(140,96),(193,193),(257,257),(512,512)]
for a,b in pairs"""+s[j:]
s=s.replace("if kind=='same-owner':ids=ids%32","if kind=='same-owner':ids=ids%32")
s=s.replace("assert all(z['wrong']==0 for z in rows)","print('observed transport agreement',sum(z['wrong']==0 for z in rows),'/',len(rows),flush=True)")
Path('oracle_stress_run.py').write_text(s)

