import torch,json
from pathlib import Path
from sp_chunk import local_chunk
from torch.nn import functional as F
out=[]
for world in [1,2,4]:
 for n in [0,1,2,3,4,5,7,8,9,31,32,33,127,128,129,1023]:
  x=torch.randn((n,2048),device='cuda').to(torch.bfloat16);orig=x.clone();ln=(n+world-1)//world;y=F.pad(x,(0,0,0,ln*world-n)) if ln*world!=n else x
  for r in range(world):
   z=local_chunk(x,world,r);assert z.shape==(ln,2048) and torch.equal(z,y.narrow(0,r*ln,ln))
   if z.numel():z.fill_(17);assert torch.equal(x,orig)
  out.append(dict(n=n,world=world,ranks=world))
Path('data/chunk-correctness.json').write_text(json.dumps(out));print(sum(v['ranks'] for v in out),'rank/shape cases')

