"""Evaluate variable ReduceScatter, padded ReduceScatter, and full all-reduce/slice."""
import os,json,random,statistics,time
from pathlib import Path
import torch,torch.distributed as dist
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators import ep4_return
r=int(os.environ["LOCAL_RANK"]);torch.cuda.set_device(r);dev=torch.device("cuda",r)
dist.init_process_group("gloo");nc=PyNcclCommunicator(dist.group.WORLD,dev);assert not nc.disabled
class Group:
    rank_in_group=r
    def reduce_scatterv_into_output(self,x,y,dim,sizes):
        if min(sizes)==max(sizes):nc.reduce_scatter(y,x)
        else:nc.reduce_scatterv(y,x,sizes)
        return y
    def reduce_scatterv(self,x,dim,sizes):
        return self.reduce_scatterv_into_output(x,torch.empty((sizes[r],x.shape[1]),dtype=x.dtype,device=dev),dim,sizes)
g=Group();res=[];dst=Path(f"data/rs-screen-rank{r}.json")
sweep=[(1,2),(1,4),(1,8),(1,32),(1,128),(2,4),(2,8),(2,32),(4,8),(4,16),(4,64),(8,16),(8,32),(8,128),(16,32),(16,64),(32,64),(32,128),(32,256),(64,128),(64,256),(128,256),(128,512),(256,512)]
for seed in (0,1):
    seq=sweep.copy();random.Random(371+seed).shuffle(seq)
    for a,b in seq:
        s=[a,a,b,b] if seed==0 else [b,b,a,a];torch.manual_seed(418+seed+r)
        x=torch.randint(-8,9,(sum(s),2048),device=dev,dtype=torch.int16).bfloat16()
        y=torch.empty((s[r],2048),device=dev,dtype=x.dtype)
        ref=nc.all_reduce(x.float()).narrow(0,sum(s[:r]),s[r]);modes=["native","native2","pad","all"]
        random.Random(seed+31*a+b).shuffle(modes)
        for mode in modes:
            def call():
                if mode.startswith("native"):return g.reduce_scatterv_into_output(x,y,0,s)
                if mode=="pad":return ep4_return.combine(g,x,y,s)
                return y.copy_(nc.all_reduce(x).narrow(0,sum(s[:r]),s[r]))
            assert torch.equal(call().float(),ref),(r,mode,s)
            for i in range(3):call()
            torch.cuda.synchronize();dist.barrier();graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):out=call()
            for i in range(3):graph.replay()
            torch.cuda.synchronize();samples=[]
            for i in range(9):
                dist.barrier();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
                for _ in range(8):graph.replay()
                end.record();end.synchronize();samples.append(start.elapsed_time(end)*1000/8)
            assert torch.equal(out.float(),ref)
            graph.reset();del graph,out;dist.barrier()
            res.append(dict(a=a,b=b,sizes=s,repeat=seed,mode=mode,rank=r,samples_us=samples))
        tmp=dst.with_suffix(".part");tmp.write_text(json.dumps(res));tmp.replace(dst)
    print(r,seed,"complete",flush=True)
torch.cuda.synchronize();dist.barrier();nc.destroy();dist.destroy_process_group()

