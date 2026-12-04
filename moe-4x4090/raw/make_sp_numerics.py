from pathlib import Path
p=Path('layer_numerics.py');s=p.read_text().replace('x=torch.randn((n,2048)','x=torch.randn((4*n,2048)').replace('ids_all[37:37+n,layer,:]','ids_all[37:37+4*n,layer,:]').replace('torch.randn((n,8)','torch.randn((4*n,8)')
s=s.replace("dist.all_reduce(y,group=dpg[rank%2]);dist.all_reduce(y,group=tpg[rank//2])","local=torch.empty((n,2048),device=device,dtype=y.dtype);dist.reduce_scatter_tensor(local,y);pair=torch.empty((2*n,2048),device=device,dtype=y.dtype);dist.all_gather_into_tensor(pair,local,group=tpg[rank//2]);y=pair")
s=s.replace("ref=torch.zeros((n,2048)","ref=torch.zeros((4*n,2048)").replace("dist.all_reduce(ref);case['ref']=ref;case['A']=y.clone()","dist.all_reduce(ref);case['ref']=ref[(rank//2)*2*n:(rank//2+1)*2*n];case['A']=y.clone()").replace("'layer-numerics-rank","'sp-layer-numerics-rank")
Path('sp_layer_numerics.py').write_text(s)

