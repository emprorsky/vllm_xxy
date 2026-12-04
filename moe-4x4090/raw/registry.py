"""Resolve named experimental profiles to exact environment and verified code sources."""
from pathlib import Path
root=Path(__file__).resolve().parent
def spec(tag):
 env={'EP_GRAPHS':'default'};code=[]
 def overlay(folder,names):
  env['EP_OBS_PATH']=str(root/folder);code.extend(names)
 if tag in ['graph-A','graph-B']:return dict(config=tag[-1],env=env,code=code)
 if tag.startswith('graph-ep4-'):
  mode,n=tag[10:].rsplit('-',1);n=str(int(n))
  if mode in ['pad','variable']:
   overlay('ep4-packet',['ep4_packet.py','packed_dispatch.py','build-ep4.py']);env.update(EP_PACKET_MODE=mode,EP_PACKET_LIMIT=n)
  elif mode in ['rs','duplex']:
   overlay('ep4-'+mode,['ep4_return.py','build-ep4-return.py']);env.update(EP_RS_LIMIT=n)
   if mode=='duplex':env.update(EP_PACKET_MODE='pad',EP_PACKET_LIMIT=n);code+=['ep4_packet.py','packed_dispatch.py']
  else:raise ValueError(tag)
 elif tag in ['graph-adaptive','graph-metadata']:
  overlay('adaptive-overlay',['adaptive.py','meta_packet.py','ep4_packet.py','packed_dispatch.py','build-adaptive.py','data/comm-policy.json']);env['EP_COMM_POLICY']=tag[6:]
 elif tag=='graph-calibrated-rs':
  overlay('rsp-overlay',['rs_policy.py','ep4_return.py','build-rs-policy.py','data/rs-policy.json']);env['EP_RS_TABLE']=str(root/'data/rs-policy.json')
 elif tag.startswith('graph-stride-'):
  overlay('stride-overlay',['stride_packet.py','packed_dispatch.py','build-stride.py','ep4_packet.py']);env['EP_STRIDE_LIMIT']=str(int(tag.rsplit('-',1)[-1]))
 elif tag.startswith('graph-nccl-'):
  prof=tag.removeprefix('graph-nccl-')
  opts={'ll':{'NCCL_PROTO':'LL'},'simple':{'NCCL_PROTO':'Simple'},'ring':{'NCCL_ALGO':'Ring'},'tree':{'NCCL_ALGO':'Tree'},'channels2':{'NCCL_MAX_NCHANNELS':'2'},'channels4':{'NCCL_MAX_NCHANNELS':'4'}}
  env.update(opts[prof]);env.update(NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='ENV');code+=['ar-proto-calibrate.py','select_proto.py']
 elif tag.startswith('graph-sparse-'):
  overlay('sparse-act',['sparse_swiglu.py','build-sparse.py']);env['EP_SPARSE_MIN']=str(int(tag.rsplit('-',1)[-1]))
 elif tag.startswith('graph-slot-'):
  conf={'hot':'SlotHot','pair':'SlotPair'}[tag.split('-')[-1]]
  overlay('placement-overlay',['local_slots.py','data/layout-'+conf+'.json','placement-overlay/vllm/model_executor/layers/fused_moe/offline_placement.py'])
  return dict(config=conf,env=env,code=code)
 elif tag.startswith('graph-small-rt'):
  overlay('align-dynamic',['local_align.py','build-local-align.py','build-dynamic-kernels.py','data/align-dynamic.patch']);env['EP_ALIGN_MAX']=tag.removeprefix('graph-small-rt')
 elif tag.startswith('graph-small-'):
  overlay('local-align',['local_align.py','build-local-align.py']);env['EP_ALIGN_MAX']=str(int(tag.rsplit('-',1)[-1]))
 elif tag.startswith('graph-fusion-rt'):
  bn,lo,hi=tag.removeprefix('graph-fusion-rt').split('-')
  overlay('fused-dynamic',['fused_gate_up.py','build-fusion.py','build-dynamic-kernels.py','data/fused-dynamic.patch']);env.update(EP_FUSE_BN=bn,EP_FUSE_MIN=lo,EP_FUSE_MAX=hi)
 elif tag.startswith('graph-fusion-'):
  bn,lo,hi=tag.removeprefix('graph-fusion-').split('-')
  overlay('fused-act',['fused_gate_up.py','build-fusion.py']);env.update(EP_FUSE_BN=bn,EP_FUSE_MIN=lo,EP_FUSE_MAX=hi)
 elif tag.startswith('graph-repfix-'):
  mode,depth=tag.removeprefix('graph-repfix-').split('-')
  layers=','.join(map(str,range(8-int(depth),8)))
  overlay('full-experts',['generate-rep-tree.py','replicate_tree.py','build-full-rep.py'])
  env.update(EP_REPLICA_LAYERS=layers,EP_FULL_MODE=mode)
  if mode!='plain':env['EP_TREE_FILE']=str(root/'data/nccl-trees.json');code+=['data/nccl-trees.json']
 elif tag.startswith('graph-hier-'):
  mode=tag.removeprefix('graph-hier-');assert mode in ('list','packet')
  overlay('hier-experts',['build-hier.py','hier_reduce.py','hier_reduce_template.py','replicate_tree.py','data/nccl-trees.json','packed_dispatch.py'])
  env.update(EP_HIER_PACKET='1' if mode=='packet' else '0',EP_TREE_FILE=str(root/'data/nccl-trees.json'),EP_REPLICA_LAYERS='0,1,2,3,4,5,6,7')
 elif tag.startswith('graph-combo-switch-'):
  overlay('hybrid-experts',['build-hybrid.py','hybrid_policy.py','replicate_tree.py','data/nccl-trees.json'])
  env.update(EP_HYBRID_CAP=tag.rsplit('-',1)[-1],EP_TREE_FILE=str(root/'data/nccl-trees.json'),EP_REPLICA_LAYERS='0,1,2,3,4,5,6,7')
 elif tag=='graph-local-chunk':overlay('chunk-overlay',['sp_chunk.py','build-chunk.py'])
 elif tag.startswith('graph-dp-'):
  env['EP_DEBT_UNIT']=str(int(tag[9:]));overlay('dp-debt',['prefill_debt.py','build-dp.py'])
 elif tag=='graph-tiles-verified':
  env['VLLM_TUNED_CONFIG_FOLDER']=str(root/'data/tiles-all');code+=['select_tiles.py','data/tiles-all/E=32,N=768,device_name=NVIDIA_GeForce_RTX_4090.json']
 else:raise ValueError(tag)
 return dict(config='A',env=env,code=code)
def active(tag):
 if tag.startswith('graph-combo-switch-'):
  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else '';return 'EP4 hybrid replica take_local=False' in s and (tag.endswith('-0') or 'EP4 hybrid replica take_local=True' in s)
 if tag.startswith('graph-hier-'):
  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else '';return 'EP4 paired replica dispatch' in s
 if tag.startswith('graph-repfix-'):
  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else '';return 'EP4 full local replica' in s and ('plain' in tag or 'EP4 canonical partial reduction' in s)
 if tag.startswith('graph-fusion-'):
  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 fused gate/up SwiGLU hit' in f.read_text(errors='replace')
 if tag.startswith('graph-small-'):
  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 local assignment hit' in f.read_text(errors='replace')
 if tag.startswith('graph-slot-'):
  import json
  fs=list((root/'data').glob('applied-'+tag+'-rank*.jsonl'));return len(fs)==4 and all(len({json.loads(l)['layer'] for l in f.read_text().splitlines()})==8 for f in fs)

 if tag.startswith('graph-sparse-'):
  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 sparse SwiGLU hit' in f.read_text(errors='replace')
 if tag.startswith('graph-nccl-'):
  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else ''
  return any(k in s for k in ['NCCL_PROTO','NCCL_ALGO','NCCL_MAX_NCHANNELS'])
 if tag.startswith('graph-stride-'):
  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 pitched activation path' in f.read_text(errors='replace')
 if tag=='graph-calibrated-rs':
  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 calibrated return' in f.read_text(errors='replace')
 if tag.startswith('graph-ep4') or tag in ['graph-adaptive','graph-metadata']:
  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else ''
  if tag.startswith('graph-ep4-duplex'):return 'EP4 packet fast path' in s and 'EP4 RS fast path' in s
  return 'EP4 packet fast path' in s or 'EP4 measured-policy fast path' in s or 'EP4 RS fast path' in s
 return True

