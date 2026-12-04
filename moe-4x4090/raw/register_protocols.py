from pathlib import Path
p=Path('registry.py');s=p.read_text();anchor=" elif tag=='graph-local-chunk':"
if 'graph-nccl-' not in s:
 s=s.replace(anchor,""" elif tag.startswith('graph-nccl-'):
  prof=tag.removeprefix('graph-nccl-')
  opts={'ll':{'NCCL_PROTO':'LL'},'simple':{'NCCL_PROTO':'Simple'},'ring':{'NCCL_ALGO':'Ring'},'tree':{'NCCL_ALGO':'Tree'},'channels2':{'NCCL_MAX_NCHANNELS':'2'},'channels4':{'NCCL_MAX_NCHANNELS':'4'}}
  env.update(opts[prof]);env.update(NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='ENV');code+=['ar-proto-calibrate.py','select_proto.py']
"""+anchor)
 s=s.replace('def active(tag):',"""def active(tag):
 if tag.startswith('graph-nccl-'):
  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else ''
  return any(k in s for k in ['NCCL_PROTO','NCCL_ALGO','NCCL_MAX_NCHANNELS'])""")
 p.write_text(s)

