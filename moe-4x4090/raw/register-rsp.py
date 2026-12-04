from pathlib import Path
p=Path('registry.py');s=p.read_text();anchor=" elif tag=='graph-local-chunk':"
if 'graph-calibrated-rs' not in s:
 s=s.replace(anchor," elif tag=='graph-calibrated-rs':\n  overlay('rsp-overlay',['rs_policy.py','ep4_return.py','build-rs-policy.py','data/rs-policy.json']);env['EP_RS_TABLE']=str(root/'data/rs-policy.json')\n"+anchor)
 s=s.replace("def active(tag):","def active(tag):\n if tag=='graph-calibrated-rs':\n  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 calibrated return' in f.read_text(errors='replace')")
 p.write_text(s)

