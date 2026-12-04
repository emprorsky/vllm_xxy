from pathlib import Path
p=Path('select_finalize.py');s=p.read_text()
if 'revised_families' not in s:
 s=s.replace(' if tag in excluded:continue',""" if tag in excluded:continue
 if split=='H2':
  revised_families=('graph-stride-','graph-sparse-','graph-nccl-','graph-slot-','graph-combo-','graph-small-','graph-fusion-','graph-cache-','graph-repfix-','graph-hier-')
  if not tag.startswith(revised_families):continue""")
 p.write_text(s)

