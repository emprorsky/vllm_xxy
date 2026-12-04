from pathlib import Path
p=Path('replay.py');s=p.read_text();a="  pin=os.environ.get('EP_FIXED_DP') if mode=='correct' else None";assert a in s
s=s.replace(a,"""  placement=os.environ.get('EP_PIN_ARRIVAL','balanced')
  pin=str(index%2) if placement=='balanced' else str(1 if index%8==7 else 0)
  if placement=='single':pin='0'""")
Path('replay_pinned_traffic.py').write_text(s)

