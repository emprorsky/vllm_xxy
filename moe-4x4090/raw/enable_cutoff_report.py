from pathlib import Path
p=Path('seal_evidence.py');s=p.read_text();k='files={}';assert s.count(k)==1
if 'import cutoff_report' not in s:p.write_text(s.replace(k,'import cutoff_report\n'+k))

