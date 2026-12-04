"""Development ablation for corrected full-replica reduction at fractional memory cost."""
import sys,subprocess,time
from pathlib import Path
while not Path('data/confirmed-H2.json').exists():time.sleep(5)
for depth in [4,2,6,1]:
 cp=subprocess.run([sys.executable,'launch-graph-tag.py',f'graph-repfix-tree-{depth}'])
 print(depth,cp.returncode,flush=True)

