from pathlib import Path
p=Path('fused_gate_up.py');s=p.read_text().replace('num_warps=4,num_stages=3','num_warps=4,num_stages=1');p.write_text(s)
p=Path('fusion_bench.py');s=p.read_text().replace("['native','native2',32,64,128]","['native','native2',16,32,64]");p.write_text(s)
p=Path('select_fusion.py');s=p.read_text().replace('for x in [32,64,128]:','for x in [16,32,64]:');p.write_text(s)

