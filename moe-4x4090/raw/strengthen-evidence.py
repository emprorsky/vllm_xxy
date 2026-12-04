from pathlib import Path
p=Path('score_confirm.py');s=p.read_text()
if 'expected_rows=' not in s:
 s=s.replace('for g in groups:', "expected_rows=json.loads((d/f'tokens-{key}.json').read_text())\nfor g in groups:")
 s=s.replace("  expected=freeze['tokens_per_cycle'];","  assert ids[0]==tuple(x['id'] for x in expected_rows)\n  assert all(all(rr['input']==len(src['tokens'][:512]) and rr['success'] and len(rr['output_ids'])==8 for rr,src in zip(v['rows'],expected_rows)) for v in vals)\n  assert json.loads((d/f'service-{key}-{r}-{g}.json').read_text())['client_ok']\n  expected=freeze['tokens_per_cycle'];")
 p.write_text(s)
p=Path('live_ledger.py');s=p.read_text();s=s.replace(" if 'replica-' in tag:", """ if tag.startswith('graph-ep4-'):return '四 rank 真热路径 '+tag.removeprefix('graph-ep4-')
 if tag=='graph-calibrated-rs':return '按两套独立形状实测选择 NCCL 返回'
 if tag in ['graph-adaptive','graph-metadata']:return 'EP4 自适应分发或只打包 Top-K 元数据'
 if tag.startswith('graph-dp-'):return '按排队 Token 债务分发至 DP，单位 '+tag.rsplit('-',1)[-1]
 if tag=='graph-local-chunk':return '只物化本 TP rank 的序列切片'
 if 'rep2-' in tag:return '指定层各 DP 完整复制专家到 TP 对'
 if 'replica-' in tag:""") if '四 rank 真热路径' not in s else s
a=" g='—' if r['gain']"
if '不代表默认 EP4' not in s:s=s.replace(a," if r['tag'].startswith(('graph-packet-','graph-pad-','graph-fold-','packet-','pad-','fold-','graph-return','graph-both')):reason='仅作为运行对照，旧两 rank 分支不代表默认 EP4'\n"+a)
p.write_text(s)

