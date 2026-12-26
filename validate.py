import csv, json, hashlib, statistics as st, math
from pathlib import Path
from itertools import product
keys=list(product([128,512,1024,2048],['forward','forward_backward'],['fp32','bf16'],['math','auto']))
def read(f):
    d=json.loads(Path(f).read_text());rs=d['results']
    assert len(rs)==32 and d['torch']=='2.11.0+cu128'
    m={(r['n'],r['mode'],r['dtype'],r['backend']):r for r in rs};assert set(m)==set(keys)
    for key,r in m.items():
        assert r['status']=='ok' and len(r['samples_ms'])==5
        assert all(math.isfinite(x) and x>0 for x in r['samples_ms'])
        assert abs(r['median_ms']-st.median(r['samples_ms']))<1e-10
        assert r['peak_extra_mib']>=0
        assert len(r['errors'])==(1 if key[1]=='forward' else 4)
        assert all(0<=x['rel_l2'] < (1e-4 if key[2]=='fp32' else .02) for x in r['errors'])
        assert any('attention_math' in x for x in r['operators']) if key[3]=='math' else any('efficient_attention' in x for x in r['operators'])
    return d,m
d5,m5=read('rtx5080.json');d5r,m5r=read('rtx5080-repeat.json')
d3,m3=read('rtx3080.json');d3r,m3r=read('rtx3080-repeat.json')
assert '5080' in d5['gpu'] and d5['gpu']==d5r['gpu']
assert '3080' in d3['gpu'] and d3['gpu']==d3r['gpu']
assert d5['protocol']==d3['protocol']==d5r['protocol']==d3r['protocol']
for f in ['tiny-reference.json','tiny-reference-3080.json']:
    d=json.loads(Path(f).read_text());assert len(d['checks'])==2
    for r in d['checks']:assert max(r['math_reference_relative_errors'])<(.00001 if r['dtype']=='fp32' else .02) and r['causal_prefix_max_abs']<.01
report=[]
for key in keys:
    a,b=m5[key],m5r[key];c,d=m3[key],m3r[key]
    t5=st.mean([a['median_ms'],b['median_ms']]);t3=st.mean([c['median_ms'],d['median_ms']])
    report.append(dict(n=key[0],mode=key[1],dtype=key[2],backend=key[3],ms5080=t5,ms3080=t3,ratio3080_over5080=t3/t5,peak_extra_mib5080=st.mean([a['peak_extra_mib'],b['peak_extra_mib']]),peak_extra_mib3080=st.mean([c['peak_extra_mib'],d['peak_extra_mib']]),max_rel_l2=max(e['rel_l2'] for r in (a,b,c,d) for e in r['errors']),range5080=[min(a['median_ms'],b['median_ms']),max(a['median_ms'],b['median_ms'])],range3080=[min(c['median_ms'],d['median_ms']),max(c['median_ms'],d['median_ms'])]))
Path('comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
with Path('comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
print('Validated 128 records, 640 timing groups, both tiny-reference fixtures.')
for r in report:
    if r['n']==2048:print({k:round(v,5) if isinstance(v,float) else v for k,v in r.items() if k not in ('range5080','range3080')})
print('5080 lower mean in',sum(r['ratio3080_over5080']>1 for r in report),'of 32 matched conditions')
print('Max relative L2 FP32',max(r['max_rel_l2'] for r in report if r['dtype']=='fp32'),'BF16',max(r['max_rel_l2'] for r in report if r['dtype']=='bf16'))
table=['| Mode | Dtype | Backend | RTX 5080 ms | RTX 3080 ms | 3080 / 5080 | Extra MiB (5080 / 3080) |','|---|---|---|---:|---:|---:|---:|']
for r in report:
    if r['n']==2048:table.append(f"| {r['mode']} | {r['dtype']} | {r['backend']} | {r['ms5080']:.3f} | {r['ms3080']:.3f} | {r['ratio3080_over5080']:.2f} | {r['peak_extra_mib5080']:.1f} / {r['peak_extra_mib3080']:.1f} |")
Path('table.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
