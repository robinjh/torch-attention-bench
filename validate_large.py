import json,statistics as st,math
from pathlib import Path
def read(f,tag):
    x=json.loads(Path(f).read_text());assert tag in x['gpu'] and x['torch']=='2.11.0+cu128'
    rows=x['runs'];assert len(rows)==8
    d={(r['b'],r['h'],r['n'],r['variant']):r for r in rows}
    assert set(d)=={(*v,m) for v in [(2,8,2048),(4,16,2048),(4,16,4096),(8,16,4096)] for m in ('hot','rotate')}
    for k,r in d.items():
        assert len(r['samples_ms'])==len(r['wall_samples_ms'])==7
        assert all(math.isfinite(t) and t>0 for t in r['samples_ms']+r['wall_samples_ms'])
        assert abs(st.median(r['samples_ms'])-r['median_ms'])<1e-10
        assert abs(st.median(r['wall_samples_ms'])-r['wall_median_ms'])<1e-10
        assert any('efficient_attention' in op for op in r['operators'])
    return d
a=read('large5080.json','5080');b=read('large3080.json','3080')
rows=[]
lines=['| B x H | Length | Input reuse | 5080 ms | 3080 ms |','|---|---:|---|---:|---:|']
for key,r in a.items():
    s=b[key];assert r['unique_input_mib']==s['unique_input_mib']
    rows.append(dict(b=key[0],h=key[1],n=key[2],variant=key[3],ms5080=r['median_ms'],ms3080=s['median_ms'],ratio3080_over5080=s['median_ms']/r['median_ms'],unique_input_mib=r['unique_input_mib']))
    lines.append(f"| {key[0]} x {key[1]} | {key[2]} | {key[3]} | {r['median_ms']:.3f} | {s['median_ms']:.3f} |")
Path('large-comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
Path('large-table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Validated 16 records and 112 timing groups.')
print('\n'.join(lines))
