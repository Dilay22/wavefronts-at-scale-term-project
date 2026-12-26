import os, subprocess, re, csv, statistics, random
from pathlib import Path
root=Path(__file__).resolve().parent.parent
os.chdir(root)
pattern=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')
configs=[('sw_sequential',1,0)]+[('sw_omp_diagonal',p,0) for p in [1,2]]+ [('sw_omp_tiled',p,t) for p in [1,2] for t in [16,32,64,128,256]]
n=m=10000
def run(config):
    version,threads,tile=config
    env=os.environ.copy()
    env.update(OMP_DYNAMIC='FALSE',OMP_NUM_THREADS=str(threads),SW_TILE_SIZE=str(tile or 64))
    raw=subprocess.check_output(['build/'+version,str(n),str(m),'5'],env=env,text=True).strip()
    match=pattern.fullmatch(raw)
    assert match, raw
    return tuple(map(int,match.groups()[:4])),float(match.group(5)),raw
expected=run(configs[0])[0]
for config in configs: assert run(config)[0]==expected
rows=[]
with (root/'logs'/'openmp_benchmark_raw.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['version','threads','tile','n','m','id','repetition','seconds','output'])
    writer.writeheader()
    rng=random.Random(5017)
    for repeat in range(1,6):
        order=configs.copy(); rng.shuffle(order)
        for config in order:
            answer,seconds,raw=run(config)
            assert answer==expected,(config,raw,expected)
            row=dict(version=config[0],threads=config[1],tile=config[2],n=n,m=m,id=5,repetition=repeat,seconds=seconds,output=raw)
            rows.append(row); writer.writerow(row); f.flush()
baseline=statistics.median(r['seconds'] for r in rows if r['version']=='sw_sequential')
summary=[]
for version,threads,tile in configs:
    median=statistics.median(r['seconds'] for r in rows if (r['version'],r['threads'],r['tile'])==(version,threads,tile))
    summary.append(dict(version=version,threads=threads,tile=tile,n=n,m=m,id=5,runs=5,median_seconds=median,gcups=n*m/median/1e9,speedup=baseline/median))
with (root/'logs'/'openmp_benchmark_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
for row in summary: print(row['version'], 'threads',row['threads'],'tile',row['tile'],'median',round(row['median_seconds'],6),'speedup',round(row['speedup'],3),flush=True)
print('PASS: 65 measured runs; five per configuration; raw logs saved.')
