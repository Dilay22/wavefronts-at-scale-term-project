"""D3 skewed-dependency validation and reproducible measurements."""
from pathlib import Path
from datetime import datetime,timezone
import csv,itertools,json,os,random,re,statistics,subprocess,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent;os.chdir(ROOT)
LOG=ROOT/'logs/extension';LOG.mkdir(parents=True,exist_ok=True)
SESSION=LOG/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');SESSION.mkdir()
PLOTS=ROOT/'plots';PLOTS.mkdir(exist_ok=True)
ENV=os.environ.copy();ENV.update(OMP_DYNAMIC='FALSE',OMP_NUM_THREADS='1')
ENV.pop('SW_CUDA_MEMORY_LOG',None)
PATTERN=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')

def run(command,label,env=None,timeout=300,required=True):
    used=env or ENV
    r=subprocess.run(command,env=used,text=True,capture_output=True,timeout=timeout)
    record=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),command=command,label=label,
                config={key:used.get(key) for key in ['OMP_NUM_THREADS','SW_TILE_SIZE','SW_CUDA_MODE','SW_CUDA_MEMORY_LOG']},
                returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    with (SESSION/'runs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    if required and r.returncode:raise RuntimeError(f'{label}: {r.stdout}\n{r.stderr}')
    return r

def alignment(version,n,m,ident=5,threads=1,tile=64,mode='optimized',label='alignment',memory=None):
    env=ENV.copy();env.update(OMP_NUM_THREADS=str(threads),SW_TILE_SIZE=str(tile),SW_CUDA_MODE=mode)
    if memory:env['SW_CUDA_MEMORY_LOG']=str(memory)
    r=run(['build/'+version,str(n),str(m),str(ident)],label,env=env)
    found=PATTERN.fullmatch(r.stdout.strip());assert found,r.stdout
    return tuple(map(int,found.groups()[:4])),float(found.group(5)),r.stdout.strip()

def csv_out(name,rows):
    with (SESSION/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if not Path('/usr/bin/time').exists():
    raise SystemExit('Install GNU time before running this stage (Colab: apt-get install -y time).')
print('D3_EXTENSION_STARTED',SESSION,flush=True)
(ROOT/'build').mkdir(exist_ok=True)
for version in ['sw_skew_sequential','sw_skew_omp','sw_skew_omp_tiled']:
    run(['g++','-std=c++17','-O2','-Wall','-Wextra','-fopenmp','src/main.cpp','src/'+version+'.cpp','-o','build/'+version],'compile_'+version)
run(['nvcc','-std=c++17','-O2','-lineinfo','-arch=sm_75','src/main.cpp','src/sw_skew_cuda.cu','-o','build/sw_skew_cuda'],'compile_skew_cuda')
print('All D3 C++ and CUDA variants compiled.',flush=True)
CPU=['sw_skew_sequential','sw_skew_omp','sw_skew_omp_tiled']
VARIANTS=[(v,None) for v in CPU]+[('sw_skew_cuda',mode) for mode in ['naive','tiled','optimized']]
public=[(10,10,(4,3,5,53)),(1000,1000,(22,356,812,1228663)),
        (2000,3000,(28,104,2413,7390761)),(20000,20000,(34,10207,3470,489273430))]
checks=0
for version,mode in VARIANTS:
    threads_list=[1,2] if version in ['sw_skew_omp','sw_skew_omp_tiled'] else [1]
    for p in threads_list:
        for n,m,expected in public:
            answer,_,_=alignment(version,n,m,0,threads=p,mode=mode or 'optimized',label='D3_public_correctness')
            assert answer==expected,(version,mode,p,n,m,answer,expected);checks+=1
    print('PASS D3 public tests:',version,mode,flush=True)
MASK=(1<<32)-1
SCORING=[(2,-3,-4),(3,-3,-5),(2,-2,-4),(3,-4,-5),(2,-4,-3),(3,-3,-6),(2,-3,-5),(3,-4,-6)]
def sequence(stream,size):
    values=[]
    for k in range(1,size+1):
        x=(stream^((k*0x9E3779B9)&MASK))&MASK
        x=((x^(x>>16))*0x85EBCA6B)&MASK;x=((x^(x>>13))*0xC2B2AE35)&MASK
        values.append('ACGT'[(x^(x>>16))>>30])
    return values

def oracle(n,m,ident):
    seed=(1000*ident+17)&MASK;a=sequence(2*seed&MASK,n);b=sequence((2*seed+1)&MASK,m)
    match,mismatch,gap=SCORING[ident%8];h=[[0]*(m+1) for _ in range(n+1)]
    best=(0,1,1);checksum=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            value=max(0,h[i-1][j-1]+(match if a[i-1]==b[j-1] else mismatch),h[i-1][j]+gap,h[i][j-1]+gap,
                      h[i-1][j+1]+gap if j<m else 0)
            h[i][j]=value;checksum=(checksum+value)&MASK
            if value>best[0]:best=(value,i,j)
    return (*best,checksum)
for n,m in itertools.product(range(1,9),repeat=2):
    expected=oracle(n,m,5)
    for version,mode in VARIANTS:
        answer,_,_=alignment(version,n,m,threads=2 if version.startswith('sw_skew_omp') else 1,
                            mode=mode or 'optimized',label='D3_tiny_oracle')
        assert answer==expected,(version,mode,n,m,answer,expected);checks+=1
print('PASS: 384 tiny D3 comparisons against independent full-table oracle.',flush=True)
shapes=[(1,256),(256,1),(7,11),(65,63),(129,128),(128,129),(257,259),(259,257)]
references={(n,m):oracle(n,m,5) for n,m in shapes}
for tile in [1,2,3,7,16,64,128,256]:
    for n,m in shapes:
        answer,_,_=alignment('sw_skew_omp_tiled',n,m,threads=2,tile=tile,label='D3_CPU_sheared_tile_boundary')
        assert answer==references[n,m],(tile,n,m,answer,references[n,m]);checks+=1
for tile in [8,16,32,64,128,256]:
    for n,m in shapes:
        for mode in ['tiled','optimized']:
            answer,_,_=alignment('sw_skew_cuda',n,m,tile=tile,mode=mode,label='D3_GPU_sheared_tile_boundary')
            assert answer==references[n,m],(mode,tile,n,m,answer,references[n,m]);checks+=1
for ident in [0,1,2,3,4,6,7]:
    expected=oracle(19,23,ident)
    for version,mode in VARIANTS:
        answer,_,_=alignment(version,19,23,ident,mode=mode or 'optimized',threads=2,label='D3_other_scoring_ids')
        assert answer==expected,(version,mode,ident,answer,expected);checks+=1
for version in CPU+['sw_skew_cuda']:
    r=run(['build/'+version,'0','10','5'],'D3_invalid_input',required=False)
    assert r.returncode and not r.stdout
print(f'PASS: {checks} D3 correctness cases and four invalid-input checks.',flush=True)

# Five repeats per configuration; use D3 sequential, NOT original recurrence, as baseline.
N=M=10000
expected=alignment('sw_skew_sequential',N,M,label='D3_primary_reference')[0]
configs=[('sw_skew_sequential','cpu',1,0),('sw_skew_omp','weighted',1,0),('sw_skew_omp','weighted',2,0)]
configs += [('sw_skew_omp_tiled','sheared',p,t) for p in [1,2] for t in [8,16,32,64,128,256]]
configs += [('sw_skew_cuda','naive',1,32)]+[('sw_skew_cuda',mode,1,t) for mode in ['tiled','optimized'] for t in [8,16,32,64,128,256]]
for version,mode,p,tile in configs:
    answer,_,_=alignment(version,N,M,threads=p,tile=tile or 64,mode=mode if version=='sw_skew_cuda' else 'optimized',label='D3_benchmark_warmup')
    assert answer==expected,(version,mode,p,tile,answer,expected)
raw=[];rng=random.Random(5017)
for rep in range(1,6):
    order=configs.copy();rng.shuffle(order)
    for version,mode,p,tile in order:
        answer,seconds,output=alignment(version,N,M,threads=p,tile=tile or 64,mode=mode if version=='sw_skew_cuda' else 'optimized',label=f'D3_benchmark_{rep}')
        assert answer==expected and seconds>0
        raw.append(dict(version=version,mode=mode,threads=p,tile=tile,n=N,m=M,id=5,run=rep,seconds=seconds,output=output))
    print('D3 primary benchmark repetition',rep,'/ 5 complete.',flush=True)
csv_out('benchmark_raw.csv',raw)
def median(config):
    version,mode,p,tile=config
    samples=[r['seconds'] for r in raw if (r['version'],r['mode'],r['threads'],r['tile'])==config]
    assert len(samples)==5
    return statistics.median(samples)
base=median(configs[0]);rows=[]
for config in configs:
    version,mode,p,tile=config;t=median(config)
    rows.append(dict(version=version,mode=mode,threads=p,tile=tile,n=N,m=M,id=5,runs=5,median_seconds=t,gcups=N*M/t/1e9,speedup_vs_skew_sequential=base/t))
csv_out('benchmark_summary.csv',rows)
best_cpu={p:min((r for r in rows if r['version']=='sw_skew_omp_tiled' and r['threads']==p),key=lambda r:r['median_seconds']) for p in [1,2]}
best_gpu={mode:min((r for r in rows if r['version']=='sw_skew_cuda' and r['mode']==mode),key=lambda r:r['median_seconds']) for mode in ['naive','tiled','optimized']}
fig,ax=plt.subplots(figsize=(6.4,4.2))
for mode in ['tiled','optimized']:
    s=[r for r in rows if r['version']=='sw_skew_cuda' and r['mode']==mode]
    ax.plot([r['tile'] for r in s],[r['gcups'] for r in s],'o-',label='D3 '+mode)
ax.axhline(best_gpu['naive']['gcups'],color='gray',linestyle='--',label='D3 naive weighted diagonals')
ax.set_xscale('log',base=2);ax.set(xlabel='Tile side T in sheared coordinates',ylabel='GCUPS',title='D3 CUDA: 10000 x 10000, five-run medians');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(PLOTS/'extension_cuda_tile_size.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.4,4.2))
weighted=[next(r for r in rows if r['version']=='sw_skew_omp' and r['threads']==p) for p in [1,2]]
ax.plot([1,2],[r['speedup_vs_skew_sequential'] for r in weighted],'o-',label='D3 weighted cell wavefront')
selected_tile=best_cpu[2]['tile'];tiled=[next(r for r in rows if r['version']=='sw_skew_omp_tiled' and r['threads']==p and r['tile']==selected_tile) for p in [1,2]]
ax.plot([1,2],[r['speedup_vs_skew_sequential'] for r in tiled],'s-',label=f'D3 sheared tiles, T={selected_tile}')
ax.axhline(1,color='gray',linestyle='--');ax.set(xlabel='OpenMP threads',ylabel='Speedup over D3 sequential',xticks=[1,2],title='D3 OpenMP on one core / two hardware threads');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(PLOTS/'extension_openmp_scaling.png',dpi=180);plt.close(fig)
print('D3 primary medians and tile sweeps saved.',flush=True)

# Target-sized GPU comparison with its OWN five-run D3 sequential baseline.
L=100000;large_cpu=[];large_expected=None
for rep in range(1,6):
    answer,seconds,output=alignment('sw_skew_sequential',L,L,label=f'D3_large_sequential_{rep}')
    if large_expected is None:large_expected=answer
    assert answer==large_expected
    large_cpu.append(dict(n=L,m=L,id=5,run=rep,seconds=seconds,output=output))
    print('D3 large sequential baseline',rep,'/ 5 complete.',flush=True)
csv_out('large_sequential_raw.csv',large_cpu);large_base=statistics.median(r['seconds'] for r in large_cpu)
large_raw=[]
for rep in range(1,6):
    order=list(best_gpu);rng.shuffle(order)
    for mode in order:
        tile=best_gpu[mode]['tile']
        answer,seconds,output=alignment('sw_skew_cuda',L,L,mode=mode,tile=tile,label=f'D3_large_cuda_{rep}',memory=SESSION/f'memory_cuda_{mode}.json' if rep==1 else None)
        assert answer==large_expected and seconds>0,(mode,answer,large_expected)
        large_raw.append(dict(mode=mode,tile=tile,n=L,m=L,id=5,run=rep,seconds=seconds,output=output))
    print('D3 large CUDA repetition',rep,'/ 5 complete.',flush=True)
csv_out('large_cuda_raw.csv',large_raw)
large_rows=[]
for mode in best_gpu:
    t=statistics.median(r['seconds'] for r in large_raw if r['mode']==mode)
    large_rows.append(dict(mode=mode,tile=best_gpu[mode]['tile'],n=L,m=L,id=5,runs=5,median_seconds=t,gcups=L*L/t/1e9,speedup_vs_skew_sequential=large_base/t))
csv_out('large_cuda_summary.csv',large_rows)
# Rectangular N=100000 OpenMP correctness and process peak-memory evidence.
rect_expected=alignment('sw_skew_sequential',100000,1000,label='D3_rectangular_reference')[0]
for version in CPU:
    tile=best_cpu[2]['tile'] if version=='sw_skew_omp_tiled' else 64
    answer,_,_=alignment(version,100000,1000,threads=2,tile=tile,label='D3_large_rectangular_CPU_check')
    assert answer==rect_expected
    env=ENV.copy();env.update(OMP_NUM_THREADS='2',SW_TILE_SIZE=str(tile))
    r=run(['/usr/bin/time','-v','build/'+version,'100000','1000','5'],'D3_peak_memory',env=env)
    (SESSION/('memory_'+version+'.txt')).write_text(r.stdout+r.stderr)
    assert PATTERN.fullmatch(r.stdout.strip())
fig,ax=plt.subplots(figsize=(6.4,4.2));ax.bar([r['mode'] for r in large_rows],[r['gcups'] for r in large_rows]);ax.set(ylabel='GCUPS',title='D3 CUDA: 100000 x 100000, five-run medians');fig.tight_layout();fig.savefig(PLOTS/'extension_large_cuda.png',dpi=180);plt.close(fig)
summary=dict(extension='D3 skewed dependency',no_oral_defense_user_update=True,correctness_cases=checks,invalid_inputs=4,
    primary_runs=len(raw),primary_size=[N,M],primary_baseline_seconds=base,best_cpu=best_cpu,best_gpu=best_gpu,
    large_size=[L,L],large_expected=list(large_expected),large_sequential_median_seconds=large_base,
    large_cuda_summary=large_rows,large_gpu_runs=len(large_raw),large_cpu_runs=len(large_cpu),
    schedule='d=2*i+j; left and upper-right at d-1, above at d-2, diagonal at d-3; four rolling diagonals',
    tiling='u=i, v=i+j; rectangular tiles in the sheared grid scheduled by tile_row+tile_col; two left halo columns and a top border; invalid padding cleared but not counted',
    comparison='D3 solves a CHANGED recurrence. All D3 speedups use the D3 sequential baseline. Do not use original Smith-Waterman timings or answers as its correctness/performance baseline.',
    limitations='One Colab T4; one CPU core with two hardware threads. CPU D3 scaling uses 10000-scale medians; target-sized GPU cases and a 100000x1000 CPU memory/correctness case are separate.')
(SESSION/'summary.json').write_text(json.dumps(summary,indent=2));(LOG/'LATEST.txt').write_text(str(SESSION.relative_to(ROOT))+'\n')
print('D3_EXTENSION_COMPLETE',json.dumps(summary),flush=True)
