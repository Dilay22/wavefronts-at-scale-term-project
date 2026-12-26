"""Build, validate, measure and profile the CUDA C++ alignment implementations."""
from pathlib import Path
from datetime import datetime,timezone
import csv,io,itertools,json,math,os,random,re,shutil,statistics,subprocess,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent;os.chdir(ROOT)
LOG=ROOT/'logs'/'cuda';LOG.mkdir(parents=True,exist_ok=True)
SESSION=LOG/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');SESSION.mkdir()
PLOTS=ROOT/'plots';PLOTS.mkdir(exist_ok=True)
RECORDS=SESSION/'runs.jsonl'
ENV=os.environ.copy();ENV.update(OMP_DYNAMIC='FALSE',OMP_NUM_THREADS='1')
ENV.pop('SW_CUDA_MEMORY_LOG',None)
PATTERN=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')

def run(command,label,env=None,timeout=300,required=True):
    try:
        r=subprocess.run(command,env=env or ENV,text=True,capture_output=True,timeout=timeout)
    except subprocess.TimeoutExpired as error:
        with RECORDS.open('a') as f:f.write(json.dumps(dict(label=label,command=command,timed_out=True,timeout=timeout))+'\n')
        if required:raise
        return None
    with RECORDS.open('a') as f:f.write(json.dumps(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),label=label,command=command,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))+'\n')
    if required and r.returncode:raise RuntimeError(f'{label}: {r.stdout}\n{r.stderr}')
    return r

def alignment(n,m,ident=5,mode=None,tile=32,label='alignment',memory_path=None):
    env=ENV.copy();env['SW_TILE_SIZE']=str(tile)
    if mode:env['SW_CUDA_MODE']=mode
    if memory_path:env['SW_CUDA_MEMORY_LOG']=str(memory_path)
    executable='sw_cuda' if mode else 'sw_sequential'
    r=run(['build/'+executable,str(n),str(m),str(ident)],label,env=env)
    found=PATTERN.fullmatch(r.stdout.strip());assert found,r.stdout
    return tuple(map(int,found.groups()[:4])),float(found.group(5)),r.stdout.strip()

def write_csv(name,rows):
    with (SESSION/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

print('CUDA stage started:',SESSION,flush=True)
for tool,args in [('nvcc',['--version']),('nvidia-smi',[]),('g++',['--version'])]:
    r=run([tool]+args,'inventory_'+tool);(SESSION/(tool+'.txt')).write_text(r.stdout+r.stderr)
r=run(['nvidia-smi','--query-gpu=name,memory.total,driver_version,compute_cap','--format=csv'],'gpu_properties')
(SESSION/'gpu_properties.csv').write_text(r.stdout)
assert 'T4' in r.stdout,'This build targets sm_75 on the selected T4; inspect a different GPU before changing flags.'
(ROOT/'build').mkdir(exist_ok=True)
run(['nvcc','-std=c++17','-O2','-lineinfo','-arch=sm_75','src/main.cpp','src/sw_cuda.cu','-o','build/sw_cuda'],'compile_cuda')
print('CUDA C++ compiled for the T4 (sm_75).',flush=True)

public=[(10,10,(4,3,5,53)),(1000,1000,(22,356,813,1026557)),(2000,3000,(24,1994,2135,6187447)),(20000,20000,(32,4969,18131,411094352))]
checks=0
for mode in ['naive','tiled','optimized']:
    for n,m,expected in public:
        answer,_,_=alignment(n,m,0,mode,label='public_correctness')
        assert answer==expected,(mode,n,m,answer,expected);checks+=1
    print('PASS: four public cases for',mode,flush=True)
# The full-table oracle is limited to tiny tests. Alignment production remains C++.
MASK=(1<<32)-1
SCORING=[(2,-3,-4),(3,-3,-5),(2,-2,-4),(3,-4,-5),(2,-4,-3),(3,-3,-6),(2,-3,-5),(3,-4,-6)]
def sequence(sid,length):
    out=[]
    for k in range(1,length+1):
        x=(sid^((k*0x9E3779B9)&MASK))&MASK
        x=((x^(x>>16))*0x85EBCA6B)&MASK;x=((x^(x>>13))*0xC2B2AE35)&MASK
        out.append('ACGT'[(x^(x>>16))>>30])
    return out

def oracle(n,m,ident):
    seed=(1000*ident+17)&MASK;a=sequence(2*seed&MASK,n);b=sequence((2*seed+1)&MASK,m)
    match,mismatch,gap=SCORING[ident%8];h=[[0]*(m+1) for _ in range(n+1)]
    best=(0,1,1);checksum=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            value=max(0,h[i-1][j-1]+(match if a[i-1]==b[j-1] else mismatch),h[i-1][j]+gap,h[i][j-1]+gap)
            h[i][j]=value;checksum=(checksum+value)&MASK
            if value>best[0]:best=(value,i,j)
    return (*best,checksum)
for n,m in itertools.product(range(1,9),repeat=2):
    expected=oracle(n,m,5)
    for mode in ['naive','tiled','optimized']:
        answer,_,_=alignment(n,m,mode=mode,label='tiny_oracle')
        assert answer==expected,(mode,n,m,answer,expected);checks+=1
print('PASS: 192 tiny ID 5 independent-oracle comparisons.',flush=True)
for tile in [8,16,32,64,128,256]:
    for n,m in [(1,257),(257,1),(7,11),(31,33),(65,63),(129,131),(257,259)]:
        expected=alignment(n,m,label='boundary_sequential_reference')[0]
        for mode in ['tiled','optimized']:
            answer,_,_=alignment(n,m,mode=mode,tile=tile,label='tile_boundary_correctness')
            assert answer==expected,(mode,tile,n,m,answer,expected);checks+=1
for ident in [1,2,3,4,6,7]:
    expected=oracle(19,23,ident)
    for mode in ['naive','tiled','optimized']:
        answer,_,_=alignment(19,23,ident,mode,label='other_scoring_ids')
        assert answer==expected,(mode,ident,answer,expected);checks+=1
for key,value in [('SW_TILE_SIZE','3'),('SW_TILE_SIZE','512'),('SW_CUDA_MODE','unknown')]:
    env=ENV.copy();env.update(SW_TILE_SIZE='32',SW_CUDA_MODE='optimized');env[key]=value
    r=run(['build/sw_cuda','10','10','5'],'invalid_cuda_configuration',env=env,required=False)
    assert r.returncode and not r.stdout
print(f'PASS: {checks} CUDA correctness cases and three invalid CUDA configurations.',flush=True)

N=M=10000
baseline_times=[];expected=None
for rep in range(1,6):
    answer,seconds,_=alignment(N,M,label=f'cpu_baseline_{rep}')
    if expected is None:expected=answer
    assert answer==expected;baseline_times.append(seconds)
base=statistics.median(baseline_times)
configs=[('naive',32)]+[(mode,tile) for mode in ['tiled','optimized'] for tile in [8,16,32,64,128,256]]
for mode,tile in configs:assert alignment(N,M,mode=mode,tile=tile,label='cuda_warmup')[0]==expected
raw=[];rng=random.Random(5017)
for rep in range(1,6):
    order=configs.copy();rng.shuffle(order)
    for mode,tile in order:
        answer,seconds,output=alignment(N,M,mode=mode,tile=tile,label=f'cuda_benchmark_{rep}')
        assert answer==expected and seconds>0
        raw.append(dict(mode=mode,tile=tile,n=N,m=M,id=5,run=rep,seconds=seconds,output=output))
    print('CUDA tile benchmark repetition',rep,'/ 5 complete.',flush=True)
write_csv('benchmark_raw.csv',raw)
summaries=[]
for mode,tile in configs:
    times=[r['seconds'] for r in raw if (r['mode'],r['tile'])==(mode,tile)]
    median=statistics.median(times)
    summaries.append(dict(mode=mode,tile=tile,n=N,m=M,id=5,runs=5,median_seconds=median,gcups=N*M/median/1e9,speedup_vs_sequential=base/median))
write_csv('benchmark_summary.csv',summaries)
write_csv('sequential_baseline.csv',[dict(n=N,m=M,id=5,run=k+1,seconds=t) for k,t in enumerate(baseline_times)])
best={mode:min((r for r in summaries if r['mode']==mode),key=lambda r:r['median_seconds']) for mode in ['naive','tiled','optimized']}
fig,ax=plt.subplots(figsize=(6.4,4.2))
for mode in ['tiled','optimized']:
    subset=[r for r in summaries if r['mode']==mode];ax.plot([r['tile'] for r in subset],[r['gcups'] for r in subset],'o-',label=mode)
ax.axhline(best['naive']['gcups'],color='gray',linestyle='--',label='naive, one launch per cell diagonal');ax.set_xscale('log',base=2);ax.set(xlabel='Tile side T',ylabel='GCUPS',title='CUDA tile-size sweep: medians of five runs');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(PLOTS/'cuda_tile_size.png',dpi=180);plt.close(fig)
print('Best initial CUDA configurations:',json.dumps(best),flush=True)

# Large target: repeat sequential AND all three GPU versions five times.
L=100000
large_cpu=[];large_expected=None
print('Starting 100,000 x 100,000 validation and five-repeat measurements.',flush=True)
for rep in range(1,6):
    answer,seconds,output=alignment(L,L,label=f'large_sequential_{rep}')
    if large_expected is None:large_expected=answer
    assert answer==large_expected
    large_cpu.append(dict(n=L,m=L,id=5,run=rep,seconds=seconds,output=output))
    print('Large sequential baseline',rep,'/ 5 complete.',flush=True)
write_csv('large_sequential_raw.csv',large_cpu)
large_base=statistics.median(r['seconds'] for r in large_cpu)
large_raw=[]
for rep in range(1,6):
    order=list(best);rng.shuffle(order)
    for mode in order:
        tile=best[mode]['tile']
        answer,seconds,output=alignment(L,L,mode=mode,tile=tile,label=f'large_cuda_{rep}',memory_path=SESSION/f'memory_{mode}.json' if rep==1 else None)
        assert answer==large_expected and seconds>0,(mode,answer,large_expected)
        large_raw.append(dict(mode=mode,tile=tile,n=L,m=L,id=5,run=rep,seconds=seconds,output=output))
    print('Large CUDA benchmark repetition',rep,'/ 5 complete.',flush=True)
write_csv('large_benchmark_raw.csv',large_raw)
large_summary=[]
for mode in best:
    median=statistics.median(r['seconds'] for r in large_raw if r['mode']==mode)
    large_summary.append(dict(mode=mode,tile=best[mode]['tile'],n=L,m=L,id=5,runs=5,median_seconds=median,gcups=L*L/median/1e9,speedup_vs_sequential=large_base/median))
write_csv('large_benchmark_summary.csv',large_summary)
fig,ax=plt.subplots(figsize=(6.4,4.2));ax.bar([r['mode'] for r in large_summary],[r['gcups'] for r in large_summary]);ax.set(ylabel='GCUPS',title='CUDA at 100,000 x 100,000: five-run medians');fig.tight_layout();fig.savefig(PLOTS/'cuda_large_gcups.png',dpi=180);plt.close(fig)

# Profiling must provide actual evidence; record failure if counters are restricted.
fastest=min(large_summary,key=lambda r:r['median_seconds'])
profile_env=ENV.copy();profile_env.update(SW_CUDA_MODE=fastest['mode'],SW_TILE_SIZE=str(fastest['tile']))
PN=PM=10000
kernel={'naive':'cell_diagonal_kernel','tiled':'tile_shared_kernel','optimized':'tile_register_kernel'}[fastest['mode']]
matching_launch_skip=PN-1 if fastest['mode']=='naive' else (PN+fastest['tile']-1)//fastest['tile']-1
profiling={}
if shutil.which('ncu'):
    command=['ncu','--target-processes','all','--kernel-name','regex:'+kernel,'--launch-skip',str(matching_launch_skip),'--launch-count','1','--set','basic','--csv','build/sw_cuda',str(PN),str(PM),'5']
    r=run(command,'nsight_compute',env=profile_env,timeout=240,required=False)
    if r is not None:
        (SESSION/'nsight_compute.txt').write_text(r.stdout+r.stderr);profiling['ncu_returncode']=r.returncode
    else:profiling['ncu_timed_out']=True
else:profiling['ncu_missing']=True
if shutil.which('nsys'):
    prefix=SESSION/'fastest_cuda_trace'
    command=['nsys','profile','--force-overwrite=true','--sample=none','--cpuctxsw=none','--trace=cuda','--output',str(prefix),'build/sw_cuda',str(PN),str(PM),'5']
    r=run(command,'nsight_systems',env=profile_env,timeout=240,required=False)
    if r is not None:
        (SESSION/'nsight_systems.txt').write_text(r.stdout+r.stderr);profiling['nsys_returncode']=r.returncode
        report=Path(str(prefix)+'.nsys-rep')
        if report.exists():
            stats=run(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_api_sum','--format','csv',str(report)],'nsight_systems_stats',timeout=180,required=False)
            if stats is not None:(SESSION/'nsight_systems_stats.txt').write_text(stats.stdout+stats.stderr)
    else:profiling['nsys_timed_out']=True
else:profiling['nsys_missing']=True
summary=dict(correctness_cases=checks,invalid_configurations=3,benchmark_runs=65,large_gpu_runs=15,large_cpu_runs=5,
    primary_size=[N,M],large_size=[L,L],large_expected=list(large_expected),large_sequential_median_seconds=large_base,
    best_primary=best,large_summary=large_summary,fastest_profiled=fastest,profiling=profiling,
    naive_alignment_launches_at_100000=199999,
    timing='CUDA event interval includes zeroing frontier buffers, partial initialization, alignment launches and final device reduction. Excludes context startup, cudaMalloc, sequence generation, sequence host-to-device transfers and final scalar device-to-host transfer. Sequential interval includes score-row allocation, alignment and result tracking. Speedups compare these computation intervals, not end-to-end application time.',
    memory='Explicit allocated device buffers are counted exactly; cudaMemGetInfo reports total device usage after computation, including context and any other device use. It is a snapshot, not a continuously sampled peak. No H table is stored or copied to the host.')
(SESSION/'summary.json').write_text(json.dumps(summary,indent=2));(LOG/'LATEST.txt').write_text(str(SESSION.relative_to(ROOT))+'\n')
print('CUDA_STAGE_COMPLETE',json.dumps(summary),flush=True)
