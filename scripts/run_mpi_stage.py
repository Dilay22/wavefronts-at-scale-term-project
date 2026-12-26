"""Reproducible MPI correctness, communication, model and scaling experiments."""
from pathlib import Path
import csv, io, itertools, json, math, os, random, re, statistics, subprocess, sys
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import nnls

ROOT=Path(__file__).resolve().parent.parent
os.chdir(ROOT)
LOG=ROOT/'logs'/'mpi';LOG.mkdir(parents=True,exist_ok=True)
PLOTS=ROOT/'plots';PLOTS.mkdir(exist_ok=True)
ENV=os.environ.copy();ENV.update(OMP_DYNAMIC='FALSE',OMP_NUM_THREADS='1')
LAUNCH=['mpiexec','--allow-run-as-root','--use-hwthread-cpus','--bind-to','none']
PATTERN=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')
RECORDS=LOG/'runs.jsonl'
# Each invocation has a separate directory to keep original measurements intact.
SESSION=LOG/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
SESSION.mkdir()
RECORDS=SESSION/'runs.jsonl'

def run(command, label, timeout=240, expect_ok=True):
    result=subprocess.run(command,env=ENV,text=True,capture_output=True,timeout=timeout)
    record=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),label=label,command=command,
                returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    with RECORDS.open('a') as f:f.write(json.dumps(record)+'\n')
    if expect_ok and result.returncode:
        raise RuntimeError(f'{label}: {result.stderr}\n{result.stdout}')
    return result

def align(version,n,m,ident=5,p=1,bh=128,label='alignment'):
    args=[str(ROOT/'build'/version),str(n),str(m),str(ident)]
    if version=='sw_mpi':args=LAUNCH+['-n',str(p)]+args+[str(bh)]
    result=run(args,label)
    match=PATTERN.fullmatch(result.stdout.strip())
    assert match, result.stdout
    return tuple(map(int,match.groups()[:4])),float(match.group(5)),result.stdout.strip()

def write_csv(name, rows):
    with (SESSION/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

print('MPI experiments started:',SESSION,flush=True)
for tool,args in [('mpicxx',['--version']),('mpiexec',['--version']),('lscpu',[])]:
    result=run([tool]+args,'inventory_'+tool)
    (SESSION/(tool+'.txt')).write_text(result.stdout+result.stderr)
(ROOT/'build').mkdir(exist_ok=True)
for source,target in [('src/sw_mpi.cpp','sw_mpi'),('src/mpi_pingpong.cpp','mpi_pingpong')]:
    run(['mpicxx','-std=c++17','-O2','-Wall','-Wextra','-DOMPI_SKIP_MPICXX=1',source,'-o','build/'+target],'compile_'+target)

# Full-table Python oracle is only for tiny validation, never production computation.
MASK=(1<<32)-1
SCORING=[(2,-3,-4),(3,-3,-5),(2,-2,-4),(3,-4,-5),(2,-4,-3),(3,-3,-6),(2,-3,-5),(3,-4,-6)]
def sequence(sid,length):
    values=[]
    for k in range(1,length+1):
        x=(sid^((k*0x9E3779B9)&MASK))&MASK
        x=((x^(x>>16))*0x85EBCA6B)&MASK
        x=((x^(x>>13))*0xC2B2AE35)&MASK
        values.append('ACGT'[(x^(x>>16))>>30])
    return values

def oracle(n,m,ident):
    seed=(1000*ident+17)&MASK
    a=sequence((2*seed)&MASK,n);b=sequence((2*seed+1)&MASK,m)
    match,mismatch,gap=SCORING[ident%8]
    h=[[0]*(m+1) for _ in range(n+1)]
    best=(0,1,1);checksum=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            value=max(0,h[i-1][j-1]+(match if a[i-1]==b[j-1] else mismatch),h[i-1][j]+gap,h[i][j-1]+gap)
            h[i][j]=value;checksum=(checksum+value)&MASK
            if value>best[0]:best=(value,i,j)
    return (*best,checksum)
public=[(10,10,(4,3,5,53)),(1000,1000,(22,356,813,1026557)),
        (2000,3000,(24,1994,2135,6187447)),(20000,20000,(32,4969,18131,411094352))]
checks=0
for p in [1,2]:
    for n,m,expected in public:
        answer,_,_=align('sw_mpi',n,m,0,p=p,bh=128,label='public_correctness')
        assert answer==expected,(p,n,m,answer,expected)
        checks+=1
print('PASS: 4 public cases at 1 and 2 ranks.',flush=True)
for n,m in itertools.product(range(1,9),repeat=2):
    expected=oracle(n,m,5)
    answer,_,_=align('sw_mpi',n,m,p=2,bh=3,label='tiny_oracle')
    assert answer==expected,(n,m,answer,expected)
    checks+=1
for bh in [1,2,7,16,64,129,4096]:
    for n,m in [(1,17),(17,1),(19,23),(23,19),(129,131),(131,129)]:
        expected=oracle(n,m,5)
        answer,_,_=align('sw_mpi',n,m,p=2,bh=bh,label='block_boundary_correctness')
        assert answer==expected,(bh,n,m,answer,expected)
        checks+=1
# Other scoring columns and tie winners must also work across rank boundaries.
for ident in [1,2,3,4,6,7]:
    answer,_,_=align('sw_mpi',19,23,ident,p=2,bh=7,label='other_scoring_ids')
    assert answer==oracle(19,23,ident)
    checks+=1
for args in [[],['0','10','5'],['10','10','-1'],['10','10','5','0']]:
    result=run(LAUNCH+['-n','2',str(ROOT/'build'/'sw_mpi')]+args,'invalid_input',expect_ok=False)
    assert result.returncode!=0 and not result.stdout
print(f'PASS: {checks} MPI correctness cases and 4 invalid inputs.',flush=True)

# Two-rank within-VM ping-pong: each one-way sample is mean RTT/2 in one batch.
result=run(LAUNCH+['-n','2',str(ROOT/'build'/'mpi_pingpong')],'pingpong',timeout=300)
(SESSION/'pingpong_raw.csv').write_text(result.stdout)
raw=list(csv.DictReader(io.StringIO(result.stdout)))
assert len(raw)==125
sizes=sorted({int(r['bytes']) for r in raw})
medians=[statistics.median(float(r['one_way_seconds']) for r in raw if int(r['bytes'])==n) for n in sizes]
# Fit nonnegative latency/inverse bandwidth, with scaled columns for conditioning.
x=np.column_stack([np.ones(len(sizes)),np.array(sizes)/1e6]);y=np.array(medians)
coef,_=nnls(x,y);alpha=float(coef[0]);beta=float(coef[1]/1e6)
free=np.linalg.lstsq(x,y,rcond=None)[0]
predicted=alpha+beta*np.array(sizes)
r2=1-float(np.sum((y-predicted)**2)/np.sum((y-y.mean())**2))
fit=dict(alpha_seconds=alpha,beta_seconds_per_byte=beta,r2=r2,
         unconstrained_alpha_seconds=float(free[0]),unconstrained_beta_seconds_per_byte=float(free[1]/1e6),
         method='Nonnegative least squares on median of five RTT/2 batches per size; all 25 sizes equally weighted',
         scope='Two ranks on one Colab VM; shared-memory transport; not inter-node network latency')
(SESSION/'pingpong_fit.json').write_text(json.dumps(fit,indent=2))
write_csv('pingpong_medians.csv',[dict(bytes=n,median_one_way_seconds=t,predicted_seconds=alpha+beta*n) for n,t in zip(sizes,medians)])
print('Ping-pong fit:',json.dumps(fit),flush=True)
fig,ax=plt.subplots(figsize=(6.4,4.2));ax.loglog(sizes,medians,'o',label='Measured: median of five batches');ax.loglog(sizes,predicted,'-',label='Nonnegative alpha + beta*n fit')
ax.set(xlabel='Message size (bytes)',ylabel='One-way equivalent seconds (RTT/2)',title='MPI ping-pong within one Colab VM');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(PLOTS/'mpi_pingpong.png',dpi=180);plt.close(fig)

# Fresh sequential runs measure tc and provide comparable speedup baselines.
N=M=10000
baselines={}
for n,m in [(N,M),(N,M//2)]:
    expected=None;times=[]
    for rep in range(1,6):
        answer,seconds,_=align('sw_sequential',n,m,label=f'sequential_baseline_{n}_{m}_{rep}')
        if expected is None:expected=answer
        assert answer==expected
        times.append(seconds)
    baselines[n,m]=dict(answer=expected,seconds=statistics.median(times),times=times)
tc=baselines[N,M]['seconds']/(N*M)
P=2;K=(M/P)*tc+4*beta;A=alpha+4*beta
continuous=math.sqrt(N*A/((P-1)*K)) if K>0 else 1.0
predicted_bh=max(1,min(N,round(continuous)))
heights=sorted(set([16,32,64,128,256,512,1024,4096,predicted_bh]))
# Approximate no-overlap pipeline: (ceil(N/B)+P-1)*(B*ceil(M/P)*tc + alpha+4*beta*(B+1)).
def model(n,m,p,bh):
    if p==1:return n*m*tc
    return (math.ceil(n/bh)+p-1)*(bh*math.ceil(m/p)*tc+alpha+4*beta*(bh+1))
model_info=dict(N=N,M=M,P=P,tc_seconds_per_cell=tc,
    continuous_optimum_bh=continuous,predicted_integer_bh=predicted_bh,heights=heights,
    formula='T ~= (ceil(N/B)+P-1) * (B*ceil(M/P)*tc + alpha + 4*beta*(B+1))',
    continuous_derivation='K=(M/P)*tc+4*beta; A=alpha+4*beta. T~N*K+(P-1)*A+N*A/B+(P-1)*K*B. dT/dB=0 -> B*=sqrt(N*A/((P-1)*K)).',
    caveats='Conservative equal-stage model; omits exact terminal send correction and partial last block. Assumes uniform ranks, no compute/communication overlap; shared-memory message regimes and cache effects are not captured. P=1 uses no communication. tc includes baseline row allocation/result tracking amortized over cells.')
(SESSION/'model.json').write_text(json.dumps(model_info,indent=2))
print('Model predicts block height',predicted_bh,'from own measured constants.',flush=True)
# Warmup per configuration, then shuffle config order each measured repetition.
configs=[(2,N,M,bh) for bh in heights]+[(1,N,M,128),(1,N,M//2,128)]
for p,n,m,bh in configs:
    assert align('sw_mpi',n,m,p=p,bh=bh,label='mpi_benchmark_warmup')[0]==baselines[n,m]['answer']
rng=random.Random(5017);measurements=[]
for rep in range(1,6):
    order=configs.copy();rng.shuffle(order)
    for p,n,m,bh in order:
        answer,seconds,raw_output=align('sw_mpi',n,m,p=p,bh=bh,label=f'mpi_benchmark_rep_{rep}')
        assert answer==baselines[n,m]['answer'],(p,n,m,bh,answer)
        measurements.append(dict(ranks=p,n=n,m=m,bh=bh,id=5,run=rep,seconds=seconds,output=raw_output))
    print(f'MPI benchmark repetition {rep}/5 complete.',flush=True)
write_csv('benchmark_raw.csv',measurements)
def median_time(p,n,m,bh):
    samples=[r['seconds'] for r in measurements if (r['ranks'],r['n'],r['m'],r['bh'])==(p,n,m,bh)]
    assert len(samples)==5
    return statistics.median(samples)
sweep=[dict(bh=bh,ranks=2,n=N,m=M,id=5,runs=5,median_seconds=median_time(2,N,M,bh),predicted_seconds=model(N,M,2,bh)) for bh in heights]
write_csv('block_height_model.csv',sweep)
best_bh=min(heights,key=lambda bh:median_time(2,N,M,bh))
best_seconds=median_time(2,N,M,best_bh)
fig,ax=plt.subplots(figsize=(6.4,4.2));ax.plot(heights,[r['median_seconds'] for r in sweep],'o-',label='Measured median, five runs');ax.plot(heights,[r['predicted_seconds'] for r in sweep],'s--',label='Model using measured tc, alpha, beta');ax.axvline(predicted_bh,color='gray',linestyle=':',label=f'Predicted B*={predicted_bh}')
ax.set_xscale('log',base=2);ax.set(xlabel='Block height B',ylabel='Seconds',title='MPI pipeline: predicted versus measured (2 ranks)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(PLOTS/'mpi_block_height_model.png',dpi=180);plt.close(fig)
strong=[];weak=[]
mpi1=median_time(1,N,M,128)
weak1=median_time(1,N,M//2,128)
for p in [1,2]:
    seconds=mpi1 if p==1 else best_seconds
    strong.append(dict(ranks=p,n=N,m=M,bh=128 if p==1 else best_bh,id=5,runs=5,median_seconds=seconds,
                       gcups=N*M/seconds/1e9,speedup_vs_sequential=baselines[N,M]['seconds']/seconds,
                       efficiency_vs_sequential=baselines[N,M]['seconds']/seconds/p,
                       speedup_vs_mpi1=mpi1/seconds,efficiency_vs_mpi1=mpi1/seconds/p))
    seconds=weak1 if p==1 else best_seconds
    weak.append(dict(ranks=p,n=N,m=(M//2)*p,bh=128 if p==1 else best_bh,id=5,runs=5,
                     cells_per_rank=N*(M//2),median_seconds=seconds,
                     scaled_speedup=p*weak1/seconds,weak_efficiency=weak1/seconds))
write_csv('strong_scaling.csv',strong);write_csv('weak_scaling.csv',weak)
write_csv('sequential_baselines.csv',[dict(n=n,m=m,id=5,runs=5,median_seconds=v['seconds'],gcups=n*m/v['seconds']/1e9) for (n,m),v in baselines.items()])
fig,axes=plt.subplots(1,2,figsize=(9,3.8))
axes[0].plot([1,2],[r['speedup_vs_sequential'] for r in strong],'o-',label='Vs sequential baseline');axes[0].plot([1,2],[r['speedup_vs_mpi1'] for r in strong],'s--',label='Vs MPI at P=1');axes[0].set(title='Strong scaling: fixed 10,000 x 10,000',xlabel='MPI ranks',ylabel='Speedup',xticks=[1,2]);axes[0].legend(fontsize=8)
axes[1].plot([1,2],[r['weak_efficiency'] for r in weak],'o-');axes[1].axhline(1,color='gray',linestyle=':');axes[1].set(title='Weak scaling: 50 million cells per rank',xlabel='MPI ranks',ylabel='Weak efficiency T1/Tp',xticks=[1,2]);fig.tight_layout();fig.savefig(PLOTS/'mpi_scaling.png',dpi=180);plt.close(fig)
# Peak memory is measured for a 100,000 x 1,000 rectangular case; not a 10^10-cell timing.
if Path('/usr/bin/time').exists():
    for p in [1,2]:
        r=run(LAUNCH+['-n',str(p),'/usr/bin/time','-v',str(ROOT/'build'/'sw_mpi'),'100000','1000','5',str(best_bh)],'mpi_peak_memory')
        (SESSION/f'peak_memory_{p}_ranks.txt').write_text(r.stdout+r.stderr)
        assert PATTERN.fullmatch(r.stdout.strip())
summary=dict(correctness_cases=checks,invalid_inputs=4,pingpong_sizes=len(sizes),pingpong_batches_per_size=5,
             benchmark_repetitions=5,best_measured_bh=best_bh,predicted_bh=predicted_bh,
             strong_scaling=strong,weak_scaling=weak,fit=fit,
             limitations='Single Colab VM, 2 exposed logical processors. MPI ranks limited to 1/2. No inter-node measurements. Initial performance cases are 10000x10000, not final 100000x100000. Model is tested, not assumed accurate.')
(SESSION/'summary.json').write_text(json.dumps(summary,indent=2))
(LOG/'LATEST.txt').write_text(str(SESSION.relative_to(ROOT))+'\n')
print('MPI_STAGE_COMPLETE',json.dumps(summary),flush=True)
