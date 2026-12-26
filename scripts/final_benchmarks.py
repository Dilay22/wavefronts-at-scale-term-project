"""Final original-recurrence cross-version benchmark; resumable, five runs/configuration."""
from pathlib import Path
from datetime import datetime,timezone
import os,json,csv,subprocess,re,statistics,random
ROOT=Path(__file__).resolve().parent.parent;os.chdir(ROOT)
SESSION=ROOT/'logs/final';SESSION.mkdir(parents=True,exist_ok=True)
RAW=SESSION/'runs.jsonl';ENV=os.environ.copy();ENV.update(OMP_DYNAMIC='FALSE',OMP_NUM_THREADS='1')
ENV.pop('SW_CUDA_MEMORY_LOG',None)
PAT=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')
EXPECTED=(78,46088,59751,2289519520)
LAUNCH=['mpiexec','--allow-run-as-root','--use-hwthread-cpus','--bind-to','none']
def record(cmd,label,env=ENV,key=None):
 r=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=600)
 item=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),command=cmd,label=label,key=key,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
 with RAW.open('a') as f:f.write(json.dumps(item)+'\n')
 r.check_returncode();return r,item
# Runtime was reset between milestones: retain fresh hardware/compiler evidence.
for cmd,label in [(['lscpu'],'cpu'),(['g++','--version'],'compiler'),(['mpiexec','--version'],'mpi'),(['nvidia-smi'],'gpu'),(['nvcc','--version'],'nvcc')]:record(cmd,'final_environment_'+label)
# Existing executables were rebuilt by the earlier stages. Record complete recipes here.
for v in ['sw_sequential','sw_omp_diagonal','sw_omp_tiled']:
 record(['g++','-std=c++17','-O2','-Wall','-Wextra','-fopenmp','src/main.cpp','src/'+v+'.cpp','-o','build/'+v],'final_compile_'+v)
record(['mpicxx','-std=c++17','-O2','-Wall','-Wextra','-DOMPI_SKIP_MPICXX=1','src/sw_mpi.cpp','-o','build/sw_mpi'],'final_compile_mpi')
# Freeze tuning chosen by the earlier 10000-square sweeps before target-size measurements.
small=list(csv.DictReader((ROOT/'logs/openmp_benchmark_summary.csv').open()))
best=min((r for r in small if r['version']=='sw_omp_tiled' and int(r['threads'])==2),key=lambda r:float(r['median_seconds']))
tile=int(best['tile'])
mpi_session=ROOT/(ROOT/'logs/mpi/LATEST.txt').read_text().strip()
mpi_summary=json.loads((mpi_session/'summary.json').read_text());bh=int(mpi_summary['best_measured_bh'])
configs=[('sw_sequential',1,0),('sw_omp_diagonal',1,0),('sw_omp_diagonal',2,0),('sw_omp_tiled',1,tile),('sw_omp_tiled',2,tile),('sw_mpi',1,bh),('sw_mpi',2,bh)]
prior=[json.loads(x) for x in RAW.read_text().splitlines()] if RAW.exists() else []
done={r['key']:r for r in prior if r.get('key') and r['returncode']==0}
raw=[];rng=random.Random(5017)
for rep in range(1,6):
 order=configs.copy();rng.shuffle(order)
 for v,p,t in order:
  key=f'{v}:{p}:{t}:{rep}'
  env=ENV.copy();env.update(OMP_NUM_THREADS=str(p),SW_TILE_SIZE=str(t or 64))
  cmd=LAUNCH+['-n',str(p),'build/sw_mpi','100000','100000','5',str(t)] if v=='sw_mpi' else ['build/'+v,'100000','100000','5']
  if key in done:item=done[key]
  else:_,item=record(cmd,'final_benchmark',env,key)
  match=PAT.fullmatch(item['stdout'].strip());assert match,item
  assert tuple(map(int,match.groups()[:4]))==EXPECTED,item
  raw.append(dict(version=v,workers=p,tile_or_block=t,n=100000,m=100000,id=5,run=rep,seconds=float(match.group(5)),output=item['stdout'].strip(),timestamp_utc=item['timestamp_utc']))
  print('FINAL_PROGRESS',len(raw),'/ 35',key,match.group(5),flush=True)
  with (SESSION/'benchmark_raw.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
base=statistics.median(r['seconds'] for r in raw if r['version']=='sw_sequential')
rows=[]
for v,p,t in configs:
 vals=[r['seconds'] for r in raw if (r['version'],r['workers'],r['tile_or_block'])==(v,p,t)]
 assert len(vals)==5
 med=statistics.median(vals);rows.append(dict(version=v,workers=p,tile_or_block=t,n=100000,m=100000,id=5,runs=5,median_seconds=med,gcups=10/med,speedup=base/med,efficiency=base/med/p))
with (SESSION/'benchmark_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Existing GNU-time records at 100000 x 1000 document process memory; report their dimensions explicitly.
summary=dict(size=[100000,100000],id=5,expected=EXPECTED,measured_runs=len(raw),baseline_seconds=base,selected_tile=tile,selected_mpi_block=bh,rows=rows,scope='Fresh CPU/MPI measurements after Colab reset. GPU comparison uses the retained five-run CUDA milestone, with its own contemporaneous baseline also reported. Timing is computation scope, not process wall time.')
(SESSION/'summary.json').write_text(json.dumps(summary,indent=2))
print('FINAL_BENCHMARKS_COMPLETE',json.dumps(summary),flush=True)
