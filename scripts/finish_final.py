"""Fresh CUDA comparisons using the final CPU baseline; append, do not replace CPU data."""
from pathlib import Path
import os,json,csv,subprocess,re,statistics
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent.parent;os.chdir(ROOT);SESSION=ROOT/'logs/final'
PAT=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')
EXPECTED=(78,46088,59751,2289519520)
s=json.loads((SESSION/'summary.json').read_text());base=s['baseline_seconds']
raw=list(csv.DictReader((SESSION/'benchmark_raw.csv').open()));rows=[r for r in s['rows'] if not r['version'].startswith('sw_cuda_')]
raw=[r for r in raw if not r['version'].startswith('sw_cuda_')]
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OMP_DYNAMIC='FALSE');env.pop('SW_CUDA_MEMORY_LOG',None)
def record(cmd,label,used=env):
 r=subprocess.run(cmd,env=used,text=True,capture_output=True,timeout=600)
 item=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),command=cmd,label=label,config={k:used.get(k) for k in ['OMP_NUM_THREADS','SW_TILE_SIZE','SW_CUDA_MODE']},returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
 with (SESSION/'runs.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
 r.check_returncode();return r,item
record(['nvcc','-std=c++17','-O2','-lineinfo','-arch=sm_75','src/main.cpp','src/sw_cuda.cu','-o','build/sw_cuda'],'final_compile_cuda')
for rep in range(1,6):
 for mode,tile in [('naive',32),('tiled',128),('optimized',128)]:
  used=env.copy();used.update(SW_CUDA_MODE=mode,SW_TILE_SIZE=str(tile))
  if rep==1:used['SW_CUDA_MEMORY_LOG']=str(SESSION/f'memory_cuda_{mode}.json')
  r,item=record(['build/sw_cuda','100000','100000','5'],'final_cuda_benchmark',used)
  m=PAT.fullmatch(r.stdout.strip());assert m and tuple(map(int,m.groups()[:4]))==EXPECTED
  raw.append(dict(version='sw_cuda_'+mode,workers=1,tile_or_block=tile,n=100000,m=100000,id=5,run=rep,seconds=float(m.group(5)),output=r.stdout.strip(),timestamp_utc=item['timestamp_utc']))
 print('FINAL_CUDA',rep,'/ 5 complete',flush=True)
for mode,tile in [('naive',32),('tiled',128),('optimized',128)]:
 vals=[float(r['seconds']) for r in raw if r['version']=='sw_cuda_'+mode];med=statistics.median(vals)
 rows.append(dict(version='sw_cuda_'+mode,workers=1,tile_or_block=tile,n=100000,m=100000,id=5,runs=5,median_seconds=med,gcups=10/med,speedup=base/med,efficiency=base/med))
for name,data in [('benchmark_raw.csv',raw),('benchmark_summary.csv',rows)]:
 with (SESSION/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
# Peak process memory on a long rectangular input, including MPI per-rank RSS.
reference,_=record(['build/sw_sequential','100000','1000','5'],'final_rectangular_reference')
answer=PAT.fullmatch(reference.stdout.strip()).groups()[:4]
launch=['mpiexec','--allow-run-as-root','--use-hwthread-cpus','--bind-to','none','-n','2']
r,_=record(launch+['/usr/bin/time','-v','build/sw_mpi','100000','1000','5',str(s['selected_mpi_block'])],'final_mpi_peak_memory')
assert PAT.fullmatch(r.stdout.strip()).groups()[:4]==answer
(SESSION/'memory_mpi_2_ranks.txt').write_text(r.stdout+r.stderr)
s.update(rows=rows,measured_runs=len(raw),gpu_runs=15,scope='All original-recurrence target-size CPU, MPI and CUDA medians use the final session sequential baseline; five repetitions per configuration. GPU event timing excludes context/allocation/transfers, so speedups compare computation scopes rather than whole-process wall time.')
(SESSION/'summary.json').write_text(json.dumps(s,indent=2))
print('FINAL_ALL_VERSIONS_COMPLETE',json.dumps(s),flush=True)
