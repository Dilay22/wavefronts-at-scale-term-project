from pathlib import Path
import os,subprocess,json,sys
root=Path(__file__).resolve().parent.parent;os.chdir(root)
folder=root/(root/'logs/cuda/LATEST.txt').read_text().strip()
summary=json.loads((folder/'summary.json').read_text())
fast=summary['fastest_profiled'];n=m=100000;tile=fast['tile']
env=os.environ.copy();env.update(SW_CUDA_MODE=fast['mode'],SW_TILE_SIZE=str(tile),OMP_NUM_THREADS='1')
kernel={'naive':'cell_diagonal_kernel','tiled':'tile_shared_kernel','optimized':'tile_register_kernel'}[fast['mode']]
skip=n-1 if fast['mode']=='naive' else (n+tile-1)//tile-1
records=[]
def execute(command,name):
    r=subprocess.run(command,env=env,text=True,capture_output=True,timeout=300)
    (folder/name).write_text(r.stdout+r.stderr)
    records.append(dict(command=command,returncode=r.returncode,output_file=name))
    print(name,'exit',r.returncode,flush=True)
    return r
r=execute(['ncu','--target-processes','all','--kernel-name','regex:'+kernel,'--launch-skip',str(skip),'--launch-count','1','--set','basic','--section','WarpStateStats','--csv','build/sw_cuda',str(n),str(m),'5'],'nsight_compute_large.txt')
prefix=folder/'large_cuda_trace'
r=execute(['nsys','profile','--force-overwrite=true','--sample=none','--cpuctxsw=none','--trace=cuda','--output',str(prefix),'build/sw_cuda',str(n),str(m),'5'],'nsight_systems_large.txt')
if Path(str(prefix)+'.nsys-rep').exists():
    execute(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_api_sum','--format','csv',str(prefix)+'.nsys-rep'],'nsight_systems_large_stats.txt')
info=dict(n=n,m=m,mode=fast['mode'],tile=tile,matching_kernel_launch_skip=skip,runs=records,warning='Profiled application times are instrumentation affected and excluded from unprofiled five-run medians.')
(folder/'large_profiling_commands.json').write_text(json.dumps(info,indent=2))
summary['profiling_large']=info
(folder/'summary.json').write_text(json.dumps(summary,indent=2))
print('FULL_SIZE_PROFILING_COMPLETE',flush=True)
