from pathlib import Path
import os,sys,json,math,re,statistics,subprocess
import numpy as np
import pandas as pd
from scipy.optimize import nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent.parent
os.chdir(root)
latest=root/(root/'logs/mpi/LATEST.txt').read_text().strip()
df=pd.read_csv(latest/'pingpong_medians.csv')
y=df.median_one_way_seconds.to_numpy(); sizes=df['bytes'].to_numpy()
x=np.column_stack([np.ones(len(y)),sizes/1e6])
coefs,_=nnls(x/y[:,None],np.ones(len(y)))
a=float(coefs[0]);b=float(coefs[1]/1e6)
original=json.loads((latest/'model.json').read_text())
n,m,p=original['N'],original['M'],original['P']
tc=original['tc_seconds_per_cell']
bh=max(1,min(n,round(math.sqrt(n*(a+4*b)/((p-1)*(m/p*tc+4*b))))))
pattern=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')
sweep=pd.read_csv(latest/'block_height_model.csv')
if bh not in sweep.bh.values:
    samples=[]
    expected=tuple(map(int,pattern.fullmatch(pd.read_csv(latest/'benchmark_raw.csv').iloc[0]['output']).groups()[:4]))
    for rep in range(1,6):
        command=['mpiexec','--allow-run-as-root','--use-hwthread-cpus','--bind-to','none','-n',str(p),'build/sw_mpi',str(n),str(m),'5',str(bh)]
        r=subprocess.run(command,capture_output=True,text=True,check=True)
        match=pattern.fullmatch(r.stdout.strip());assert match,r.stdout
        answer=tuple(map(int,match.groups()[:4]))
        if expected is None: expected=answer
        assert answer==expected
        record=dict(run=rep,command=command,stdout=r.stdout,stderr=r.stderr,seconds=float(match.group(5)))
        samples.append(record['seconds'])
        with (latest/'refined_model_runs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    sweep=pd.concat([sweep,pd.DataFrame([dict(bh=bh,ranks=p,n=n,m=m,id=5,runs=5,median_seconds=statistics.median(samples),predicted_seconds=0)])],ignore_index=True)
sweep=sweep.sort_values('bh')
sweep['refined_predicted_seconds']=[(math.ceil(n/int(h))+p-1)*(int(h)*math.ceil(m/p)*tc+a+4*b*(int(h)+1)) for h in sweep.bh]
sweep.to_csv(latest/'block_height_model_refined.csv',index=False)
info=dict(alpha_seconds=a,beta_seconds_per_byte=b,observed_tiny_message_latency_seconds=float(np.median(y[sizes<=64])),predicted_bh=bh,method='Nonnegative least squares minimizing squared relative residuals over the same 25 ping-pong medians. Chosen to preserve small-message latency; no alignment timing is used to fit these constants.',absolute_error_fit=json.loads((latest/'pingpong_fit.json').read_text()),limitations='The earlier absolute-error fit is dominated by large messages and hits alpha=0; this is not zero physical latency. Both fits are retained. One core/two hardware threads, message protocol changes, blocking sends and unmodeled CPU contention prevent an exact pipeline model.')
(latest/'refined_model.json').write_text(json.dumps(info,indent=2))
fig,ax=plt.subplots(figsize=(6.4,4.2));ax.loglog(sizes,y,'o',label='Measured medians');ax.loglog(sizes,a+b*sizes,'-',label='Relative-error fit');old=info['absolute_error_fit'];ax.loglog(sizes,old['alpha_seconds']+old['beta_seconds_per_byte']*sizes,'--',label='Original absolute-error fit');ax.set(xlabel='Message bytes',ylabel='One-way equivalent seconds',title='Communication fit sensitivity');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/'plots/mpi_pingpong_fit_comparison.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.4,4.2));ax.plot(sweep.bh,sweep.median_seconds,'o-',label='Measured median of five runs');ax.plot(sweep.bh,sweep.refined_predicted_seconds,'s--',label='Model with relative-error communication fit');ax.axvline(bh,color='gray',linestyle=':',label=f'Predicted B*={bh}');ax.set_xscale('log',base=2);ax.set(xlabel='Block height B',ylabel='Seconds',title='MPI pipeline: model sensitivity');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/'plots/mpi_block_height_model_refined.png',dpi=180);plt.close(fig)
print('REFINED_MODEL_COMPLETE',json.dumps(info))
print(sweep[['bh','median_seconds','refined_predicted_seconds']].to_string(index=False))
