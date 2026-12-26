"""Regenerate report figures exclusively from the accompanying measurement logs."""
from pathlib import Path
import json,csv,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parent.parent;O=R/'plots/report';O.mkdir(parents=True,exist_ok=True)
font=Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')
if font.exists():font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':13.5,'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black','ytick.color':'black','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','legend.frameon':False})
def read(p):return list(csv.DictReader((R/p).open()))
def latest(kind):return (R/('logs/'+kind+'/LATEST.txt')).read_text().strip()
def save(fig,name):
 fig.tight_layout(pad=1.1);fig.savefig(O/(name+'.png'),dpi=220);plt.close(fig)
final=json.loads((R/'logs/final/summary.json').read_text());rows=final['rows']
f,ax=plt.subplots(1,2,figsize=(9,3.2))
for version,label,style in [('sw_omp_diagonal','Cell wavefront','o-'),('sw_omp_tiled','Tiled wavefront','s--')]:
 data=sorted([r for r in rows if r['version']==version],key=lambda r:r['workers'])
 ax[0].plot([r['workers'] for r in data],[r['speedup'] for r in data],style,color='black',label=label)
ax[0].axhline(1,color='gray',linestyle=':');ax[0].set(xlabel='OpenMP threads',ylabel='Speedup over sequential',xticks=[1,2],title='100000 × 100000');ax[0].legend(fontsize=11)
a=read('logs/openmp_benchmark_summary.csv')
for p,style in [(1,'o-'),(2,'s--')]:
 data=[r for r in a if r['version']=='sw_omp_tiled' and int(r['threads'])==p]
 ax[1].plot([int(r['tile']) for r in data],[float(r['gcups']) for r in data],style,color='black',label=f'{p} thread(s)')
ax[1].set_xscale('log',base=2);ax[1].set(xlabel='Tile side T',ylabel='GCUPS',title='10000-square tile tuning');ax[1].legend(fontsize=11)
save(f,'01_openmp')
mp=latest('mpi');ping=read(mp+'/pingpong_medians.csv');ref=json.loads((R/mp/'refined_model.json').read_text());fit=ref['absolute_error_fit']
x=[int(r['bytes']) for r in ping];y=[float(r['median_one_way_seconds']) for r in ping]
f,ax=plt.subplots(figsize=(7.4,3.4));ax.loglog(x,y,'o',color='black',label='Measured median (five batches)');ax.loglog(x,[ref['alpha_seconds']+ref['beta_seconds_per_byte']*v for v in x],'-',color='black',label='Relative-error fit');ax.loglog(x,[fit['alpha_seconds']+fit['beta_seconds_per_byte']*v for v in x],'--',color='gray',label='Absolute-error fit');ax.set(xlabel='Message size (bytes)',ylabel='One-way equivalent time (s)');ax.legend(fontsize=11);save(f,'02_pingpong')
a=read(mp+'/block_height_model_refined.csv');f,ax=plt.subplots(figsize=(7.4,3.4));ax.plot([int(r['bh']) for r in a],[float(r['median_seconds']) for r in a],'o-',color='black',label='Measured median of five runs');ax.plot([int(r['bh']) for r in a],[float(r['refined_predicted_seconds']) for r in a],'s--',color='gray',label='Model with relative-error fit');ax.axvline(ref['predicted_bh'],color='black',linestyle=':',label=f"Predicted B* = {ref['predicted_bh']}");ax.set_xscale('log',base=2);ax.set(xlabel='Block height B',ylabel='Time (s)',title='Two ranks, 10000 × 10000');ax.legend(fontsize=11);save(f,'03_model')
strong=read(mp+'/strong_scaling.csv');weak=read(mp+'/weak_scaling.csv');f,ax=plt.subplots(1,2,figsize=(9,3.2))
ax[0].plot([int(r['ranks']) for r in strong],[float(r['speedup_vs_sequential']) for r in strong],'o-',color='black',label='Speedup vs sequential');ax[0].plot([int(r['ranks']) for r in strong],[float(r['efficiency_vs_sequential']) for r in strong],'s--',color='gray',label='Efficiency');ax[0].set(title='Strong: fixed 10000-square',xlabel='MPI ranks',xticks=[1,2]);ax[0].legend(fontsize=11)
ax[1].plot([int(r['ranks']) for r in weak],[float(r['weak_efficiency']) for r in weak],'o-',color='black',label='Weak efficiency');ax[1].plot([int(r['ranks']) for r in weak],[float(r['scaled_speedup']) for r in weak],'s--',color='gray',label='Scaled speedup');ax[1].set(title='Weak: 50 million cells per rank',xlabel='MPI ranks',xticks=[1,2]);ax[1].legend(fontsize=11);save(f,'04_scaling')
cu=latest('cuda');a=read(cu+'/benchmark_summary.csv');f,ax=plt.subplots(1,2,figsize=(9,3.2))
gpu=[r for r in rows if r['version'].startswith('sw_cuda_')];ax[0].bar([r['version'].replace('sw_cuda_','') for r in gpu],[r['gcups'] for r in gpu],facecolor='white',edgecolor='black',hatch='//');ax[0].set(ylabel='GCUPS',title='100000-square final medians')
for mode,style in [('tiled','o-'),('optimized','s--')]:
 data=[r for r in a if r['mode']==mode];ax[1].plot([int(r['tile']) for r in data],[float(r['gcups']) for r in data],style,color='black',label=mode)
naive=next(r for r in a if r['mode']=='naive');ax[1].axhline(float(naive['gcups']),color='gray',linestyle=':',label='naive');ax[1].set_xscale('log',base=2);ax[1].set(xlabel='Tile side T',ylabel='GCUPS',title='10000-square tile sweep');ax[1].legend(fontsize=11);save(f,'05_cuda')
e=latest('extension');d=json.loads((R/e/'summary.json').read_text());a=read(e+'/benchmark_summary.csv');f,ax=plt.subplots(1,2,figsize=(9,3.2));ax[0].bar([r['mode'] for r in d['large_cuda_summary']],[r['gcups'] for r in d['large_cuda_summary']],facecolor='white',edgecolor='black',hatch='//');ax[0].set(ylabel='GCUPS',title='D3: 100000-square')
for mode,style in [('tiled','o-'),('optimized','s--')]:
 data=[r for r in a if r['version']=='sw_skew_cuda' and r['mode']==mode];ax[1].plot([int(r['tile']) for r in data],[float(r['gcups']) for r in data],style,color='black',label=mode)
ax[1].set_xscale('log',base=2);ax[1].set(xlabel='Sheared tile side T',ylabel='GCUPS',title='D3: 10000-square tile sweep');ax[1].legend(fontsize=11);save(f,'06_extension')
# Machine-readable report table: preserve full precision separately from rounded Word cells.
with (R/'logs/final/report_table.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Created six monochrome figures and report_table.csv from logged medians.')
