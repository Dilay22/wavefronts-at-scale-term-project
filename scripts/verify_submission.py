"""Check saved numerical evidence without repeating expensive alignment runs."""
from pathlib import Path
import csv,json,re,statistics,hashlib,zipfile
import xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent.parent
PAT=re.compile(r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.]+)')
def js(p):return json.loads((R/p).read_text())
def csvread(p):return list(csv.DictReader((R/p).open()))
def check_medians(raw,summary,keys):
 for row in summary:
  values=[float(r['seconds']) for r in raw if all(str(r[k])==str(row[k]) for k in keys)]
  assert len(values)==5,(row,len(values))
  assert abs(statistics.median(values)-float(row['median_seconds']))<1e-9
final=js('logs/final/summary.json');assert final['measured_runs']==50
raw=csvread('logs/final/benchmark_raw.csv');summary=csvread('logs/final/benchmark_summary.csv')
assert len(raw)==50 and len(summary)==10
check_medians(raw,summary,['version','workers','tile_or_block'])
for r in raw:
 m=PAT.fullmatch(r['output']);assert m and tuple(map(int,m.groups()[:4]))==tuple(final['expected'])
for row in summary:
 assert abs(float(row['gcups'])-10/float(row['median_seconds']))<1e-7
 assert abs(float(row['speedup'])-final['baseline_seconds']/float(row['median_seconds']))<1e-7
ext=(R/'logs/extension/LATEST.txt').read_text().strip();s=js(ext+'/summary.json')
assert s['correctness_cases']==618 and s['large_cpu_runs']==5 and s['large_gpu_runs']==15
check_medians(csvread(ext+'/benchmark_raw.csv'),csvread(ext+'/benchmark_summary.csv'),['version','mode','threads','tile'])
check_medians(csvread(ext+'/large_cuda_raw.csv'),csvread(ext+'/large_cuda_summary.csv'),['mode','tile'])
for r in csvread(ext+'/large_cuda_raw.csv'):
 assert tuple(map(int,PAT.fullmatch(r['output']).groups()[:4]))==tuple(s['large_expected'])
cuda=(R/'logs/cuda/LATEST.txt').read_text().strip();cs=js(cuda+'/summary.json')
assert cs['correctness_cases']==306 and all(r['returncode']==0 for r in cs['profiling_large']['runs'])
mpi=(R/'logs/mpi/LATEST.txt').read_text().strip();ms=js(mpi+'/summary.json');assert ms['correctness_cases']==120
for p in R.glob('scripts/*.py'):compile(p.read_text(),str(p),'exec')
report = R / 'report/Dilay_Selim_Final_Report.docx'

if report.is_file():
    with zipfile.ZipFile(report) as z:
        tree = ET.fromstring(z.read('word/document.xml'))
        ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
        assert len(tree.findall('.//m:oMath', ns)) == 7
        assert len(tree.findall('.//m:f', ns)) == 8
        assert len(tree.findall('.//m:rad', ns)) == 1
    print('PASS: Word equation verification.')
else:
    print('SKIP: Word report is submitted separately.')

print('PASS: original and D3 outputs, 50 final runs, all five-run final/D3 medians, throughput, speedups, profiler status and Python syntax.')
