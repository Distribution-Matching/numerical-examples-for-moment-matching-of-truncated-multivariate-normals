"""Append the speedup column to the paper's Tables 5 and 6 (normal and t fits).

Speedup = time of the fastest other method that reaches L < 1e-4, over the
faster of our two starts (lenient 1.05e-4 rule for ours and NEWUOA, as in the
tables). Where our time prints as 0.00 s, a lower bound with 0.005 s is given.
The 2026-11-30 results store times to 0.01 s; rerun the fit scripts with more
digits for precise ratios at n = 2-3.

Usage: python3 experiments/table_speedups.py <paper>/sections/
"""
import re, sys, os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results')+'/'
S=sys.argv[1].rstrip('/')+'/'
def cell(s):
    s=s.strip()
    if s in ('--',''): return None
    t,L=s.split('/'); return float(t),float(L)
def fmt(x):
    return f'${x:.1f}\\times$' if x<9.95 else f'${x:.0f}\\times$'
# ---- normal
closed={}
for line in open(R+'fit_table_closed_2026-11-30.txt'):
    m=re.match(r'^(\d\.\d)\s+([\d.]+)\s+(.*)$',line)
    if m:
        closed[m.group(1)]=[cell(p) for p in re.findall(r'[\d.]+ / [\d.e+-]+|--',m.group(3))]
benchA={}
for line in open(R+'fit_bench_A_2026-11-30.txt'):
    if '&' in line and line[:1].isdigit():
        f=[x.strip() for x in line.rstrip(' \\\n').split('&')]
        benchA[f[0]]=[cell(f[3]),cell(f[4])]
ad={}; on=False
for line in open(R+'tmvtnorm_adapter_2026-11-30.txt'):
    if line.startswith('Cells'): on=True; continue
    if on and '&' in line:
        f=[x.strip() for x in line.split('&')]; ad[f[0]]=[cell(f[1]),cell(f[2])]
def reached(c, ours=False):
    if c is None: return None
    t,L=c
    return t if (L<1e-4 or (ours and L<1.05e-4 and t<59)) else None
sp={}
for rid,(nw,nv,ws) in closed.items():
    n=int(rid[0])
    fd,adc=benchA.get(rid,[None,None]) if n<=4 else [None,None]
    mle,gmm=ad[rid]
    others=[x for x in (reached(fd),reached(adc),reached(nw,True),reached(mle),reached(gmm)) if x is not None]
    ours=[x for x in (reached(nv,True),reached(ws,True)) if x is not None]
    if others and ours:
        o=min(ours)
        sp[rid]=('>',min(others)/0.005) if o==0 else ('',min(others)/o)
    else: sp[rid]=None
    print(rid, 'ours',min(ours) if ours else None,'best other',min(others) if others else None, sp[rid])
p=S+'tab_normal_fit.tex'; t=open(p).read()
out=[]
for line in t.split('\n'):
    m=re.match(r'^(\d\.\d) & ',line)
    if m:
        v=sp[m.group(1)]
        line=line.rstrip()[:-2].rstrip()+' & '+((('$>$' if v[0] else '')+fmt(v[1])) if v else '--')+' \\\\'
    out.append(line)
open(p,'w').write('\n'.join(out))
# ---- t
res={}
for line in open(R+'t_fit_table_2026-11-30.txt'):
    m=re.match(r'^(\d\.\d)\s+([\d.]+)\s+([\d.]+)\s+(.*)$',line)
    if m and 'LaTeX' not in line:
        cells=[tuple(map(float,c.split(' / '))) for c in re.findall(r'[\d.]+ / [\d.e+-]+',m.group(4))]
        res[(m.group(1),str(int(float(m.group(2)))))]=cells
print('--- t')
p=S+'tab_t_fit.tex'; t=open(p).read(); out=[]
for line in t.split('\n'):
    m=re.match(r'^(\d\.\d) & (\d+) & ',line)
    if m:
        cells=res[(m.group(1),m.group(2))]
        assert len(cells)==5,(m.groups(),cells)
        others=[c[0] for c in cells[:3] if c[1]<1e-4]
        ours=[c[0] for c in cells[3:] if c[1]<1e-4]
        v=(min(others)/min(ours)) if others and ours else None
        print(m.groups(),'ours',min(ours) if ours else None,'other',min(others) if others else None,v)
        line=line.rstrip()[:-2].rstrip()+' & '+(fmt(v) if v else '--')+' \\\\'
    out.append(line)
open(p,'w').write('\n'.join(out))
