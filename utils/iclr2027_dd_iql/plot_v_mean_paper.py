"""Render cached W&B curves. Requires CairoSVG and Times New Roman."""
from pathlib import Path
import csv
import math
import cairosvg

ROOT = Path(__file__).resolve().parents[2] / 'plots/iclr2027/wandb_v_mean_plots'
def scale(v):
    a = abs(v)/1000
    return math.copysign(a*10/3 if a<=1 else 10/3+math.log10(a),v)

def render(env):
    root=ROOT/env
    groups={}
    with (root/f'{env}_v_mean_mean_std_symlog.csv').open() as f:
        for r in csv.DictReader(f):
            assert int(r['count'])==4
            groups.setdefault(r['group'],[]).append(tuple(float(r[k]) for k in ('step','mean','std')))
    limits=[scale(m+sign*s) for data in groups.values() for _,m,s in data for sign in (-1,1)]
    low,high=min(0,min(limits)),max(0,max(limits))
    pad=.06*(high-low)
    low,high=low-pad,high+pad
    if low > -3.4 and high < 3.4:
        ticks=[(v,str(v).replace('-', '−')) for v in range(-1000,1001,100)
               if low+.05 < scale(v) < high-.05]
    else:
        ticks=[(0,'0')]
        for sign in (-1,1):
            for exponent in range(3,18):
                v=sign*10**exponent
                if low+.1 < scale(v) < high-.1:
                    ticks.append((v,exponent))
    ticks.sort()
    if len(ticks)>10:
        ticks=[t for t in ticks if t[0]==0 or t[1]%2==1]
    def X(t):return 36+189*t/1e6
    def Y(v):return 34+109*(high-scale(v))/(high-low)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="230.679pt" height="168.052pt" viewBox="0 0 230.679 168.052">',
         '<rect width="100%" height="100%" fill="white"/>']
    def label(x,y,s,size=8,anchor='middle',extra=''):
        svg.append(f'<text x="{x}" y="{y}" font-family="Times New Roman" font-size="{size}" text-anchor="{anchor}" {extra}>{s}</text>')
    def line(x,y,u,v,color='black',width=.6,dash=''):
        svg.append(f'<path d="M{x},{y} L{u},{v}" fill="none" stroke="{color}" stroke-width="{width}" {dash}/>')
    line(36,34,36,143)
    line(36,143,225,143)
    for j in range(6):
        x=X(j*200000)
        line(x,143,x,146)
        label(x,154,f'{j/5:.1f}')
    label(130,165,'Training steps (millions)',9)
    label(10,89,'V',10,extra='font-style="italic" transform="rotate(-90 10 89)"')
    for value,k in ticks:
        y=Y(value)
        line(33,y,36,y)
        if isinstance(k,int):
            label(27.5,y+2.6,('−' if value<0 else '')+'10',8,'end')
            label(27.6,y-1,str(k),5.8,'start')
        else:
            label(31,y+2.6,k,8,'end')
    line(36,Y(0),225,Y(0),'#a6afb5',.45)
    for i,group in enumerate(sorted(groups,key=lambda k:(float(k.split('-')[-1]),k.startswith('DD')))):
        alg,gamma=group.split('-gamma-')
        pw=alg=='DD-IQL'
        color=['#587385','#2460c8','#b18362','#00867c'][i]
        dash='stroke-dasharray="4 2"' if i>=2 else ''
        width=1.65 if pw else 1.15
        data=sorted(groups[group])
        def points(seq,sign):
            return ' '.join(f'{X(t):.4f},{Y(m+sign*s):.4f}' for t,m,s in seq)
        svg.append(f'<polygon points="{points(data,1)} {points(reversed(data),-1)}" fill="{color}" fill-opacity="0.14"/>')
        svg.append(f'<polyline points="{points(data,0)}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" {dash}/>')
        def mark(x,y):
            if pw:svg.append(f'<path d="M{x},{y-2.5} l2.5,2.5 -2.5,2.5 -2.5,-2.5 Z" fill="{color}"/>')
            else:svg.append(f'<circle cx="{x}" cy="{y}" r="2" fill="{color}"/>')
        for t,m,_ in data[70::160]:mark(X(t),Y(m))
        x,y=31+(i%2)*99,8+(i//2)*12
        line(x,y,x+15,y,color,width,dash)
        mark(x+7.5,y)
        label(x+19,y+2.7,('PW-IQL' if pw else 'IQL')+f' (γ = {gamma})',8,'start')
    out=root/f'{env}_v_mean_pw_iql'
    out.with_suffix('.svg').write_text('\n'.join(svg+['</svg>']))
    cairosvg.svg2pdf(url=str(out.with_suffix('.svg')),write_to=str(out.with_suffix('.pdf')))
if __name__=='__main__':
    for path in sorted(ROOT.glob('*/*_v_mean_mean_std_symlog.csv')):
        render(path.parent.name)
