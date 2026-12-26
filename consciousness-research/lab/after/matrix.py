"""Render every absolute source effect from the raw single-world outputs using one scale."""
from pathlib import Path
import json,sys
import numpy as np
from files import open_log
from score_learning import write

def read(folder,m):
    with open_log(folder/(m+'.confirm.txt')) as f:
        assert json.loads(next(f))['model']==m
        for line in f:
            d=json.loads(line)
            if 'test' in d:
                take=[i for i,r in enumerate(d['test']) if r['kind']=='transfer']
                lesson=d['lesson']
            elif 'rule' in d:
                p=np.array(d['p'])[:,take].reshape(2,2,6,3,2,2)
                t=p[...,0]-p[...,1]
                for source,delta in enumerate(((t[0]-t[1])/2,(t[:,0]-t[:,1])/2)):
                    for to in range(3):
                        v=delta[:,:,to]
                        yield dict(model=m,seed=lesson['seed'],index=lesson['index'],rule=d['rule'],
                            source=source,to=to,signed=v.mean(),absolute=np.abs(v).mean())

def figure(folder,data,candidate):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="500" viewBox="0 0 1000 500" role="img">',
         '<title>How much does changing each record affect each answer?</title>',
         '<desc>Each pair of columns shows first-person and partner record influence on three recipients. In both models the projected rule reduces first-person influence on the partner and increases partner influence on an untaught name.</desc>']
    def rect(x,y,w,h,c,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def text(x,y,s,size=16,weight=400,c='#132b3f',anchor='middle'):
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def color(v):
        a=np.array([238,244,242])
        b=np.array([0,81,83])
        return '#%02x%02x%02x'%tuple(np.round(a+(b-a)*v).astype(int))
    rect(0,0,1000,500,'#ffffff')
    text(28,38,'Whose record changes the answer?',25,700,anchor='start')
    text(28,66,'Each column changes one person’s choices while the other person’s choices stay fixed.',16,400,anchor='start')
    text(28,177,'Asked about',15,700,anchor='start')
    for i,label in enumerate(['First person','Partner','Untaught name']):
        text(28,224+i*68,label,16,500,anchor='start')
    for j,(m,name) in enumerate([('H','Gemma 3 12B'),('R','Qwen3.5-9B')]):
        x0=184+406*j
        text(x0+188,105,name,19,700)
        rect(x0,116,376,1,'#91aeb2')
        for g,(arm,label) in enumerate([('full','Ordinary'),(candidate,'Projected')]):
            x=x0+g*196
            text(x+90,144,label,16,700)
            for k,column in enumerate(['First','Partner']):
                text(x+44+92*k,177,column,14)
                for t in range(3):
                    arr=[r['absolute'] for r in data if (r['model'],r['rule'],r['to'],r['source'])==(m,arm,t,k)]
                    assert len(arr)==36
                    v=np.mean(arr)
                    rect(x+92*k,188+t*68,88,64,color(v),4)
                    text(x+44+92*k,227+t*68,f'{v:.3f}',18,700,'#fff' if v>=.55 else '#082835')
    text(28,425,'Mean absolute influence',15,600,anchor='start')
    text(252,425,'0',14)
    for j in range(100):rect(268+j*2,413,2,14,color(j/99))
    text(483,425,'1',14)
    text(28,456,'Each cell averages half the absolute change in P(left) − P(right) across 36 held lessons.',15,anchor='start')
    text(28,480,'Visible menus, one supervised update. Neutral KL targets were 0.001 on Gemma and 0.010 on Qwen.',15,anchor='start')
    svg.append('</svg>')
    (folder/'influence.svg').write_text('\n'.join(svg)+'\n')

if __name__=='__main__':
    folder,lock=map(Path,sys.argv[1:])
    rows=[r for m in 'HR' for r in read(folder,m)]
    write(rows,folder/'matrix.csv')
    figure(folder,rows,json.loads(lock.read_text())['candidate'])
