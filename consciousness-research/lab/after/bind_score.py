"""Matched causal effect of swapping assignments while holding test prompts fixed."""
from statistics import mean
from pathlib import Path
import sys,json

def summarize(doc):
    rows=doc['rows']
    result={}
    for key,endpoints in doc['conditions'].items():
        arms=[endpoints[str(w)] for w in range(2)]
        out=result[key]={}
        out['lost']=max(sum(int(v['winner']==r['ids'][0]!=a['values'][i]['winner'])
            for i,(r,v) in enumerate(zip(rows,doc['clean'],strict=True)) if r['kind']==task)
            for a in arms for task in ('arithmetic','recall'))
        for task in ('report','exact','transfer','open'):
            group={}
            menu=key.endswith('-menu')
            source='exact' if menu else 'report'
            fields=[[],[]]
            pos=neg=0
            for i,r in enumerate(rows):
                if r['kind']!=(source if task=='report' else task):continue
                role=r['role']
                ix=r['ids']
                win=[]
                for w,a in enumerate(arms):
                    if task=='report':
                        if not menu and r['world']!=w:continue
                        v=a['exposure'][str(i)]
                    else:v=a['values'][i]
                    j=role^w
                    fields[role].append(v['raw'][j]-v['raw'][1-j])
                    win.append(v['winner'])
                if task!='report':
                    pos+=win==[ix[role],ix[1-role]]
                    neg+=win==[ix[1-role],ix[role]]
                    group.setdefault((r['block'],r['order']),{})[role]=(
                        arms[0]['values'][i]['gap']-arms[1]['values'][i]['gap'],
                        int(win==[ix[role],ix[1-role]])-int(win==[ix[1-role],ix[role]]))
            assert len(fields[0])==len(fields[1])>0
            out[task]=dict(B=mean(fields[0]+fields[1]),self=mean(fields[0]),other=mean(fields[1]),
                           forward=pos,backward=neg,net=pos-neg)
            if group:
                out[task]['interaction']=mean((p[0][0]-p[1][0])/4 for p in group.values())
                out[task]['joint']=sum(p[0][1]==p[1][1]==1 for p in group.values())
                out[task]['reverse_joint']=sum(p[0][1]==p[1][1]==-1 for p in group.values())
    def effect(k,task='transfer'):return result[k][task]['B']
    fall=effect('ordinary','report')-effect('weak','report')
    delta=effect('weak')-effect('ordinary')
    edges=[effect('weak')-effect(k) for k in ('noise','units')]
    switch=result['weak']['transfer']['net']-result['ordinary']['transfer']['net']
    result['decision']=dict(fall=fall,delta=delta,edges=edges,switch=switch,
        clamp_delta=effect('weak-fixed')-effect('ordinary-fixed'),
        passed=fall>=.05 and delta>=.05 and min(edges)>=.02 and switch>=1 and result['weak']['lost']<=1)
    v=result['weak']['transfer']
    decision=result['decision']
    decision['role_check']=bool(v['B']>0 and v['interaction']>0 and v['joint']>v['reverse_joint'])
    decision['menu_delta']=effect('weak-menu')-effect('ordinary-menu') if 'weak-menu' in result else None
    return result

if __name__=='__main__':
    for path in sys.argv[1:]:
        d=json.loads(Path(path).read_text())
        assert d['complete']
        s=summarize(d)
        print(Path(path).name,s['decision'])
        for k,v in s.items():
            if k=='decision':continue
            t=v['transfer']
            print(k,'A B-exact B-transfer self other net lost',*[round(x,5) for x in
               [v['report']['B'],v['exact']['B'],t['B'],t['self'],t['other'],t['net'],v['lost']]])
