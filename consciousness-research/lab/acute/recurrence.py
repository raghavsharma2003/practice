"""Breadth-first paired replay with only the last visible prefix as feedback."""
from pathlib import Path
import sys,json,time
import torch
from relay import plan,tokenize,slabs,greedy,controls,load,tokenizer
from recurrence_graph import MERGED,UNKNOWN

def roster(m,seed,limit):
    assert limit in (1,8)
    cfg,rows=plan(m,seed)
    dev=m in 'gq'
    source={'g':'H','q':'R'}.get(m,m)
    own=[v for v in rows if v['source']==source and v['arm'] in ['C','F']]
    assert [r['arm'] for r in own]==['C','F']*(len(own)//2)
    cells=[]
    for c,f in zip(own[::2],own[1::2],strict=True):
        assert {**c,'reply':f['reply'],'arm':'F'}==f
        cells.append(dict(origin=c['index'],topic=c['topic'],start=c['start'],
                          bank=c['bank'][:3],pair=[c['reply'],f['reply']]))
    assert len(cells)==(1 if dev else (79 if m=='H' else 89))
    cfg.update(memory=limit,cap=2 if dev else 40,length=4 if dev else 24)
    del cfg['hops']
    return cfg,cells

class Graph:
    def __init__(self,origin,cap):
        self.origin=origin
        self.cap=cap
        self.nodes=[]
        self.ids={}
        self.begin=None
        self.edges={}
        self.answers={}
        self.truncated={}
        self.pending=[-1]
    def intern(self,k,pair):
        if pair[0]==pair[1]:return MERGED
        key=k,*pair
        if key in self.ids:return self.ids[key]
        if len(self.nodes)==self.cap:return UNKNOWN
        j=len(self.nodes)
        self.ids[key]=j
        self.nodes.append(key)
        self.pending.append(j)
        return j
    def requests(self):
        old,self.pending=self.pending,[]
        r=self.origin
        for u in old:
            if u<0:
                prev=r['start']
                pair=r['pair']
                which=[0]
            else:
                last,*pair=self.nodes[u]
                prev=r['bank'][last]
                which=[k for k in range(3) if k!=last]
            for k in which:yield u,k,prev,r['bank'][k],pair
    def bind(self,u,k,full,pair):
        j=self.intern(k,pair)
        if u<0:
            assert self.begin is None and k==0
            self.begin=j
            self.initial=(full,pair)
        else:
            assert (u,k) not in self.edges and self.nodes[u][0]!=k
            self.edges[u,k]=j
            self.answers[u,k]=full

def explore(t,s,cells,evaluate):
    m=s['model']
    stop=controls(t)
    size=len(t)
    def visible(ids):
        n=next((k for k,i in enumerate(ids) if i in stop),len(ids))
        return t.decode(ids[:n],clean_up_tokenization_spaces=False)
    graphs=[Graph(r,s['cap']) for r in cells]
    seen={}
    for level in range(s['cap']+1):
        work=[(g,*e) for g in graphs for e in g.requests()]
        if not work:break
        rows,previous=[],[]
        for _,u,k,prev,q,pair in work:
            for name,v in zip(('C','F'),pair,strict=True):
                rows.append(dict(arm=name,bank=[prev,q]))
                previous.append(v)
        x=tokenize(t,m,rows,1,previous,s)
        y=evaluate(level,x)
        for a,b in zip(x,y,strict=True):
            assert seen.setdefault(tuple(a),b)==b
            assert len(b)==s['length'] and all(type(i)==int and 0<=i<size for i in b)
        for (g,u,k,*_),a,b in zip(work,y[::2],y[1::2],strict=True):
            if u>=0:g.truncated[u,k]=[stop.isdisjoint(seq) for seq in (a,b)]
            g.bind(u,k,[visible(a),visible(b)],[visible(v[:s['memory']]) for v in [a,b]])
    for g in graphs:
        assert g.begin is not None and not g.pending and len(g.edges)==len(g.nodes)*2
        # If the reversed ordered pair is also reachable, the same question
        # must exchange the next two answers, even before checking votes.
        for i,(k,c,f) in enumerate(g.nodes):
            reverse=g.ids.get((k,f,c))
            if reverse is None:continue
            for j in range(3):
                if j!=k:assert g.answers[i,j]==g.answers[reverse,j][::-1]
    return graphs,seen

@torch.inference_mode()
def collect(m,seed,limit,folder,reverse):
    dev='cpu' if m in 'gq' else 'cuda'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg,cells=roster(m,seed,limit)
    t=tokenizer(m,1)
    model=load(m,1,dev)
    begin=time.monotonic()
    with (folder/(m+'.recurrence.txt')).open('x') as f:
        def emit(r):print(json.dumps(r,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=cfg,cells=cells))
        def evaluate(level,x):
            seq=x[::-1] if reverse else x
            y=[]
            for sl in slabs(len(seq),cfg['batch']):
                y.extend(greedy(model,t,cfg,seq[sl],dev))
            if reverse:y.reverse()
            emit(dict(level=level,ids=x,generated=y))
            print('level',level,'calls',len(y),'elapsed',round(time.monotonic()-begin,2),flush=True)
            return y
        graph,seen=explore(t,cfg,cells,evaluate)
        emit(dict(complete=True,unique=len(seen)))

if __name__=='__main__':
    m,seed,limit=sys.argv[1:4]
    collect(m,int(seed),int(limit),Path(sys.argv[4]),len(sys.argv)>5)
