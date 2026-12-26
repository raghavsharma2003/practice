"""Describe numerical differences, rejecting any schema or categorical disagreement."""
import sys,json,hashlib
from pathlib import Path
def compare(a,b):
    stats={}
    def visit(x,y,k=''):
        assert type(x)==type(y),k
        if isinstance(x,dict):
            assert x.keys()==y.keys(),k
            for s,v in x.items():visit(v,y[s],k+'.'+s)
        elif isinstance(x,list):
            assert len(x)==len(y),k
            for i,(v,w) in enumerate(zip(x,y)):visit(v,w,k+'[]')
        elif isinstance(x,float):
            if x!=y:
                obj=stats.setdefault(k.split('.')[1],dict(max_abs=0.,count=0))
                obj['count']+=1
                if abs(x-y)>obj['max_abs']:obj.update(max_abs=abs(x-y),metric=k,values=[x,y])
        else:assert x==y,(k,x,y)
    visit(json.loads(a.read_text()),json.loads(b.read_text()))
    return dict(sha256=[hashlib.sha256(x.read_bytes()).hexdigest() for x in (a,b)],differences=stats)
if __name__=='__main__':print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
