"""Did changing the independent Gaussian streams affect untouched arms?"""
from pathlib import Path
import sys,json

def compare(initial,corrected):
    for m in 'gqGQ':
        a,b=[json.loads((Path(d)/(m+'.reversal.json')).read_text()) for d in (initial,corrected)]
        assert a['complete'] and b['complete']
        assert a['seed']==b['seed'] and a['lines']==b['lines'][:12] and a['rows']==b['rows']
        def stay(k):
            return all(v==b['arms'][k][f] for f,v in a['arms'][k].items())
        keys=[k for k in a['arms'] if not k.startswith('noise')]
        assert all(stay(k) for k in keys)
        noise=[k for k in a['arms'] if k.startswith('noise')]
        assert all(not stay(k) for k in noise)
        print(m,len(keys),'non-Gaussian arms identical, D before and after noise fix')
        for k in noise:print(k,*[round(z['arms'][k]['stats']['p']['irrelevant'],6) for z in (a,b)])
if __name__=='__main__':compare(*sys.argv[1:])
