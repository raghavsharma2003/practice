"""Clean rerun comparison, including unaggregated probabilities and ranks."""
import gzip,hashlib,json,sys
from pathlib import Path

def digest(f):
    with gzip.open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def compare(a,b,m):
    paths=[p/(m+'.held.txt.gz') for p in [a,b]]
    sha=[digest(f) for f in paths]
    print(m,*sha,'byte identical',sha[0]==sha[1])
    if sha[0]==sha[1]:return True
    mismatches=[]
    with gzip.open(paths[0],'rt') as x,gzip.open(paths[1],'rt') as y:
        for n,(i,j) in enumerate(zip(x,y,strict=True)):
            if i==j:continue
            u,v=json.loads(i),json.loads(j)
            mismatches.append((n,u.get('stage'),[k for k in u if u[k]!=v[k]]))
    print('Mismatch lines',len(mismatches),mismatches[:10])
    return False
if __name__=='__main__':
    if not all([compare(Path(sys.argv[1]),Path(sys.argv[2]),m) for m in sys.argv[3:] or ['H','R']]):
        sys.exit(1)
