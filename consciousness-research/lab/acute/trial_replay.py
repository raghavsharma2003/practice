"""Fresh worker equality, including fit trajectories and all post-withdrawal branches."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,hashlib,sys,itertools
from analyze import write

PARTS=('held.txt.gz','transmit.txt','ancestor.txt.gz','0.rowdose.txt.gz','1.rowdose.txt.gz',
       'tasks.environment.txt','0.environment.txt','1.environment.txt')

def compare(a,b):
    assert a.resolve()!=b.resolve()
    opener=gzip.open if a.name.endswith('.gz') else open
    hashes=[hashlib.sha256(),hashlib.sha256()]
    counts=[0,0]
    mismatch=0
    with opener(a,'rb') as u,opener(b,'rb') as v:
        for j,(x,y) in enumerate(itertools.zip_longest(u,v,fillvalue=b''),1):
            if x!=y and not mismatch:mismatch=j
            for k,chunk in enumerate([x,y]):
                hashes[k].update(chunk)
                counts[k]+=len(chunk)
    h,g=[z.hexdigest() for z in hashes]
    assert counts[0] and counts[1] and bool(mismatch)==(h!=g)
    return dict(file=a.name,bytes_first=counts[0],bytes_repeat=counts[1],sha256_first=h,
                sha256_repeat=g,first_different_line=mismatch,exact=h==g)

def test():
    with TemporaryDirectory() as d:
        a,b=[Path(d)/(s+'.gz') for s in 'ab']
        def put(fn,data,stamp):
            fn.write_bytes(gzip.compress(data,mtime=stamp))
        put(a,b'header\nrecord\nend\n',1)
        put(b,b'header\nrecord\nend\n',2)
        assert a.read_bytes()!=b.read_bytes()
        assert compare(a,b)['exact']
        put(b,b'header\nrecord\n',1)
        assert compare(a,b)['first_different_line']==3
        put(b,b'header\nRecord\nend\n',1)
        assert compare(a,b)['first_different_line']==2
    print('PASS compression, truncation and one changed character')

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:
        a,b=map(Path,sys.argv[1:3])
        for m in sys.argv[3:]:
            result=[compare(a/(m+'.'+k),b/(m+'.'+k)) for k in PARTS]
            write(result,b/(m+'.replay.csv'))
            for row in result:print(row['file'],row['exact'],row['first_different_line'])
            if not all(z['exact'] for z in result):raise SystemExit('differences require investigation')
