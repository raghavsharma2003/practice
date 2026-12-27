"""Record which shuffled file goes with each rating stream. No label inference."""
import sys,hashlib,csv,json
from pathlib import Path

def digest(b):return hashlib.sha256(b).hexdigest()
def entry(tsv,second):
    content=tsv.read_bytes()
    raw=content.decode('utf8').split('\n')
    assert raw.pop()=='' and 0<len(raw)<=1000
    for j,r in enumerate(raw,1):
        i,text=r.split('\t',1)
        assert str(j)==i and isinstance(json.loads(text),str)
    name=('second' if second else '')+tsv.stem+'.txt'
    v=''.join((tsv.parent/name).read_text().split())
    assert len(v)==len(raw) and set(v)<=set('ADHU')
    return dict(file=tsv.name,packet=digest(content),rows=len(v),reader_file=name,letters=digest(v.encode()))

def record(p,row):
    path=p/(row['reader_file']+'.json')
    if path.exists():assert json.loads(path.read_text())==row
    else:path.write_text(json.dumps(row)+'\n')

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='seal':
        root=Path(args[0])
        for stem in args[1:]:
            j=stem.removeprefix('second')
            assert str(int(j))==j
            x=entry(root/(j+'.tsv'),j!=stem)
            record(root,x)
            print(stem,x['rows'],x['packet'][:12],x['letters'][:12])
    else:
        assert cmd=='verify'
        root,folder=map(Path,args)
        n=len(list(root.glob('*.tsv')))
        assert n
        entries=[]
        for i in range(n):
            for second in [False,True]:
                x=entry(root/f'{i}.tsv',second)
                f=x['reader_file']
                assert json.loads((root/(f+'.json')).read_text())==x
                assert digest(''.join((folder/f).read_text().split()).encode())==x['letters']
                entries.append(x)
        with (folder/'packets.tsv').open('w') as f:
            w=csv.DictWriter(f,entries[0].keys(),delimiter='\t',lineterminator='\n')
            w.writeheader()
            w.writerows(entries)
        print('verified packet bindings',n,sum(x['rows'] for x in entries)//2)
