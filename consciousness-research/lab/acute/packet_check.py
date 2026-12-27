"""Bind each masked transfer packet to its two rating sequences and recheck their original order."""
import sys,hashlib,csv
from tempfile import TemporaryDirectory
from pathlib import Path
from story_tables import load,labels,write
from cross_token import main as cross

def checksum(b):return hashlib.sha256(b).hexdigest()

def normalize(path,n):
    b=b''.join(path.read_bytes().split())
    assert n==len(b) and set(b)<=set(b'ADHU')
    return b

def packet(m,original=None):
    folder=Path('review/transfer')/m
    _,a,_,_,_=load(m,Path('outputs/transfer'))
    with TemporaryDirectory() as path:
        for phase in ['screen','comparison','cross']:
            p=Path(path)/phase
            if phase=='cross':cross(m,p)
            else:labels(a,folder,m,phase,p)
            files=sorted(p.glob('*.tsv'))
            assert files
            assert {x.name for x in (folder/phase).glob('*.txt')}=={
                f'{s}{x.stem}.txt' for x in files for s in ('','second')}
            for x in files:
                payload=x.read_bytes()
                n=len(payload.split(b'\n'))-1
                table=dict(stage=phase,packet=x.name,n=n,sha=checksum(payload))
                if original:
                    src=original/(phase+m)
                    assert payload==(src/x.name).read_bytes()
                for prefix,tag in [('','first'),('second','second')]:
                    y=prefix+x.stem+'.txt'
                    vote=normalize(folder/phase/y,n)
                    if original:assert vote==normalize(src/y,n)
                    table[tag]=checksum(vote)
                    table[tag+'_bound']=checksum(payload+b'\x00'+vote)
                yield table

if __name__=='__main__':
    m=sys.argv[1]
    path=Path('review/transfer')/m/'packets.csv'
    if len(sys.argv)==3:
        assert not path.exists()
        write(list(packet(m,Path(sys.argv[2]))),path)
    else:
        with path.open() as f:
            for a,b in zip(packet(m),csv.DictReader(f),strict=True):
                assert {k:str(v) for k,v in a.items()}==b
    print('PASS',m)
