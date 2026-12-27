"""Integrity only. No outcomes or decisions until both halves are complete."""
from pathlib import Path
import sys
from story_tables import ancestor
from rowdose import digest
from transfer_stories import settings,lock

if __name__=='__main__':
    m,i=sys.argv[1],int(sys.argv[2])
    path=Path('outputs/transfer')
    specs=settings(m,lock(m),i)
    info={}
    r,a,h,v,k=digest(path/f'{m}.{i}.rowdose.txt.gz',m,expected=specs,observations=info)
    full,_=ancestor(path/f'{m}.ancestor.txt.gz',m)
    assert r==full[i*768:(i+1)*768] and len(r)==768
    assert len(a)==len(k)==len(h)==len(v)==15
    assert len(info['grids'])==16
    print(m,i,len(r),len(a),len(info['grids']))
