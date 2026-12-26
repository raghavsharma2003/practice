"""Single predeclared physical trajectory challenge for the later Qwen rule."""
import sys,json
from pathlib import Path
from physical import prepare,collect
from physical_plan import plan

def late():
    spec=plan('R')
    for arm in spec['arms']:
        arm['window']='rest'
        arm['rule'][-1]=.48
    return spec

if __name__=='__main__':
    spec=late()
    if len(sys.argv)==1:
        _,cal,rows,_=prepare('R',spec)
        print(len(cal),len(rows),spec['arms'][0])
    else:
        folder=Path(sys.argv[1])
        assert not (folder/'R.physical.txt').exists()
        collect('R',spec,folder)
        (folder/'R.physical.txt').rename(folder/'R.late.txt')
