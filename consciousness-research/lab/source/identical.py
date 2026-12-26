"""Compare a named set of model outputs against a separate clean run."""
import sys,hashlib,json
from pathlib import Path

def hashes(left,right,files):
    assert left.resolve()!=right.resolve()
    result={}
    for name in files:
        a,b=left/name,right/name
        assert not a.samefile(b)
        data=a.read_bytes()
        if data!=b.read_bytes():raise ValueError(f'not identical: {name}')
        result[name]=hashlib.sha256(data).hexdigest()
    return dict(identical=True,sha256=result)

if __name__=='__main__':
    if len(sys.argv)<4:raise SystemExit('use identical.py original-dir rerun-dir filenames...')
    print(json.dumps(hashes(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]),sort_keys=True,indent=1))
