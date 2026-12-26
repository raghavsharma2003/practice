"""Check traces of the smaller CPU smoke run."""
import sys,gzip,shutil,json,tempfile
from pathlib import Path
from check_rollout import read
from model import tokenizer
from rollout import strings
with tempfile.TemporaryDirectory() as temporary:
    root=Path(temporary)
    f=Path(sys.argv[1])/'g.rollout.txt'
    with f.open('rb') as inp,gzip.open(root/'g.rollout.txt.gz','wb') as out:
        shutil.copyfileobj(inp,out)
    lock=root/'spec.json'
    lock.write_text(json.dumps(dict(g=dict(rule=['phase','all','branch',.1],
                                    seeds=[1543],dose=.08,length=4))))
    h,paths=read(root,'g',lock,validate=False)
    t=tokenizer('g',1)
    for v in paths.values():assert v['text']==strings(t,v['ids'])
    assert len(h['rows'])==32
print('PASS clean replay, path keys, token counts and first-line display')
