"""One model, duplicate models, or one failed gate cannot pass a joint decision."""
from pathlib import Path
import json,sys

def both(docs):
    if sorted(d['m'] for d in docs)!=['G','Q']:
        raise ValueError('One result from each 4B checkpoint required')
    return all(d['passed'] is True for d in docs)

def test():
    g,q=({'m':m,'passed':True} for m in 'GQ')
    assert both([g,q]) and not both([g,dict(q,passed=False)])
    for wrong in ([],[q],[q,q],[g,q,g]):
        try:both(wrong)
        except ValueError:continue
        raise AssertionError

if __name__=='__main__':
    test()
    if sys.argv[1:]:
        print('joint:',both([json.loads(Path(f).read_text()) for f in sys.argv[1:]]))
