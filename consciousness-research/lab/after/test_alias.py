from alias import rows,packet,tokenizer
from collections import Counter
import sys

for m in sys.argv[1:]:
    train,test=rows(tokenizer(m))
    assert len(test)==48
    for w in (0,1):
        left,right=[packet(train,w,s) for s in (0,1)]
        assert len(left)==len(right)==128
        assert len(Counter(r['ids'][r['role']^w] for r in left))==16
        for a,b in zip(left,right):
            assert a['text'].splitlines()[0]==b['text'].splitlines()[0]
            assert a['text'].split('Question:')[1]==b['text'].split('Question:')[1]
            assert [s.split(': ')[1] for s in a['text'].splitlines()[2:4]]==[s.split(': ')[1] for s in b['text'].splitlines()[2:4]]
            for key in ('role','block','order','flip','first','ids'):assert a[key]==b[key]
    print(m,'OK roster, labels and questions held fixed')
