from alias_scores import statistics
import numpy as np
test=[dict(kind=k,owner=i%2,ids=[10,11],text='Which one?') for k in ('named','neutral','lookup')
      for i in range(96 if k!='lookup' else 8)]

def synthetic(always):
    chosen=np.zeros((4,len(test)),int)
    for i,r in enumerate(test):
        owner=1 if always else r['owner']
        chosen[:,i]=r['owner'] if r['kind']=='lookup' else [0,owner,1-owner,1]
    return statistics(dict(top=10+chosen,p=np.stack([1-chosen,chosen],axis=-1)),test)

yes,no=synthetic(False),synthetic(True)
for k in ('named_tracking','named_joint','neutral_pair'):
    assert yes[k]==1 and no[k]==0
assert no['named_default']==1 and yes['named_default']==0
print('PASS directory tracking and fixed partner preference')
