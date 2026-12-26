"""Discovery decomposition of within-sequence carry, without caching or generated text."""
from discover import task
from engine import *
from check import capabilities,make
import json,time
@torch.inference_mode()
def pulse(m):
    t,b=batch(m,task())
    end=b['attention_mask'].sum(1,keepdim=True)-1
    idx=torch.arange(b['input_ids'].shape[1])[None,:]
    base=forward(network(m,False),b)
    pair=network(m,True)
    clean=forward(pair,b)
    def measure(label,z):
        gain=metrics(clean,base,z).reshape(-1,2,6)
        change=gain[:,0,2]-gain[:,1,2]
        print(label,'mean',gain.mean(0).round(5).tolist(),'self-other',change.round(5).tolist(),
              'diff',change.mean().round(5),flush=True)
    band=(1/3,5/6)
    for label,mask in [('all','all'),('beforelast',idx<end),('last',idx==end),
                       ('prefix',idx<6),('suffix',idx>=6)]:
        measure(label,forward(pair,b,'phasic',.18,band,17,mask))
    for a in [-.18,.27]:
        measure(str(a),forward(pair,b,'phasic',a,band))
    measure('smooth',forward(pair,b,'smooth',.27,band))
    probe=make(m)
    for a in [0.,.18]:
        r=capabilities(pair,probe,'phasic',a,band)
        print('cap',a,{k:(np.mean(x['hits']).item(),np.mean(x['prob']).item()) for k,x in r.items()},flush=True)
if __name__=='__main__':pulse(sys.argv[1])
