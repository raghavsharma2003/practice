"""Development calibration and specificity checks only."""
import torch,sys,numpy as np
from engine import network,forward,batch,compare,kl,match,softmax
from step import Pulse
from discover import task
def paired(clean,base,treat,sample):
    out=[]
    for c,b,y,z in zip(clean,base,treat,sample,strict=True):
        c,b,y,z=[arr.astype(float) for arr in (c,b,y,z)]
        dose=kl(softmax(c),softmax(y))
        a,w=match(c,softmax(c),z-c,dose,False)
        out.append(compare(c,b,w)[:-1]+[a])
    return np.array(out).reshape(-1,2,6)
@torch.inference_mode()
def explore(m):
    t,b=batch(m,task())
    base=forward(network(m,False),b)
    model=network(m,True)
    pulse=Pulse(model,b)
    clean=pulse.run()
    z=pulse.run('pulse',.20)
    neutral=torch.randint(200,30000,(6,20),generator=torch.Generator().manual_seed(341))
    donor=Pulse(model,dict(input_ids=neutral,attention_mask=torch.ones_like(neutral)))
    pulse.neutral={k:v.mean(0,True) for k,v in donor.history.items()}
    for op,s in [('pulse',17),('neutral',17),('joint',17),('permute',17)]+[(k,j) for k in ['units','gauss'] for j in (17,101,1009)]:
        new=z if op=='pulse' else pulse.run(op,.20,s)
        r=paired(clean,base,z,new)
        avg=r.mean(0)
        print(op,s,'rank',avg[:,2].round(6),'interaction',round(avg[0,2]-avg[1,2],6),
              'scale',np.round(np.quantile(r[:,:,5],[0,.5,1]),3),flush=True)
if __name__=='__main__':explore(sys.argv[1])
