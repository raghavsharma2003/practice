"""Descriptive inspection of fixed clean paths, including the largest change terms."""
import numpy as np
from port_stats import contrast
for m in 'HR':
    x=np.load(f'outputs/port/{m}.port.npz')['tape']
    for form,y in zip(['direct','directory'],[x[0],x[1:].mean(0)]):
        clean=contrast(y[0])
        pulse=contrast(y[1])
        cols=['ss','sn','nn','ns']
        delta=np.stack([pulse[k]-clean[k] for k in cols],1)
        idx=np.argsort(-pulse['change'],kind='stable')
        print(m,form,'zero separation',sum(clean['separation']==0))
        for group,i in [('all',idx),('highest eighth',idx[:len(idx)//8]),('lowest eighth',idx[-len(idx)//8:])]:
            print(group,'change',round(pulse['change'][i].mean(),6),'delta',cols,delta[i].mean(0).round(5),
                  'separation loss',round((clean['separation'][i]-pulse['separation'][i]).mean(),5))
