# Independent cross-check from item labels and outcomes using array arithmetic.
import json, sys, numpy as np
from pathlib import Path
x = [json.loads(s) for s in Path('questions.jsonl').read_text().splitlines()]
raw = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()[1:]]
y = json.loads(Path(sys.argv[2]).read_text())
assert len(raw)==256 and [r['id'] for r in x]==[r['id'] for r in raw]
for arm in ('q4','sparse','sign'):
    for task in ('facts','sql'):
        k = [i for i in range(256) if x[i]['task']==task]
        g = np.array([x[i]['gold'] for i in k])
        logits = np.array([[raw[i][h] for i in k] for h in ['clean',arm]])
        err = logits.argmax(-1)!=g[None]
        p = np.exp(logits - logits.max(-1,keepdims=True))
        p /= p.sum(-1,keepdims=True)
        t = np.sort(p,axis=-1)
        best = int(err.any(0).sum())
        test = y[task][arm]
        assert test['perfect']==best
        assert test['hurt']==np.sum(err[1] & ~err[0])
        assert test['rescue']==np.sum(err[0] & ~err[1])
        assert test['discordant']==np.sum(err[0]!=err[1])
        checked = []
        for c in (t[...,3],t[...,3]-t[...,2],(p*np.log(p)).sum(-1)):
            checked.append(float(np.where(c[1]==c[0],err.mean(0),np.where(c[0]<c[1],err[0],err[1])).sum()))
        assert checked==[test['corrected'][x] for x in ('low_top','low_margin','high_entropy')]
        space=(best-max(*checked,err.sum()/2,err[1].sum()))*100/len(g)
        assert space==test['headroom_per_100']
        # Count all possible band-pair errors as a contingency table with port order randomized.
        a=np.clip(np.floor(t[...,3]*10),0,9).astype(int)
        counts=np.zeros((2,10,10))
        for j in (0,1):
            for b in (0,1):
                np.add.at(counts[j],(a[b],a[1-b]),err[b^j]/2)
        assert counts.max(0).sum()==test['band_oracle']
        print(task,arm,'independently checked')
