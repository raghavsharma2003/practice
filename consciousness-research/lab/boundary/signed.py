"""Descriptive audit of public fitted coefficients only. Never exports participant data."""
from io import BytesIO
import hashlib,json,requests
import numpy as np
from scipy.io import loadmat
from scipy.special import expit

revision='b59db94895161547b57e552d86d6438c7c4c9105'
url=f'https://raw.githubusercontent.com/PabloMallaroni/project_efc_afterglow/{revision}/scripts/pFBT/Parameter%20Estimates.mat'

def audit():
    r=requests.get(url,timeout=60)
    r.raise_for_status()
    assert hashlib.sha256(r.content).hexdigest()=='9d1c5f71ed74dfc1805a3bca18e2abbf838aa0a4eb7907f4c2388a0a608198dc'
    data=loadmat(BytesIO(r.content),variable_names=['alpha','lambda'])
    a=expit(data['alpha']/50)
    l=2*expit(data['lambda']/50)-1
    assert a.shape==l.shape==(20,3)
    keep=np.isfinite(a*l).all(1)
    x=(a*l)[keep]
    assert len(x)==19
    # Same row indices for every contrast. Not a refit of the learning model.
    idx=np.random.default_rng(20261226).integers(0,len(x),(100000,len(x)))
    def summarize(t):
        d=t[:,:2]-t[:,2:]
        z=d.mean(1)
        dropped=(z.sum()-z)/(len(z)-1)
        return dict(mean=z.mean(),paired_interval=np.quantile(z[idx].mean(1),[.025,.975]).tolist(),
                    psi_and_2cb=d.mean(0).tolist(),leave_one_out=[dropped.min(),dropped.max()])
    return dict(absolute=summarize(abs(x)),signed=summarize(x),
                positive_part=summarize(np.maximum(x,0)),negative_part=summarize(np.maximum(-x,0)))
if __name__=='__main__':print(json.dumps(audit(),indent=2,allow_nan=False))
