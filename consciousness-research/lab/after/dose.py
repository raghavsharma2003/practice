"""One fixed question and rule across doses, with matched control perturbations."""
import json,time,sys
from pathlib import Path
import torch
from record import sample
from learning import setup,DEVS
from more_learning import prepare,episode

DOSES=[.001,.003,.006,.01,.02]
CORE='ridge:0.01:ce'
ARMS=['full','ordinary',CORE,CORE+'/noise',CORE+'/units',CORE+'/shuffle']
CONFIG=('late','mlp')

def run(m,out,device='cuda'):
    start=time.monotonic()
    pair,t,context,idx,check=setup(m,device)
    with (Path(out)/(m+'.dose.txt')).open('w') as f:
        def save(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        save(dict(model=m,torch=str(torch.__version__),calibration_and_audit=idx))
        for seed in DEVS:
            fast=prepare(pair,'late',context)
            lesson=sample(seed,0)
            for target in DOSES:
                records=episode(m,pair,fast,t,context,check,lesson,device,CONFIG,ARMS,target=target)
                for d in records:save(dict(dose=target,**d))
                print(m,'dose',target,seed,round(time.monotonic()-start,1),flush=True)
            del fast
        save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
