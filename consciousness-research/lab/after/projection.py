"""Development of the joint late routing candidate, including direct attribution attacks."""
import json,sys,time
from functools import partial
from pathlib import Path
import torch
from learning import DEVS,setup
from record import sample
from more_learning import prepare,episode
from twins import twin_lesson
from exposure import lessons

CONFIG=('late','routing')
CORE='project:0.95:equal'
RAND=[CORE+'/'+arm for arm in ['noise','units','shuffle']]
ARMS=['full','ordinary','flat',CORE,*RAND,'local:0.95:equal','project:0.95:ce']
DOSES=[.001,.002,.003,.0045,.006,.01]
PROBES=['full','flat',CORE,*RAND[:2]]

def conditions():
    for dose in DOSES:yield dose,'distinct','personal','original',ARMS
    for dose in (.003,.006):
        for material,style,schedule in [
            ('distinct','personal','past'),('distinct','personal','modal'),
            ('distinct','personal','mix'),('distinct','bare','original'),
            ('distinct','named','original'),('distinct','named','past'),
            ('twin','personal','original'),('twin','personal','past'),('twin','named','past')]:
            yield dose,material,style,schedule,PROBES

def run(m,out,device='cuda'):
    start=time.monotonic()
    pair,t,context,idx,check=setup(m,device)
    with (Path(out)/(m+'.projection.txt')).open('w') as f:
        def save(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        save(dict(model=m,torch=str(torch.__version__),calibration_and_audit=idx))
        for seed in DEVS:
            for dose,material,style,schedule,rules in conditions():
                fast=prepare(pair,'late',context)
                lesson=(sample if material=='distinct' else twin_lesson)(seed,0)
                render=partial(lessons,style=style,schedule=schedule)
                setting=dict(seed=seed,dose=dose,material=material,style=style,schedule=schedule)
                verify=rules==ARMS and dose in [.003,.006]
                for d in episode(m,pair,fast,t,context,check,lesson,device,CONFIG,rules,
                   target=dose,formats=('transfer','near','open'),render=render,
                   verification=('full',CORE) if verify else False):
                    save(dict(setting=setting,**d))
                del fast
                print(m,'project',seed,dose,material,style,schedule,round(time.monotonic()-start,1),flush=True)
        save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
