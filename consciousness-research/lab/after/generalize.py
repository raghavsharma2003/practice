"""Does role binding survive when the verb no longer identifies the speaker?"""
import torch,json,time,sys,gc
from functools import partial
from pathlib import Path
from learning import DEVS,setup
from more_learning import prepare,episode
from record import sample
from twins import twin_lesson
from exposure import lessons

CONFIGS=[('late','mlp'),('middle','mlp')]
RULES=['full','ordinary','flat','fullflat','ridge1','ridge0.1','ridge0.01',
       'ridge:0.01:equal','both','tangent:0.01:equal','local:0.95:ce','local:0.95:equal']
SCHEDULES=['original','past','modal','chose','mix']
ATTACKS=[('distinct','personal'),('distinct','named'),('distinct','bare'),
         ('twin','personal'),('twin','named')]
PROBES=['full','ordinary','ridge1','ridge0.01','ridge:0.01:equal','both']
TARGET=.006

def conditions(study):
    if study=='verb':
        for config in CONFIGS:
            for schedule in SCHEDULES:
                yield config,schedule,'distinct','personal',RULES
    elif study=='twins':
        for material,style in ATTACKS:
            yield ('late','mlp'),'past',material,style,PROBES
    else:raise ValueError(study)

def run(m,out,device='cuda'):
    pair,t,context,idx,check=setup(m,device)
    start=time.monotonic()
    for study in ['verb','twins']:
        with (Path(out)/(m+'.'+study+'.txt')).open('w') as f:
            def save(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
            save(dict(model=m,torch=str(torch.__version__),calibration_and_audit=idx))
            for seed in DEVS:
                for config,schedule,material,style,rules in conditions(study):
                    fast=prepare(pair,config[0],context)
                    lesson=(sample if material=='distinct' else twin_lesson)(seed,0)
                    render=partial(lessons,style=style,schedule=schedule)
                    settings=dict(study=study,schedule=schedule,material=material,style=style,seed=seed,config=config)
                    for d in episode(m,pair,fast,t,context,check,lesson,device,config,rules,
                                     target=TARGET,formats=('transfer','near','open'),render=render):
                        save(dict(setting=settings,**d))
                    del fast
                    print(m,seed,*config,schedule,material,style,round(time.monotonic()-start,1),flush=True)
            save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
