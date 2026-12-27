"""Read-only recovery check. No launches, modifications, or raw cloud logs."""
from pathlib import Path
import json
import os
for key in ("AWS_PROFILE","AWS_DEFAULT_PROFILE","AWS_CONFIG_FILE","AWS_SHARED_CREDENTIALS_FILE","AWS_ENDPOINT_URL","AWS_SESSION_TOKEN"):
    os.environ.pop(key,None)
import boto3

root=Path('/workspace/psyacute')
state=json.loads((root/'state.json').read_text())
workers=state['jobs']
session=boto3.Session(region_name='us-east-1')
ec=session.client('ec2')
s3=session.client('s3')
pending=[]
for page in ec.get_paginator('describe_instances').paginate(Filters=[
        dict(Name='tag:project',Values=['psy-llm']),
        dict(Name='instance-state-name',Values=['pending','running','stopping','stopped','shutting-down'])]):
    ids={v['id']:k for k,v in workers.items()}
    for r in page['Reservations']:
        for inst in r['Instances']:
            if inst['InstanceId'] in ids:
                pending.append((ids[inst['InstanceId']],inst['State']['Name']))
print('EC2 project jobs outside terminated state',pending)
for job in ('agem-graph-9123038-original','aqwen-graph-9123011-original','agem-unspoken-learn-original'):
    key='outputs/'+job+'/'
    n=s3.head_object(Bucket=state['id'],Key=key+'results.tar.gz')['ContentLength']
    log=s3.get_object(Bucket=state['id'],Key=key+'status')['Body'].read()
    status='success' if b'Job exit 0\n' in log else 'failed or incomplete'
    print(job,status,n,'archive bytes',sorted(f.name for f in (root/job).glob('*')))
print('Local AWS loops')
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        if p.read_bytes().split(b'\0')[0]!=b'/workspace/aws-tools/bin/python':continue
        if p.parent.name==str(os.getpid()):continue
        parent=(p.parent/'stat').read_text().split()[3]
        code=(Path('/proc')/parent/'cmdline').read_bytes()
        print(p.parent.name,'launcher' if b'def pending_jobs' in code else 'inspect')
    except (FileNotFoundError, ProcessLookupError):pass
print('End of read-only check')
