"""Price the observed EC2 durations, without putting account information in Git.

Offline analysis needs only the two CSVs. The optional updater runs on the
controller, using the project-only request log and public AWS price queries.
"""
import csv
from collections import defaultdict
from datetime import datetime,timezone
from decimal import Decimal as D
import json,sys
from pathlib import Path

def split(start,stop,events):
    at_start=[t for t in events if t<=start]
    assert at_start and start<stop
    left=start
    price=events[max(at_start)]
    for t in sorted(t for t in events if start<t<stop):
        yield price,t-left
        left=t
        price=events[t]
    yield price,stop-left

def refresh(rows,private):
    import boto3
    def client(service):
        return boto3.session.Session().client(service,region_name='us-east-1')
    pricing=client('pricing')
    ec2=client('ec2')
    jobs=json.loads(private.read_text())['jobs']
    end=datetime.fromisoformat(rows[0]['snapshot_utc'])
    start=datetime.fromtimestamp(min(v['request'] for v in jobs.values()),timezone.utc)
    rates=defaultdict(dict)
    for typ in sorted({r['host'] for r in rows}):
        fields=dict(instanceType=typ,operatingSystem='Linux',tenancy='Shared',
                    location='US East (N. Virginia)',capacitystatus='Used',preInstalledSw='NA')
        filters=[dict(Type='TERM_MATCH',Field=k,Value=v) for k,v in fields.items()]
        offer,=pricing.get_products(ServiceCode='AmazonEC2',Filters=filters)['PriceList']
        term,=json.loads(offer)['terms']['OnDemand'].values()
        price,=term['priceDimensions'].values()
        rates[typ,'ondemand'][0]=D(price['pricePerUnit']['USD'])
        iterator=ec2.get_paginator('describe_spot_price_history')
        for page in iterator.paginate(InstanceTypes=[typ],StartTime=start,EndTime=end,
                                      ProductDescriptions=['Linux/UNIX']):
            for v in page['SpotPriceHistory']:
                p=D(v['SpotPrice'])
                assert rates[typ,v['AvailabilityZone']].setdefault(
                    v['Timestamp'].timestamp(),p)==p
    parts=[]
    for r in rows:
        v=jobs[r['worker']]
        assert (v['typ'],v['rev'],v['spot'])==(r['host'],r['revision'],r['market']=='spot')
        table=rates[v['typ'],v['az'] if v['spot'] else 'ondemand']
        a=v['request']
        b=v['end'] if int(r['closed']) else end.timestamp()
        assert round(b-a,3)==float(r['seconds'])
        for rate,seconds in split(a,b,table):
            parts.append((r['worker'],format(rate,'f'),format(seconds,'.6f')))
    with open('market_cost.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['worker','usd_per_hour','seconds'])
        writer.writerows(parts)

def report(rows):
    rates=list(csv.DictReader(Path('market_cost.csv').read_text().splitlines()))
    seconds=defaultdict(D)
    spend=defaultdict(D)
    for r in rates:
        dt,p=D(r['seconds']),D(r['usd_per_hour'])
        assert dt>0 and 0<p<=D('2.27')
        seconds[r['worker']]+=dt
        spend[r['worker']]+=p*dt/3600
    assert set(seconds)=={r['worker'] for r in rows}
    assert len(rows)==len(seconds) and len(set(r['snapshot_utc'] for r in rows))==1
    totals=defaultdict(D)
    for r in rows:
        assert abs(seconds[r['worker']]-D(r['seconds']))<D('.001')
        totals[r['market']]+=spend[r['worker']]
    print(rows[0]['snapshot_utc'])
    for k,p in sorted(totals.items()):print(k,'EC2',round(p,2))
    total=sum(spend.values())
    # Virginia gp3 140 GiB root, standard IOPS, 30 days; one public IPv4.
    extras=sum(seconds.values())*(D('0.08')*140/720+D('.005'))/3600
    print('EC2',round(total,2),'disk + IPv4',round(extras,2),'with prior estimate',
          round(total+extras+D('21.70'),2))
    print('elapsed hours',round(sum(seconds.values())/3600,2))

if __name__=='__main__':
    assert list(split(10,15,{0:1,10:2,12:3,15:4}))==[(2,2),(3,3)]
    data=list(csv.DictReader(Path('cost_snapshot.csv').read_text().splitlines()))
    if len(sys.argv)>1:refresh(data,Path(sys.argv[1]))
    report(data)
