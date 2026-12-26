"""Characterize the first decision reported under each physical and matched change."""
import numpy as np
import json,gzip,sys
from pathlib import Path
from analyze import write
from point_plan import conditions,arms

def pairs(v):
    a=np.asarray(v)
    assert a.ndim==1 and np.isfinite(a).all()
    return a.reshape(-1,2)

def summary(header,record,scale):
    c=header['clean']
    x=record[scale]
    y=pairs(x['gap'])
    target=pairs([r['base'] for r in header['rows']])
    baseline=pairs([r['clean'] for r in header['rows']])
    if scale=='matched':assert np.max(abs(pairs(x['kl'])-header['spec']['dose']))<1.e-6
    assert np.min(pairs(x['alpha']))>0
    assert np.max(abs(pairs(x['lpb'])-pairs(x['lpc'])-y))<1e-4
    assert x['competitor']==c['competitor']
    metrics=dict(rest=pairs(x['log_rest'])-pairs(c['log_rest']),
            promote=(pairs(x['rank_rest'])==0).astype(float)-(pairs(c['rank_rest'])==0).astype(float),
            decoy=pairs(x['decoy'])-pairs(c['decoy']),extrapolate=pairs(x['alpha'])>1.,
            gap=y-pairs(c['gap']),flip=(y>0).astype(float)-(pairs(c['gap'])>0).astype(float),
            gain=pairs(x['gain']),h2=pairs(x['h2']),changed=pairs(x['changed']),
            hit=pairs(x['winner'])==target,stay=pairs(x['winner'])==baseline,
            log_base=pairs(x['lpb'])-pairs(c['lpb']),kl=pairs(x['kl']),alpha=pairs(x['alpha']))
    for metric,value in metrics.items():
        assert value.shape==target.shape
    return dict(**record['cell'],scale=scale,**record['arm'],**{
        k+suffix:v[:,idx].mean() for k,v in metrics.items() for idx,suffix in enumerate(('','_name'))})

def read(folder,m):
    with gzip.open(folder/(m+'.point.txt.gz'),'rt') as f:
        header=json.loads(next(f))
        spec=json.loads(Path('POINT.json').read_text())[m]
        assert header['spec']==spec and header['model']==m
        assert spec['conditions']==list(conditions()) and spec['arms']==list(arms())
        for k in ['base','clean']:
            o=pairs(header[k]['winner'])[:,0]
            a=np.array([w[k] for w in spec['decisions']])
            print(k,'changed on replay',int((o!=a).sum()),'of',len(a))
        for cell in spec['conditions']:
            for arm in spec['arms']:
                record=json.loads(next(f))
                assert record['cell']==cell and record['arm']==arm
                for scale in ('raw','matched'):
                    yield summary(header,record,scale)
        assert json.loads(next(f))==dict(complete=True) and not f.read().strip()

def compare(rows):
    for cell in conditions():
        block=[r for r in rows if all(r[k]==v for k,v in cell.items())]
        for p in ('1','8'):
            out=dict(**cell,part=p)
            for scale in ('raw','matched'):
                def avg(group,key):
                    values=[r[key] for r in block if r['control']==group+'_'+p and r['scale']==scale]
                    assert len(values)==(1 if p=='1' and group in ('lag','reverse') else 3)
                    return np.mean(values)
                def value(key):return avg('lag',key)
                def margin(key):return value(key)-max(avg(group,key) for group in ('local','sign','circle'))
                out.update({scale+'_'+k:v for k,v in dict(
                    flip=value('flip'),margin=margin('flip'),hit=value('hit'),stay=value('stay'),
                    gain=value('gain'),name=value('gain_name'),h2=value('h2'),h2_name=value('h2_name'),
                    kl=value('kl'),alpha=value('alpha'),log_base=value('log_base'),
                    gap=value('gap'),gap_diff=value('gap')-value('gap_name'),
                    flip_name=value('flip_name'),noise=avg('local','flip'),sign=avg('sign','flip'),
                    circle=avg('circle','flip'),rest=value('rest'),promote=value('promote'),
                    decoy=value('decoy'),extrapolate=value('extrapolate'),
                    decoy_diff=value('decoy')-value('decoy_name'),
                    reverse_diff=avg('reverse','decoy')-avg('reverse','decoy_name'),
                    reverse=avg('reverse','flip')).items()})
            out['weak']=min(out['raw_margin'],out['matched_margin'])
            out['candidate']=int(all(out[k+'_flip']>=.3 and out[k+'_margin']>=.1 and
                       out[k+'_gain']>max(0.,abs(out[k+'_name'])) and out[k+'_h2']>0 and
                       out[k+'_rest']>0 and out[k+'_decoy_diff']>max(0.,out[k+'_reverse_diff']) and
                       out[k+'_hit']>=.15 and out[k+'_flip']-out[k+'_reverse']>=.1
                       for k in ('raw','matched')))
            yield out

if __name__=='__main__':
    folder=Path('outputs/point')
    for m in sys.argv[1:]:
        rows=list(read(folder,m))
        write(rows,folder/(m+'.arms.csv'))
        table=list(compare(rows))
        write(table,folder/(m+'.groups.csv'))
        print(m,'candidates',sum(row['candidate'] for row in table))
        for row in sorted(table,key=lambda r:(-r['candidate'],-r['weak']))[:8]:
            print(*(row[k] for k in ('band','kind','strength','window','part')),
                  *(round(row[k],4) for k in ('raw_flip','matched_flip','weak','raw_gain','raw_name','raw_kl')))
