"""What portion of the lag effect survives preserving its own radial component?"""
import csv,sys
from pathlib import Path
import numpy as np
from analyze import write
from point_plan import conditions

def panel(folder,m):
    with (folder/(m+'.arms.csv')).open() as f:data=list(csv.DictReader(f))
    assert len(data)==2496
    for cell in conditions():
        block=[r for r in data if all(r[k]==str(v) for k,v in cell.items())]
        assert len(block)==52
        for scale in ('raw','matched'):
            for p in (1,8):
                for key in ('flip','gap','log_base','rest','decoy','gain','h2','hit'):
                    effects=[]
                    for group in ['lag','reverse','local','sign','circle']:
                        a=[r for r in block if r['scale']==scale and r['control']==group+'_'+str(p)]
                        assert len(a)==(1 if p==1 and group in ('lag','reverse') else 3)
                        effects.append(np.array([[float(r[key]),float(r[key+'_name'])] for r in a]).mean(0))
                    pos,neg,white,sign,rotation=effects
                    # Two exact decompositions of the signed treatment response.
                    pieces=dict(lag=pos,even=(pos+neg)/2,odd=(pos-neg)/2,
                                gaussian=white,radial=rotation-white,tangent=pos-rotation,
                                shuffled=sign,reverse=neg)
                    assert np.allclose(pieces['odd']+pieces['even'],pos)
                    assert np.allclose(white+pieces['radial']+pieces['tangent'],pos)
                    # The synthetic identity check failed in BF16. Report every measured discrepancy.
                    yield dict(**cell,scale=scale,part=p,key=key,**{
                        metric+tag:v for metric,x in pieces.items()
                        for tag,v in zip(['','_name','_interaction'],[x[0],x[1],x[0]-x[1]],strict=True)})

def display(m):
    folder=Path('outputs/point')
    table=list(panel(folder,m))
    write(table,folder/(m+'.signed.csv'))
    band,op=('early','branch') if m=='R' else ('middle','apart')
    for k in ('flip','gain','hit','gap'):
        subset=[r for r in table if r['kind']=='damp' and r['key']==k]
        print('damping',k,'maximum absolute residual, self',max(abs(r['tangent']) for r in subset))
    print(m,band,op,'strength fraction / self raw flip, reverse, shuffled signs, gaussian, rotation-local, lag-rotation')
    for row in table:
        if (row['band'],row['kind'],row['key'],row['scale'],row['window'])==(band,op,'flip','raw','both'):
            print(row['strength'],row['part'],*[round(row[k],4) for k in ('lag','reverse','shuffled','gaussian','radial','tangent')])

if __name__=='__main__':
    for m in sys.argv[1:]:display(m)
