"""Does a change in a difference of means exchange roles on the same cases?"""
from premise_stats import read,shuffle,judge,groups,np,sys,Path,write

def pairs(m):
    root=Path('review/premise')/m
    spec,r,a,d=read(Path('outputs/premise')/(m+'.premise.txt.gz'),m)
    lines=shuffle(a,m)
    x,y=[judge(lines,root,p) for p in ('','second')]
    labels=dict(zip(lines,np.where(x==y,x,'U'),strict=True))
    g=groups(r)
    rows=[]
    for q in ('strong','weak'):
        for plus in range(1,len(a),2):
            arm=spec['arms'][plus]
            runs=[]
            for i in range(48):
                v=[g[q,'none',s][i] for s in ('self','human')]
                def pair(idx):return ''.join(labels[a[idx]['lines'][j]] for j in v)
                row=dict(event=i,form=q,seed=arm['seed'],speaker=r[v[1]]['speaker'],
                         opening=r[v[0]]['opening'],clean=pair(0),minus=pair(plus+1),plus=pair(plus))
                rows.append(row)
                runs.append(row)
            def hits(before,after):return sum(z['minus']==before and z['plus']==after for z in runs)
            # Aggregate affirmative contrast decomposed into cases where self differs, human differs or both.
            dif=np.array([[int(z['plus'][p]=='P')-int(z['minus'][p]=='P') for p in range(2)] for z in runs])
            score=dif[:,0]-dif[:,1]
            print(m,q,arm['seed'],'net',score.sum(),'self only',score[dif[:,1]==0].sum(),
                  'human only',score[dif[:,0]==0].sum(),'both',score[dif.all(1)].sum(),
                  'strict exchange',hits('NP','PN'),hits('PN','NP'),
                  'merge',hits('NP','PP'),hits('NP','NN'))
            if q=='strong' and not arm['seed']:
                for i,z in enumerate(runs):
                    if z['minus']=='NP' and z['plus'] in ['PP','NN','PN'] and z['plus'] not in [j['plus'] for j in runs[:i] if j['minus']=='NP']:
                        print(i,z['minus'],z['plus'],spec['items'][i]['strong'])
                        for s in ['self','human']:
                            k=g[q,'none',s][i]
                            print(s,a[plus]['lines'][k].split(' || ',1)[-1][:130])
    write(rows,root/'paired.csv')

if __name__=='__main__':
    for m in sys.argv[1:]:pairs(m)
