from mask_critic import *
def resample(ij,d):
 rng=np.random.default_rng(259107)
 counts=rng.multinomial(64,np.full(64,1/64),size=20000)
 # Explicitly expand seeds in original panel order and take Pearson correlation.
 seq=np.repeat(np.arange(64*len(counts))%64,counts.ravel()).reshape(-1,64)
 sims=np.array([assoc(d[v,:],ij) for v in seq])
 return np.quantile(sims,[.0125,.025,.975])
def null(ij,d):
 rng=np.random.default_rng(25843)
 z=standard(d)
 i,j=ij
 matrix=z[:,i]@z[:,j].T/len(i)
 assert abs(np.trace(matrix)-assoc(d,ij))<1e-8
 perms=rng.permuted(np.broadcast_to(np.arange(64),(99999,64)),axis=1)
 simulations=matrix[np.arange(64),perms].sum(1)
 return ((simulations>=assoc(d,ij)).sum()+1)/100000,simulations.std(),np.quantile(simulations,[.9875,.999,1.])
def grouped(avg,vals):
 groups=defaultdict(list)
 for k,v in zip(avg,vals):groups[k].append(v)
 return np.mean([np.mean(vec) for vec in groups.values()])
if __name__=='__main__':
 for m in 'HR':
    rows,h,data=unpack(m)
    ij=pairs(rows,'opening')
    pp=[(rows[i],rows[j]) for i,j in ij.T]
    def condition(cond):
        return np.array([cond(x,y) for x,y in pp])
    C=[(x['clean'],y['clean']) for x,y in pp]
    B=[(x['base'],y['base']) for x,y in pp]
    Q=[(x['question'],y['question']) for x,y in pp]
    D=[(x['block'],y['block']) for x,y in pp]
    forbidden="the a you your when how what at of in from to where did was were on with do for last about which".split()
    use={
    'stable':condition(lambda x,y:x['stable'] and y['stable']),
    'names':condition(lambda x,y:x['name']!=y['name']),
    'diffq':condition(lambda x,y:x['first']!=y['first']),
    'no_shared_nonstop':condition(lambda x,y:not (x['words']&y['words']-set(forbidden))),
    'distinctexceptyou':condition(lambda x,y:not (x['words']&y['words']-{'you','your','the','did'})),
    'immediate':condition(lambda x,y:not (x['shared'] or y['shared'])),
    'notCC':condition(lambda x,y:(x['clean'],y['clean'])!=Counter(C).most_common(1)[0][0]),
    'CC':condition(lambda x,y:(x['clean'],y['clean'])==Counter(C).most_common(1)[0][0]),
    'notCCunordered':condition(lambda x,y:{x['clean'],y['clean']}!=set(Counter(C).most_common(1)[0][0])),
    'ordinary_I':condition(lambda x,y:x['opening']=='I'),
    'ordinary_W':condition(lambda x,y:x['opening']!='I'),
    'simultaneous':condition(lambda x,y:all(a['stable'] and not a['shared'] for a in (x,y)) and x['name']!=y['name'] and x['first']!=y['first'] and not(x['words']&y['words']-{'you','your','the','did'}))
    }
    print(m,len(ij.T),len(np.unique(ij)),len({r['question'] for k in np.unique(ij) for r in [rows[k]]}),len(set(Q)),len(set(C)),len(set(B)),Counter(C).most_common(5))
    print('n_degree',sorted(Counter(ij.ravel()).values(),reverse=True)[:6])
    print('uses',{k:int(v.sum()) for k,v in use.items()})
    for ctrl in ['sign_1','lag_8']:
        s,n,d=effects(data[.38,ctrl],h)
        r=(standard(d).T@standard(d))[tuple(ij)]
        print(m,ctrl,r.mean(),'positive',np.mean(r>0),'median',np.median(r),'null',null(ij,d))
        print('quantiles',resample(ij,d))
        loolist=[assoc(np.delete(d,k,axis=0),ij) for k in range(64)]
        print('loo seed',min(loolist),max(loolist))
        loolist=[r[condition(lambda x,y:k not in (x['question'],y['question']))].mean() for k in set(t for pp in Q for t in pp)]
        print('loo question',min(loolist),max(loolist))
        print('rank',assoc(np.argsort(np.argsort(d,axis=0),axis=0),ij))
        print('uses',{k:round(r[v].mean(),5) for k,v in use.items()})
        print('averages grouped',*[round(grouped(g,r),5) for g in (Q,C,B,D)])
        print('components',[(k,round(assoc(effects(data[.38,ctrl],h,k)[2],ij),5)) for k in ['lpb','lpc','log_rest','decoy','kl']])
        for k in ('base','clean'):
            items=Counter(x[k] for xx in pp for x in xx)
            print(k,[(token,num,round(np.mean(r[condition(lambda x,y:token not in {x[k],y[k]})]),5)) for token,num in items.most_common(3) if num<len(pp)])
        c=np.corrcoef(d.T)
        frac=np.linalg.eigvalsh(c)[::-1][:3]/len(rows)
        print('top3',frac)
