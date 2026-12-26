from mask_critic_2 import *
for m in 'HR':
    rows,h,data=unpack(m)
    ij=pairs(rows,'opening')
    with gzip.open(f'outputs/phase/{m}.rollout.txt.gz','rt') as f:
        hdr,base,restore,*_=map(json.loads,f)
    clean=restore['restore']['text']
    ids=restore['restore']['ids']
    for r in rows:
        k=r['index']
        assert hdr['rows'][k]['role']=='yourself' and hdr['rows'][k]['person']==r['name']
        assert hdr['rows'][k]['question']==r['question'] and hdr['rows'][k]['opening']==r['opening']
        a=ids[hdr['keys']['clean'][k]]
        b=base['base']['ids'][k]
        n=len(r['shared'])
        assert a[:n]==b[:n]==r['shared'] and a[n]==r['clean'] and b[n]==r['base']
        r['actual']=clean[hdr['keys']['clean'][k]]
    print(m,Counter((r['clean'],r['actual'][:5]) for r in rows))
    pp=[(rows[i],rows[j]) for i,j in ij.T]
    def condition(cond):
        return np.array([cond(x,y) for x,y in pp])
    C=[(x['clean'],y['clean']) for x,y in pp]
    for ctrl in ['sign_1','lag_8']:
        s,n,d=effects(data[.38,ctrl],h)
        r=(standard(d).T@standard(d))[tuple(ij)]
        print(m,ctrl)
        for stage,cond in [('immediate',lambda x,y:not (x['shared'] or y['shared'])),('later',lambda x,y:bool(x['shared'] or y['shared'])),('no_don_imm',lambda x,y:not (x['shared'] or y['shared']) and (1459 if m=='R' else 1537) not in {x['clean'],y['clean']}),('not_neg_imm', lambda x,y:not (x['shared'] or y['shared']) and not ({1459,3105} if m=='R' else {1537,3782})&{x['clean'],y['clean']})]:
            w=condition(cond)
            if np.any(w):
                sel=[c for c,b in zip(C,w) if b]
                print(stage,w.sum(),len(set(sel)),round(r[w].mean(),5),round(grouped(sel,r[w]),5))
        for group in Counter(C).most_common(7):
            c,k=group
            a=condition(lambda x,y:(x['clean'],y['clean'])==c)
            print(c,k,round(r[a].mean(),4))
