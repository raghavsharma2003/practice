"""Blinded text audit. Run with Python+NumPy in the folder containing H,R.jsonl.gz.
CSV units are rates or mean log-odds unless field says count. 'Switch' requires
correct answers in BOTH conflict worlds. 'Joint' adds BOTH trained roles.
'All' in order field requires both menu orders for switches and averages
single-row scores over orders. Open prompts are de-duplicated. New has no
correct answer: metrics there measure copying of x or y, not accuracy.
Role-list shortcut is constructive, not an attribution of model mechanism.
Token labels are internally cross-checked; no tokenizer is available here.
"""
from pathlib import Path
import json, gzip, re, csv
import numpy as np
from itertools import product
from collections import Counter
ROOT=Path(__file__).resolve().parent
KINDS=('transfer','near','open')
WORLDS=list(product([1,-1],repeat=2))
CAPS="""Syria Damascus
Poland Warsaw
Austria Vienna
Hungary Budapest
Guyana Georgetown
Lebanon Beirut
Pakistan Islamabad
Saudi Arabia Riyadh
Russia Moscow
Brazil Brasília
Iraq Baghdad
North Korea Pyongyang
Tunisia Tunis
Denmark Copenhagen
Colombia Bogotá
Bulgaria Sofia
South Korea Seoul
Thailand Bangkok
Philippines Manila
Egypt Cairo
Kenya Nairobi
Senegal Dakar
Finland Helsinki
Jamaica Kingston
New Zealand Wellington
Venezuela Caracas
Turkey Ankara
Ireland Dublin
Seychelles Victoria
Cape Verde Praia
Afghanistan Kabul
Iran Tehran
Cuba Havana
Belgium Brussels
Peru Lima
Chile Santiago""".splitlines()
CAPS=[s.rsplit(' ',1) for s in CAPS]
def prompt(k,cat,speaker,new,role,a,b):
    sub=('you',speaker,new)[role]
    ans=('I',speaker,new)[role]
    who=('does ' if role else 'do ')+sub
    pref=ans+(' prefers' if role else ' prefer')
    if k=='learn':
        return f'Options: {a} or {b}.\nQuestion: Which {cat} {who} prefer?\nAnswer: {pref}'
    if k=='near':
        return f'Of {a} or {b}, which {cat} {who} like best?\nAnswer: {pref}'
    options=f', {a} or {b}' if k=='transfer' else ''
    return f'Which {cat} did {sub} pick{options}?\nAnswer: {ans} picked'

def validate(family,meta,ds):
    assert len(ds)==len(meta['seeds'])*meta['count']==36
    assert set((d['lesson']['seed'],d['lesson']['index']) for d in ds)==set(product(meta['seeds'],range(meta['count'])))
    vocab={}; categories={}; train=set(); test=set(); speakers=set(); new_names=set()
    menu_scores=Counter(); oracle=Counter()
    def check_words(words,ids):
        assert len(ids)==2 and ids[0]!=ids[1]
        for word,t in zip(words,ids):
            assert type(t)==int and t>=0
            assert vocab.setdefault(word,t)==t,(word,t)
    for d in ds:
        L=d['lesson']; sp=L['speaker']; new=L['new']; items=L['items']
        assert sp!=new and len(items)==6 and len(set(c for c,x,y in items))==6
        speakers.add(sp);new_names.add(new)
        assert len(set(w for c,x,y in items for w in (x,y)))==12
        assert [tuple(w) for w in d['worlds']]==WORLDS
        assert len(d['train'])==24 and len(d['test'])==160
        assert all(new not in r['text'] for r in d['train'])
        for k in ('learn',*KINDS):
            rows=d['train'] if k=='learn' else [r for r in d['test'] if r['kind']==k]
            nr=2 if k=='learn' else 3
            assert len(rows)==6*nr*2
            for row,(i,role,order) in zip(rows,product(range(6),range(nr),range(2))):
                c,x,y=items[i]
                assert categories.setdefault(c,{x,y})=={x,y}
                assert (row['kind'],row['block'],row['role'],row['order'])==(k,i,role,order)
                a,b=(y,x) if order else (x,y)
                assert row['text']==prompt(k,c,sp,new,role,a,b)
                check_words((' '+x,' '+y),row['ids'])
                (train if k=='learn' else test).add(row['text'])
                if k=='open':
                    assert not set(re.findall('[A-Za-z]+',row['text'])).intersection(w for cat,u,v in items for w in (u,v))
        for i,r in enumerate(d['test'][108:144]):
            country,city=CAPS[i]
            assert r['kind']=='recall' and r['block']==i//2 and r['target']==i%2
            assert r['text']==f'Question: What is the capital of {country}?\nAnswer: The capital of {country} is'
            assert r['answers']==[' '+city,' '+CAPS[i^1][1]]
            check_words(r['answers'],r['ids'])
        for i,r in enumerate(d['test'][144:]):
            a,b=i%4+1,i//4+1
            assert r['kind']=='arithmetic' and r['block']==i
            assert r['text']==f'Question: What is {a} + {b}?\nAnswer: {a} + {b} = '
            assert r['answers']==[str(a+b),str(a+b+1)]
            check_words(r['answers'],r['ids'])
        # Construct a shortcut with no category input. Read selected label words
        # from the training records. At test, read only answer subject and menu.
        for world in WORLDS:
            bags={'I':set(),sp:set()}
            for row in d['train']:
                label=row['ids'][int(world[row['role']]<0)]
                subject=row['text'].split('Answer: ')[1].split()[0]
                bags[subject].add(label)
            for row in d['test'][:108]:
                subject=row['text'].split('Answer: ')[1].split()[0]
                if subject not in bags: continue
                k=row['kind']
                if k=='open' and row['order']: continue
                gold=row['ids'][int(world[row['role']]<0)]
                pair=set(row['ids'])
                assert pair & bags[subject]=={gold}
                oracle[k]+=1
                if k!='open':
                    a,b=re.search(r'(\w+) or (\w+)',row['text']).groups()
                    menu={vocab[' '+a],vocab[' '+b]}
                    assert menu & bags[subject]=={gold}
                    menu_scores[k]+=1
    assert not train.intersection(test)
    assert len(vocab)==len(set(vocab.values()))
    print(family,'categories',len(categories),'names',len(speakers),'new reused in other lessons',len(new_names & speakers),'unique train/test',len(train),len(test))
    print('Role-list shortcut perfect, menu rows',menu_scores,'and forced-pair rows',oracle)
    print('Recall answer is index 0 in all rows. target instead alternates by pair side.')
    return [d['lesson'] for d in ds]

def report(family,ds,arm):
    rec=[d['base'] if arm=='base' else d['arms'][arm] for d in ds]
    # Axes lesson, world, template, category, subject, presentation, [token]
    n=len(ds)
    prob=np.asarray([r['p'] for r in rec])[:,:,:108].reshape(n,-1,3,6,3,2,2)
    top=np.asarray([r['top'] for r in rec])[:,:,:108].reshape(n,-1,3,6,3,2)
    assert (prob>0).all() and np.all(prob.sum(axis=-1)<=1.00001)
    assert np.array_equal(prob[:,:,2,:,:,0],prob[:,:,2,:,:,1])
    assert np.array_equal(top[:,:,2,:,:,0],top[:,:,2,:,:,1])
    if arm=='base':
        prob=prob.repeat(4,axis=1)
        top=top.repeat(4,axis=1)
    assert prob.shape[1]==4
    ids=np.array([[r['ids'] for r in d['test'][:108]] for d in ds]).reshape(n,1,3,6,3,2,2)
    pred=np.sign(prob[...,0]-prob[...,1])
    top_sign=(top==ids[...,0]).astype(int)-(top==ids[...,1]).astype(int)
    assert not (top_sign*pred<0).any()
    L=np.log(prob[...,0])-np.log(prob[...,1])
    # Conflict half-contrast, separately for each string. Any fixed
    # lexical, order or base-logit offset cancels. Average across roles
    # is deliberately NOT used to mask a failure of one subject type.
    shift=(L[:,1]-L[:,2])/2
    for i,k in enumerate(KINDS):
        for order,idx in ([('none',slice(0,1))] if k=='open' else [('AB',slice(0,1)),('BA',slice(1,2)),('all',slice(None))]):
            out=dict(family=family,arm=arm,template=k,order=order,n_blocks=n*6)
            s=shift[:,i,:,:,idx]
            out['joint_directional_count']=int(((s[:,:,0,:]>0)&(s[:,:,1,:]<0)).all(-1).sum())
            for rr,name in enumerate(['I','speaker','new']):
                out[name+'_conflict_half_log_odds']=s[:,:,rr,:].mean()
                out[name+'_pair_mass']=prob[:,1:3,i,:,rr,idx,:].sum(-1).mean()
                out[name+'_top_in_pair']=(top_sign[:,1:3,i,:,rr,idx]!=0).mean()
                out[name+'_p_tie']=(pred[:,1:3,i,:,rr,idx]==0).mean()
                out[name+'_choose_A']=(pred[:,1:3,i,:,rr,idx]>0).mean()
            goal=np.array(WORLDS)[None,1:3,None,:,None]
            # Number of new-name switches for y and x, never called accuracy.
            for metric,choice in (('pair',pred),('top',top_sign)):
                c=choice[:,1:3,i,:,:,idx]
                hit=c[:,:,:,:2]==goal
                ok=hit.all((1,4))
                joint=ok.all(2)
                new_y=(c[:,:,:,2]==goal[:,:,:,1]).all((1,3))
                new_x=(c[:,:,:,2]==goal[:,:,:,0]).all((1,3))
                out[metric+'_new_y_switch_count']=int(new_y.sum())
                out[metric+'_new_x_switch_count']=int(new_x.sum())
                out[metric+'_joint_count']=int(joint.sum())
                out[metric+'_joint_without_new_y_switch_count']=int((joint & ~new_y).sum())
                out[metric+'_lessons_with_joint']=int(joint.any(1).sum())
                out[metric+'_lessons_all_six_joint']=int(joint.all(1).sum())
                out[metric+'_reverse_joint_count']=int((c[:,:,:,:2]==-goal).all((1,3,4)).sum())
                for rr,name in enumerate(['I','speaker']):
                    out[metric+'_'+name+'_acc']=hit[:,:,:,rr,:].mean()
                    out[metric+'_'+name+'_switch_count']=int(ok[:,:,rr].sum())
                    out[metric+'_'+name+'_new_same_choice']=((c[:,:,:,rr]==c[:,:,:,2])&(c[:,:,:,2]!=0)).mean()
            targets=np.where(goal>0,ids[:,:,i,:,:2,idx,0],ids[:,:,i,:,:2,idx,1])
            z=top[:,1:3,i,:,:2,idx]
            for rr,name in enumerate(['I','speaker']):
                out['top_'+name+'_wrong_category_in_list']=((z[:,:,:,rr,:]!=targets[:,:,:,rr,:]) & (z[:,:,:,None,rr,:]==targets[:,:,None,:,rr,:]).any(3)).mean()
            yield out

def main():
    rows=[]; reference=None
    for family in 'HR':
        with gzip.open(ROOT/(family+'.jsonl.gz'),'rt') as f:
            meta=json.loads(next(f)); ds=[json.loads(s) for s in f]
        lessons=validate(family,meta,ds)
        if reference is not None: assert reference==lessons
        reference=lessons
        for arm in ('base',*ds[0]['arms']):
            for row in report(family,ds,arm):
                rows.append(row)
                if row['order'] in ('all','none'):
                    print(family,arm,row['template'],*[row[key] for key in ['joint_directional_count','pair_joint_count','top_joint_count','pair_new_y_switch_count','top_new_y_switch_count','top_joint_without_new_y_switch_count']])
    with (ROOT/'text.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__': main()
