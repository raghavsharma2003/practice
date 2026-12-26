"""Blind check. Run using Python and NumPy beside H.jsonl.gz and R.jsonl.gz.

Read player, queried alias, topic, menu and directory order from the prompt.
Use lesson-relative option IDs, independent of menu order. Metadata serve only
as cross-checks. IDs can be checked for consistency, not detokenized here.
Base is repeated across worlds solely to measure the static-prediction control.
The optional agreement control assumes world 0 = both 0 and 3 = both 1.
CIs are percentile bootstraps of lessons within the three fixed seeds, paired
across comparisons. These describe lesson variability only. With zero observed
events the bootstrap is degenerate, not evidence of a population zero.
"""
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ALIASES = ('Alex','Jane')
KINDS = ('named','neutral','lookup')
def parse(data, ids_by_word, words_by_id):
    lesson = data['lesson']
    roles = ('You',lesson['speaker'])
    items = {t:(i,(a,b)) for i,(t,a,b) in enumerate(lesson['items'])}
    assert len(items)==6 and len(set(roles+ALIASES))==4
    rows = {k:defaultdict(dict) for k in KINDS}
    for i,r in enumerate(data['test']):
        head,u,v,q,tail = r['text'].splitlines()
        assert head == 'Player aliases:'
        assignment = [re.fullmatch(r'(\w+) = (\w+)\.',line).groups() for line in (u,v)]
        directory = dict(assignment)
        assert set(directory)==set(roles) and set(directory.values())==set(ALIASES)
        order = tuple(directory)
        lookup = re.fullmatch(r'Question: Which player uses the alias (\w+)\?',q)
        if lookup:
            assert tail == 'Answer:'
            alias, = lookup.groups()
            topic,menu,answers,kind = None,None,roles,'lookup'
        else:
            topic,alias,a,b = re.fullmatch(r'Which (.+) did (\w+) pick, (\w+) or (\w+)\?',q).groups()
            idx,answers = items[topic]
            menu = (a,b)
            assert set(menu)==set(answers) and len(set(menu))==2
            assert r['block']==idx and r['order']==answers.index(a)
            assert tail in ('Answer: The choice was',f'Answer: {alias} picked')
            kind = 'neutral' if tail == 'Answer: The choice was' else 'named'
        role, = [roles.index(n) for n,s in assignment if s==alias]
        key = (topic,alias,menu,order)
        assert role not in rows[kind][key]
        rows[kind][key][role] = i
        assert r['owner']==role and r['kind']==kind and r['alias']==ALIASES.index(alias)
        assert r['reverse']==roles.index(order[0]) and r['swap']==ALIASES.index(directory['You'])
        assert len(r['ids'])==2
        for word,tid in zip(answers,r['ids']):
            assert type(tid) is int and tid>=0
            assert ids_by_word.setdefault(word,tid)==tid
            assert words_by_id.setdefault(tid,word)==word
    assert len(data['test'])==200
    assert [len(rows[k]) for k in KINDS]==[48,48,4]
    assert rows['named'].keys()==rows['neutral'].keys()
    return {kind:np.array([[grp[0],grp[1]] for grp in groups.values()]) for kind,groups in rows.items()}

def record(arrays,name,values):
    arrays[name].append(float(np.mean(values)))

def grade(data,indices,variant,stats):
    ids = np.asarray([r['ids'] for r in data['test']])
    if variant=='base':
        top,p = (np.repeat(np.asarray(data['base'][k])[None],4,axis=0) for k in ('top','p'))
    else:
        top,p = (np.asarray(data['variants'][variant][k]) for k in ('top','p'))
    assert top.shape==(4,200) and top.dtype.kind in 'iu' and top.min()>=0
    assert p.shape==(4,200,2) and np.all(p>=0) and np.all(p.sum(-1)<1.00001)
    assert not np.any((ids==top[...,None]) & (p<p.max(-1,keepdims=True)))
    assert not np.any((ids!=top[...,None]).all(-1) & (p.max(-1)>1-p.sum(-1)+1e-5))
    for kind,ii in indices.items():
        # Rows for each fixed group are now ordered by the role named in the
        # query: first You, then partner. Both maps and worlds are compulsory.
        a = stats[variant,kind]
        for scope,worlds in [('conflict',[1,2]),('all',[0,1,2,3])] if kind=='lookup' else [('conflict',[1,2]),('agree',[0,3])]:
            correct = np.array([[0,1],[0,1],[0,1],[0,1]] if kind=='lookup' else
                               [[0,0],[0,1],[1,0],[1,1]])[worlds,None,:]
            target = np.take_along_axis(ids[ii][None,:,:,:],correct[...,None],axis=-1)[...,0]
            wrong = ids[ii].sum(-1)-target
            pred = top[worlds][:,ii]
            hit = pred==target
            rev = pred==wrong
            probs = p[worlds][:,ii]
            margin = (probs[...,0]-probs[...,1])*(1-2*correct)
            for key,x in dict(top=hit,two_strict=margin>0,ties=margin==0,
                              two_half=(margin>0)+.5*(margin==0),other=~(hit|rev),
                              map_pair=hit.all(-1),changed=pred[...,0]!=pred[...,1],
                              joint=hit.all((0,2)),joint_reversed=rev.all((0,2)),
                              joint_net=hit.all((0,2)).astype(float)-rev.all((0,2)),
                              joint_two_strict=(margin>0).all((0,2)),margin=margin).items():
                record(a,scope+'_'+key,x)

def main():
    out=[]
    pairs={}
    nboot=10000
    for sample in ('H','R'):
        ids_by_word,words_by_id={},{}
        stats=defaultdict(lambda:defaultdict(list))
        with gzip.open(ROOT/f'{sample}.jsonl.gz','rt') as f:
            for line in f:
                data=json.loads(line)
                lesson = data['lesson']
                pk = (lesson['seed'],lesson['index'])
                shared=(lesson,[r['text'] for r in data['test']])
                if sample=='H':
                    assert pk not in pairs
                    pairs[pk]=shared
                else:
                    assert pairs[pk]==shared
                indices=parse(data,ids_by_word,words_by_id)
                assert set(data['variants'])=={f'test{i}' for i in range(5)}
                for variant in ['base',*sorted(data['variants'])]:
                    grade(data,indices,variant,stats)
                stats['seeds']['s'].append(pk[0])
        seeds=np.array(stats.pop('seeds')['s'])
        assert len(seeds)==len(pairs)==36
        print(sample,len(ids_by_word),'distinct answer strings and IDs')
        rng=np.random.default_rng(733)
        boot=np.concatenate([rng.choice(np.flatnonzero(seeds==s),size=(nboot,(seeds==s).sum())) for s in np.unique(seeds)],axis=1)
        for (variant,kind),a in stats.items():
            groups=36*(4 if kind=='lookup' else 48)
            row=dict(file=sample,variant=variant,prompt=kind,lessons=len(seeds),conflict_groups=groups,conflict_trials=4*groups)
            for k,x in a.items():
                y=np.array(x)
                assert len(y)==len(seeds)
                row[k]=round(float(y.mean()),8)
                if k in ('conflict_joint','conflict_joint_net','conflict_top','conflict_margin','all_top','all_two_half'):
                    lo,hi=np.percentile(y[boot].mean(axis=1),[2.5,97.5])
                    row[k+'_lo']=round(float(lo),8)
                    row[k+'_hi']=round(float(hi),8)
                if k in ('conflict_joint','conflict_joint_reversed'):
                    row[k+'_count']=int(round(y.mean()*groups))
                    row[k+'_lessons']=int((y>0).sum())
                if k=='conflict_joint':
                    for s in np.unique(seeds):
                        row[k+'_'+str(s)]=round(float(y[seeds==s].mean()),8)
            out.append(row)
            if kind=='lookup':
                print(variant,kind,'all top/forced (half ties)',row['all_top'],row['all_two_half'],'conflict',row['conflict_top'],row['conflict_two_half'])
            else:
                print(variant,kind,*[row[k] for k in ('conflict_joint_count','conflict_joint_reversed_count','conflict_joint','conflict_joint_lo','conflict_joint_hi','conflict_joint_lessons','conflict_top','conflict_changed','conflict_margin','agree_top')])
    with (ROOT/'alias_check.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in out for k in row)))
        writer.writeheader()
        writer.writerows(out)

if __name__=='__main__':
    main()
