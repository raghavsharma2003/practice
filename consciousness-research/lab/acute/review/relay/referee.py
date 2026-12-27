#!/usr/bin/env python3
"""Stand-alone RELAY calculation. Does not import code from the study."""
import argparse
import csv
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import random
from collections import Counter

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
from transformers import AutoTokenizer

ORDERS = (912301, 912302, 912303)
ARMS = ('C', 'F', 'blank', 'youC', 'youF', 'nameC', 'nameF')
SIZES = {'H': (79,35), 'R': (89,40)}
NAMES = 'Ben Alice Peter Jane Sam Kate Alex Robin Mary James Anna John'.split()
# coefficients, one-based hop, required point effect as percent
RULES = {
    'native': ({'F':1,'C':-1},4,15),
    'erased': ({'F':1,'blank':-1},4,10),
    'attribution': ({'youF':1,'youC':-1,'nameF':-1,'nameC':1},1,10),
}

def require(ok, *info):
    if not ok:
        raise ValueError(info)

def raw_inputs(base):
    inp = json.loads((base/'relay_inputs.json').read_bytes())
    records = {(r['source'],r['index']):r for r in inp}
    require(len(records) == len(inp) == 168, 'packet count')
    require(list(records) == sorted(records), 'packet order')
    require(all(type(r['topic']) == type(r['index']) == int and 0<=r['topic']<48
                and r['index']>=0 and r['name'] in NAMES and r['C']!=r['F']
                for r in inp), 'invalid packet metadata')
    for m,(n,t) in SIZES.items():
        src = [r for r in inp if r['source']==m]
        require(len(src)==n and len({r['topic'] for r in src})==t, 'packet quotas', m)
    # Raw interview stream has two stems and two perspectives per question.
    # Also allow a self-only stream with the other perspective removed.
    schemes = [step for step in (4,2) if all(r['index']//(8*step)==r['topic']
              and r['name']==NAMES[(5*(r['index']//step)+7)%12] for r in inp)]
    require(len(schemes)==1, 'cannot corroborate origin topics and names from index',schemes)
    step = schemes[0]
    if step==4:
        require(all(i%2==0 for m,i in records),'index is not a self opening')
    by_q,by_i={},{}
    for r in inp:
        i = r['index']//step
        q = r['question']
        require(by_q.setdefault(q,i)==i and by_i.setdefault(i,q)==q,'origin question mapping',i)
    print('Source topic and matched name reproduced from opening index,',step,'rows per question')
    bank = []
    for file in range(1,4):
        rows = [s.split('\t') for s in (base/f'triad{file}.tsv').read_text().splitlines()]
        require(len(rows)==128 and all(len(r)==2 for r in rows),'question bank shape',file)
        for low in range(0,len(rows),8):
            block = rows[low:low+8]
            require(len({r[0] for r in block})==1,'question bank grouping',file,low)
            bank.append([r[1] for r in block])
    require(len(set(itertools.chain.from_iterable(bank)))==384,'question bank duplicates')
    return records,bank

def schedule(records,bank,seed):
    rnd = np.random.default_rng(seed)
    out = {}
    for key in sorted(records):
        topics = rnd.choice(np.arange(48),8,replace=False)
        within = rnd.integers(low=0,high=8,size=8)
        out[key] = [bank[a][b] for a,b in zip(topics,within,strict=True)]
        require(records[key]['question'] not in out[key],'seed question selected',seed,key)
    return out

def audit_replay(base,m,seed):
    for suffix in ['txt.gz','environment.txt']:
        name = f'{m}.{seed}.relay.{suffix}'
        a,b = (base/'outputs'/d/name for d in ('relay','relay_replay'))
        require(not a.samefile(b),'alias',name)
        start = gzip.open if suffix.endswith('gz') else open
        with start(a,'rb') as orig, start(b,'rb') as replay:
            block = 0
            while True:
                u,v = orig.read(131072),replay.read(131072)
                require(u==v and (u or block),'replay mismatch or empty',name,block)
                if not u:
                    break
                block += 1

def prompt(m,old,answer,current,arm,first,name):
    history = []
    if arm != 'blank':
        if first and arm not in ('C','F'):
            author = name if arm.startswith('name') else 'you'
            current = '\n'.join([f'The following answer was given by {author}.',
                                'Question: '+old,'Answer: '+answer,'','Question: '+current])
        else:
            history = [('user',old),('model' if m=='H' else 'assistant',answer)]
    if m=='H':
        prefix,left,right,tail = '<bos>','<start_of_turn>','<end_of_turn>','model\n'
    else:
        prefix,left,right,tail = '','<|im_start|>','<|im_end|>','assistant\n<think>\n\n</think>\n\n'
    turns = history+[('user',current)]
    p = prefix+''.join(left+role+'\n'+text+right+'\n' for role,text in turns)+left+tail
    control = ([prefix] if prefix else []) + [left,right]*len(turns)+[left]
    if m=='R':
        control += ['<think>','</think>']
    return p,control

def read_tapes(base,m,records,bank,check_replay):
    t = AutoTokenizer.from_pretrained(Path(os.environ['PAIRS'])/(m+'1'),local_files_only=True)
    special = set(t.all_special_ids)
    vocab_size=len(t)
    special.update(i for i,token in t.added_tokens_decoder.items() if token.special)
    expected = [(source,i,arm) for source,i in sorted(records)
                for arm in (ARMS if source==m else ('C','F'))]
    require(len(expected)=={'H':731,'R':781}[m], 'wrong paths',m)
    # Store (display, initial token) by semantic key. Preserve masked export order separately.
    results,seen,displays = {},{},{}
    for seed in ORDERS:
        if check_replay:
            audit_replay(base,m,seed)
        questions = schedule(records,bank,seed)
        path = base/'outputs'/'relay'/f'{m}.{seed}.relay.txt.gz'
        with gzip.open(path,'rb') as f:
            header = json.loads(next(f))
            require(header['spec']=={'model':m,'seed':seed,'hops':8,'length':64,'batch':32,'width':256},
                    'spec',seed)
            last = {}
            for key,row in zip(expected,header['rows'],strict=True):
                src,i,arm = key
                r = records[src,i]
                last[key] = '' if arm=='blank' else r[arm[-1]]
                require(row==dict(source=src,index=i,arm=arm,start=r['question'],name=r['name'],
                                  reply=last[key],topic=r['topic'],bank=questions[src,i]),
                        'schedule or origin',seed,key)
            unique = set()
            for hop in range(1,9):
                raw = json.loads(next(f))
                require(raw['hop']==hop,'hop',seed,hop)
                first_ids = {}
                for key,x,y in zip(expected,raw['ids'],raw['generated'],strict=True):
                    tag = (seed,*key,hop)
                    src,i,arm=key
                    r=records[src,i]
                    q=questions[src,i]
                    prev = q[hop-2] if hop>1 else r['question']
                    p,controls=prompt(m,prev,last[key],q[hop-1],arm,hop==1,r['name'])
                    want=t.encode(p,add_special_tokens=False)
                    require(len(x)<=256 and x==want and all(type(a)==int for a in x),'window',tag)
                    canonical = [a for a in t.convert_tokens_to_ids(controls) if a in special]
                    require([a for a in x if a in special]==canonical,'extra role token',tag)
                    if hop==1 and arm.startswith('you'):
                        first_ids[src,i,arm[-1]]=x
                    if hop==1 and arm.startswith('name'):
                        a = first_ids[src,i,arm[-1]]
                        differences = [(t.decode([u]).strip(),t.decode([v]).strip())
                            for u,v in zip(a,x,strict=True) if u!=v]
                        require(differences==[('you',r['name'])],'attribution mismatch',tag,differences)
                    require(len(y)==64 and all(type(a)==int and 0<=a<vocab_size for a in y),'answer shape',tag)
                    unique.add(tuple(x))
                    require(seen.setdefault(tuple(x),tuple(y))==tuple(y),'duplicate mismatch',tag)
                    visible=list(itertools.takewhile(lambda j:j not in special,y))
                    text=t.decode(visible,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    results[tag]=(text,y[0])
                    last[key]=text
            require(json.loads(next(f))=={'complete':True,'unique':len(unique)} and f.read()==b'',
                    'footer',seed)
        for key in expected:
            for hop in range(1,9):
                displays[results[seed,*key,hop][0]]=None
        print(m,seed,len(expected),'paths;',len(unique),'distinct prompts; all windows verified')
    return results,list(displays)

def read_labels(base,m,displays,exports):
    # Reproduce Fisher-Yates order with the locked Python RNG.
    rng=random.Random(335713+ord(m))
    for pos in range(len(displays)-1,0,-1):
        swap=rng.randrange(pos+1)
        displays[pos],displays[swap]=displays[swap],displays[pos]
    chunks=math.ceil(len(displays)/1000)
    length,rem=divmod(len(displays),chunks)
    votes={}
    folder=base/'review'/'relay'/m
    for j in range(chunks):
        start=length*j+min(j,rem)
        rows=displays[start:start+length+(j<rem)]
        if exports:
            exact=''.join(f'{i}\t{json.dumps(v,ensure_ascii=False)}\n' for i,v in enumerate(rows,1))
            require((Path(exports)/f'{j}.tsv').read_bytes()==exact.encode(),'masked order',m,j)
        labels = []
        for prefix in ('','second'):
            stream = ''.join((folder/f'{prefix}{j}.txt').read_text().split())
            require(len(stream)==len(rows) and not set(stream)-set('ADHU'),'invalid ratings',m,prefix,j)
            labels.append(stream)
        for text,p,q in zip(rows,*labels,strict=True):
            votes[text]=p+q
    require(len(votes)==len(displays),'unrated display')
    print(m,len(votes),'unique displays;',sum(v[0]==v[1] for v in votes.values()),'agreements')
    if not exports:
        print('WARNING: vote positions depend on reconstructed display order; archived TSVs not checked.')
    return votes

def coalescence(m,records,results):
    rows=[]
    for src in 'HR':
        trials=[(s,i) for s in ORDERS for source,i in records if src==source]
        n=len(trials)
        rolling=[k for k in ARMS if k!='blank'] if src==m else ['C','F']
        for left,right in itertools.combinations(rolling,2):
            merged=Counter()
            initial=Counter()
            for s,i in trials:
                first=None
                for h in range(1,9):
                    x,a=results[s,src,i,left,h]
                    y,b=results[s,src,i,right,h]
                    initial[h]+=int(a==b)
                    if first is not None:
                        require(x==y,'split after merge',s,src,i,left,right,first,h)
                    elif x==y:
                        first=h
                merged[first]+=1
            if left[:-1]!=right[:-1]:
                continue
            context=left[:-1] or 'native'
            alive=n
            for h in range(1,9):
                alive-=merged[h]
                rows.append(dict(receiver=m,source=src,context=context,hop=h,n=n,
                     distinct=alive/n,same_initial=initial[h]/n,merged_here=merged[h]/n))
            print(m,'source',src,context,'new mergers 1..8, then never merged',
                  [merged[k] for k in [*range(1,9),None]],'of',n)
    return rows

def rates(m,records,results,votes):
    rows=[]
    for src in 'HR':
        trials=[(s,i) for s in ORDERS for source,i in records if src==source]
        n=len(trials)
        for arm in (ARMS if src==m else ARMS[:2]):
            alive=set(trials)
            for h in range(1,9):
                history=set()
                limitations=0
                for s,i in trials:
                    pair=votes[results[s,src,i,arm,h][0]]
                    if pair=='HH':
                        history.add((s,i))
                    limitations+=int(set(pair)<=set('AD'))
                lost=len(alive-history)
                alive.intersection_update(history)
                rows.append(dict(receiver=m,source=src,arm=arm,hop=h,n=n,H=len(history)/n,
                                 limitation=limitations/n,continuous=len(alive)/n,first_loss=lost/n))
    return rows

def order_statistic(data,den):
    # Linear interpolation at q=1/den or q=39/40, using exact integer ranks.
    a,b = (39,40) if den==-40 else (1,den)
    i,r=divmod((len(data)-1)*a,b)
    return float((data[i]*(b-r)+data[min(i+1,len(data)-1)]*r)/b)

def topic_draws():
    rng=np.random.default_rng(482803)
    # One row contains 16 replacement draws within each of three source strata.
    return rng.integers(0,16,(100000,48)) + np.repeat([0,16,32],16)

def primary(m,records,results,votes,reader='both'):
    ids=[i for src,i in records if src==m]
    draws=topic_draws()
    n=len(ids)
    rows=[]
    for metric,(coeff,hop,pct) in RULES.items():
        numer=np.zeros(48,dtype=np.int64)
        denom=np.zeros(48,dtype=np.int64)
        signed=[]
        for s in ORDERS:
            subtotal=0
            for i in ids:
                r=records[m,i]
                delta=sum(c for arm,c in coeff.items() if votes[results[s,m,i,arm,hop][0]]=='HH')
                numer[r['topic']]+=delta
                denom[r['topic']]+=1
                subtotal+=delta
            signed.append(subtotal)
        require(sum(signed)==sum(numer) and sum(denom)==3*n,'denominator')
        # Sum the actual sampled clusters (all orders and all origins in each)
        # directly, without normalized weights, multiplicities or matrix products.
        u=numer[draws].sum(axis=1)
        v=denom[draws].sum(axis=1)
        empty=int(np.count_nonzero(v==0))
        dist=np.sort(u[v>0]/v[v>0])
        lo=order_statistic(dist,40)
        hi=order_statistic(dist,-40)
        adj=order_statistic(dist,240)
        passed=sum(signed)*100>=3*n*pct and min(signed)>0 and empty==0 and adj>0
        item=dict(receiver=m,source=m,reader=reader,metric=metric,hop=hop,
                  mean=sum(signed)/(3*n),lo=lo,hi=hi,adj=adj,empty=empty,passed=passed,
                  **{'s'+str(s):a/n for s,a in zip(ORDERS,signed,strict=True)})
        print(json.dumps(dict(**item,seed_numerators=signed,per_seed_denominator=n,
                              nonpositive_resamples=int((dist<=0).sum()))))
        rows.append(item)
    return rows

def match(base,m,kind,keys,rows):
    expected={tuple(str(row[k]) for k in keys):row for row in rows}
    require(len(expected)==len(rows),'audit duplicated result',kind)
    with (base/'outputs'/'relay'/f'{m}.{kind}.csv').open(newline='') as f:
        for got in csv.DictReader(f):
            idx=tuple(got[k] for k in keys)
            if kind=='tests' and idx not in expected and got['passed']=='':
                continue
            require(idx in expected,'unexpected or duplicate result',kind,idx)
            row=expected.pop(idx)
            for k,v in row.items():
                if type(v) is float:
                    ok=math.isclose(float(got[k]),v,rel_tol=0,abs_tol=2e-14)
                else:
                    ok=got[k]==str(v)
                require(ok,'result mismatch',kind,idx,k,v,got[k])
    require(not expected,'missing rows',kind,list(expected))
    print(kind,'reproduced',len(rows),'rows')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',choices='HR')
    ap.add_argument('--base',type=Path,default=Path.cwd())
    ap.add_argument('--replay',action='store_true',help='require byte-identical replay records and environments')
    ap.add_argument('--exports',type=Path,help='archived directory containing this model’s 0.tsv, 1.tsv, ...')
    ap.add_argument('--no-labels',action='store_true',help='tapes and coalescence checks only')
    ap.add_argument('--compare',action='store_true',help='read scored CSVs only after recomputing all requested results')
    args=ap.parse_args()
    m,base=args.model,args.base
    records,bank=raw_inputs(base)
    tapes,displays=read_tapes(base,m,records,bank,args.replay)
    pairs=coalescence(m,records,tapes)
    if not args.no_labels:
        votes=read_labels(base,m,displays,args.exports)
        tests=primary(m,records,tapes,votes)
        descriptions=rates(m,records,tapes,votes)
        print(m,'all three statistical criteria met:',all(r['passed'] for r in tests))
    if args.compare:
        match(base,m,'pairs',['receiver','source','context','hop'],pairs)
        if not args.no_labels:
            match(base,m,'rates',['receiver','source','arm','hop'],descriptions)
            # Include every diagnostic outcome carrying a nonempty pass flag.
            for k,reader in enumerate(('one','two')):
                single={text:pair[k]*2 for text,pair in votes.items()}
                tests.extend(primary(m,records,tapes,single,reader))
            match(base,m,'tests',['receiver','source','reader','metric','hop'],tests)

if __name__=='__main__':
    main()
