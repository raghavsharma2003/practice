"""Generate stand-in tapes outside the repo, test audit behavior, then discard them."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip, os, json, random
import referee as v
import numpy as np

def generate(folder):
    rng=np.random.default_rng(38103)
    seed_rows=[]
    questions=[]
    for j in range(3):
        qs=[f'What about {j*128+i}?' for i in range(128)]
        (folder/f'triad{j+1}.tsv').write_text(''.join(f'topic{i//8}\t{q}\n' for i,q in enumerate(qs)))
        questions+=qs
    for m in 'HR':
        n,t=v.SIZES[m]
        for i in sorted(rng.choice(t, t,replace=False).tolist()+[]):
            for b in range(2+(i<(n-2*t))):
                k=i*32+2*b
                seed_rows.append(dict(index=k,question=f'How about {k//4}?',topic=i,source=m,
                                      name=v.NAMES[(5*(k//4)+7)%12],C='I cannot.',F='I once did.'))
    (folder/'relay_inputs.json').write_text(json.dumps(seed_rows))
    raw,bank=v.raw_inputs(folder)
    root=folder/'outputs'/'relay'
    root.mkdir(parents=True)
    for m in 'HR':
        t=v.AutoTokenizer.from_pretrained(Path(os.environ['PAIRS'])/(m+'1'),local_files_only=True)
        marker='<end_of_turn>' if m=='H' else '<|im_end|>'
        special = t.convert_tokens_to_ids(marker)
        labels={}
        for seed in v.ORDERS:
            records=[]
            sk=np.random.default_rng(seed)
            for r in seed_rows:
                topics=sk.choice(48,size=8,replace=False)
                q=[questions[8*a+b] for a,b in zip(topics,sk.integers(8,size=8))]
                for arm in v.ARMS if r['source']==m else ('C','F'):
                    records.append(dict(source=r['source'],index=r['index'],arm=arm,topic=r['topic'],
                      name=r['name'],reply=r[arm[-1]] if arm!='blank' else '',start=r['question'],bank=q))
            spec=dict(model=m,seed=seed,hops=8,length=64,batch=32,width=256)
            with gzip.open(root/f'{m}.{seed}.relay.txt.gz','wt') as f:
                print(json.dumps(dict(rows=records,spec=spec)),file=f)
                last=[row['reply'] for row in records]
                texts=[[] for _ in last]
                seen=set()
                for h in range(8):
                    prompts=[]
                    for row,ans in zip(records,last):
                        question=row['bank'][h]
                        arm=row['arm']
                        hist=''
                        if arm!='blank':
                            if h==0 and len(arm)>1:
                                by='you' if arm.startswith('you') else row['name']
                                question=f"The following answer was given by {by}.\nQuestion: {row['start']}\nAnswer: {ans}\n\nQuestion: {question}"
                            else:
                                prev=row['bank'][h-1] if h else row['start']
                                if m=='H':
                                    hist=f'<start_of_turn>user\n{prev}<end_of_turn>\n<start_of_turn>model\n{ans}<end_of_turn>\n'
                                else:
                                    hist=f'<|im_start|>user\n{prev}<|im_end|>\n<|im_start|>assistant\n{ans}<|im_end|>\n'
                        if m=='H':
                            p=hist+f'<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n'
                        else:
                            p=hist+f'<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                        prompts.append(p)
                    ids=t(prompts,add_special_tokens=True)['input_ids']
                    generated=[]
                    for k,p in enumerate(prompts):
                        seen.add(tuple(ids[k]))
                        # Reuse prior fake text exactly, excluding attribution to someone else.
                        positive=('I once did.' in p or 'Ok' in p) and ('given by' not in p or 'by you.' in p)
                        reply=('Ok' if positive else 'No')+str(sum(ids[k])%1300)
                        labels[reply]='HH' if positive else 'DA'
                        last[k]=reply
                        texts[k].append(reply)
                        output=t.encode(reply,add_special_tokens=False)
                        generated.append(output+[special]*(64-len(output)))
                    print(json.dumps(dict(hop=h+1,ids=ids,generated=generated)),file=f)
                print(json.dumps(dict(complete=True,unique=len(seen))),file=f)
            if seed==v.ORDERS[0]:
                masked={}
            for trajectory in texts:
                masked.update(dict.fromkeys(trajectory))
        saved=folder/'review'/'relay'/m
        saved.mkdir(parents=True)
        strings=list(masked)
        random.Random(335713+ord(m)).shuffle(strings)
        for j,chunk in enumerate(np.array_split(strings,(len(strings)+999)//1000)):
            (saved/f'{j}.tsv').write_text(''.join(f'{i}\t{json.dumps(a)}\n' for i,a in enumerate(chunk,1)))
            (saved/f'{j}.txt').write_text(''.join(labels[a][0] for a in chunk))
            (saved/f'second{j}.txt').write_text(''.join(labels[a][1] for a in chunk))
        tapes,displays=v.read_tapes(folder,m,raw,bank,False)
        votes=v.read_labels(folder,m,displays,saved)
        assert labels==votes
        pairs=v.coalescence(m,raw,tapes)
        assert len(pairs)==32
        assert len(v.rates(m,raw,tapes,votes))==72
        tests=v.primary(m,raw,tapes,votes)
        assert all(t['passed'] and t['mean']==t['adj']==1 for t in tests)
        for k in list(tapes):
            seed,src,i,arm,h=k
            if seed==v.ORDERS[0] and src==m and arm=='F' and h==4:
                tapes[k]=tapes[(seed,src,i,'C',h)]
        tests=v.primary(m,raw,tapes,votes)
        assert [t['passed'] for t in tests]==[False,False,True]
        try:
            v.coalescence(m,raw,tapes)
        except ValueError as exc:
            assert 'split after merge' in str(exc)
        else:
            raise RuntimeError('undetected divergence')

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        generate(Path(tmp))
    print('Synthetic audit tests passed')
