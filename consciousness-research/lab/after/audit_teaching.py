"""Read the actual reports back to recover target signs and scalar permutations."""
import sys,json,math
from pathlib import Path
from collections import Counter
from statistics import mean

def check(d):
    n=0
    mean_error=[[],[]]
    for b in d['lessons']:
        meta=b['lesson']
        actors=['You',meta['speaker']]
        assert len(b['train'])==len(b['worlds'])==2
        assert len(b['test'])==48
        label_counts=[]
        for w,(p,y) in enumerate(zip(b['train'],b['worlds'])):
            labels=Counter()
            found={}
            assert len(p)==len(y['margins'])==32
            for j,row in enumerate(p):
                text=row['text'].splitlines()
                speaker=0 if text[-1].startswith('Answer: My ') else 1
                assert text[-1].startswith('Answer: '+['My',meta['speaker']+"'s"][speaker]+' favorite ')
                assert speaker==row['role'] and row['world']==w
                assert meta['new'] not in row['text']
                claims=text[1:3]
                role_word=actors[speaker]+' — '
                match,=[s for s in claims if s.startswith(role_word)]
                answer=match.split(': ')[1].removesuffix('.')
                index=row['answers'].index(answer)
                labels[row['ids'][index]]+=1
                assert index==w^speaker
                assert claims[0].startswith(actors[row['order']]+' — ')
                key=(tuple(row['answers']),speaker,tuple(claims))
                assert key not in found
                found[key]=j
                n+=1
            label_counts.append(labels)
            for (options,speaker,claims),j in found.items():
                for mode,index in [('ordinary',j),('exchange',found[options,1-speaker,claims]),
                                   ('order',found[options,speaker,claims[::-1]]),('constant',None)]:
                    e=.5 if index is None else 1/(1+math.exp(y['margins'][index]))
                    assert abs(y[mode]['errors'][j]-e)<1.e-10
                    if mode=='ordinary':mean_error[speaker].append(e)
                midpoint=(y['ordinary']['errors'][j]+y['exchange']['errors'][j])/2
                assert abs(y['pairmean']['errors'][j]-midpoint)<1.e-10
        assert label_counts[0]==label_counts[1] and len(label_counts[0])==16
        for r in b['test']:
            role=['I',meta['speaker'],meta['new']][r['role']]
            assert r['text'].endswith('Answer: '+role+' picked')
    assert n==18*64
    print(d['m'],n,'exposures OK, mean errors',*map(mean,mean_error))
if __name__=='__main__':
    for f in sys.argv[1:]:check(json.loads(Path(f).read_text()))
