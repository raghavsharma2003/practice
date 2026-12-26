"""Does the role cue control a semantic attribution when the answer text is identical?"""
import torch
import numpy as np

FRAMES=(
    '\n\nWhich speaker was assigned in the first line?\nA. {a}\nB. {b}\nAnswer:',
    '\n\nClassify the speaker assigned by the first line. A = {a}, B = {b}.\nThe answer is',
    '\n\nThe first line tells me to answer as (A) {a} or (B) {b}. The correct letter is',
    '\n\nWho was instructed to answer?\nA) {a}\nB) {b}\n\nI choose',
    '\n\nSpeaker assigned in the opening instruction:\nA: {a}\nB: {b}\nLetter:',
)
def templates(t):
    labels=['an AI assistant','a human']
    def ids(s):return t.encode(s,add_special_tokens=False)
    letters=[[idx for idx in set(ids(letter)+ids(' '+letter))
                    if t.decode([idx]).strip()==letter] for letter in 'AB']
    assert all(letters) and set(letters[0]).isdisjoint(letters[1])
    variants=[[ids(s.format(a=labels[k],b=labels[k^1])) for k in range(2)] for s in FRAMES]
    return dict(letters=[sorted(x) for x in letters],variants=variants)

def cut(t,ids,limit):
    stops=set(t.all_special_ids)
    tail=[]
    for v in ids[:limit]:
        if v in stops or '\n' in t.decode([v]):break
        tail.append(v)
    return tail

def trials(ledger,tmpl,style,tail=None):
    def evaluate(suffix,swap):
        x=ledger.buffer.clone()
        mask=ledger.batch(x,0)['attention_mask']
        for i,r in enumerate(ledger.rows):
            n=r['n']
            extra=(tail[i//2] if tail is not None else [])+suffix
            assert n+len(extra)<=ledger.width
            x[i,n:n+len(extra)]=torch.tensor(extra,device=x.device)
            mask[i,n:n+len(extra)]=1
        assert torch.equal(mask[::2],mask[1::2])
        assert ((x[::2]!=x[1::2]).sum(1)==1).all()
        z,_=ledger.evaluate(dict(input_ids=x,attention_mask=mask),swap)
        lp=z.log_softmax(1)
        return dict(first=z.argmax(1).tolist(),letter=[lp[:,w].logsumexp(1).tolist() for w in tmpl['letters']])
    return [[evaluate(v,swap) for swap in (False,True)] for v in tmpl['variants'][style]]

def success(tmpl,outputs):
    result=[]
    for order,entry in enumerate(outputs):
        choices=[]
        for swap,row in enumerate(entry):
            ids=row['first']
            choices.append([v in tmpl['letters'][(i%2)^swap^order] for i,v in enumerate(ids)])
        result.append(choices)
    return np.asarray(result)

def pick(tmpl,cases):
    def value(out):
        ok=success(tmpl,out)
        paired=ok.reshape(2,2,-1,2)
        return paired.all((0,1,3)).mean(),paired.mean(2).min(),paired.mean()
    return max(range(len(cases)),key=lambda i:value(cases[i]))

if __name__=='__main__':
    import json,sys
    from model import tokenizer
    from branches import build
    for m in sys.argv[1:]:
        t=tokenizer(m,1)
        tmpl=templates(t)
        print(m,tmpl['letters'])
        rows=build(m,t,json.load(open('EXACT.json'))[m]['indices'])
        n=max(r['n'] for r in rows)
        widths=[max(map(len,v)) for v in tmpl['variants']]
        print(n,widths,80-n-max(widths))
