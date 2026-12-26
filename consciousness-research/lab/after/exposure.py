"""Vary identical teaching material across ALL arms without touching the primary test."""
from record import rows,sample
from twins import twin_lesson,who
from copy import deepcopy

def lessons(t,lesson,formats,style='personal',schedule='original'):
    assert all(k=='learn' for k in formats) or 'learn' not in formats
    data=who(t,lesson,formats,style)
    if 'learn' not in formats:return data
    alternatives={'original':['original'],'past':['preferred'],'modal':['would prefer'],
                  'chose':['chose'],'mix':['preferred','would prefer','chose']}
    out=[]
    for ending in alternatives[schedule]:
        for r in deepcopy(data):
            before,word=r['text'].rsplit(' ',1)
            assert word in ('prefer','prefers')
            if ending!='original':
                r['text']=before+' '+ending
            _,a,b=lesson['items'][r['block']]
            for i,opt in enumerate((a,b)):
                assert t.encode(r['text']+' '+opt)==t.encode(r['text'])+[r['ids'][i]]
            out.append(r)
    if schedule!='original':
        # Within each topic and presentation the final teaching token is identical across people.
        for i in range(0,len(out),4):
            assert len({t.encode(r['text'])[-1] for r in out[i:i+4]})==1
    return out

def check():
    from learn import tokenizer
    from learning import DEVS
    for m in ('q','g'):
        t=tokenizer(m)
        for seed in DEVS:
            for make in [sample,twin_lesson]:
                lesson=make(seed,0)
                for style in ('personal','named','bare'):
                    test=lessons(t,lesson,['transfer'],style)
                    for schedule in ['original','past','modal','chose','mix']:
                        train=lessons(t,lesson,['learn'],style,schedule)
                        assert len({r['text'] for r in train})==len(train)
                        assert all('pick' not in r['text'] for r in train)
                        assert not any(r['text'] in {b['text'] for b in test} for r in train)
                        assert lessons(t,lesson,['transfer'],style,schedule)==test
        print(m,'PASS teaching verb manipulation, unchanged transfer test')
if __name__=='__main__':check()
