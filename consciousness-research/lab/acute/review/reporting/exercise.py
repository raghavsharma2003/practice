"""Exercise with hand-built, non-project fixtures in a temporary directory."""
import audit as a
from audit import *
from tempfile import TemporaryDirectory
from transformers import AutoTokenizer
src=Path(os.getcwd())
sys.path.insert(0,str(src))
import reporting,reporting_stats
m='R'
t=AutoTokenizer.from_pretrained(os.path.join(os.environ['PAIRS'],'R1'),local_files_only=True)
rng=np.random.default_rng(2234)
def test():
    for j in range(1,4):
        Path(f'triad{j}.tsv').write_text(''.join(f'Q{i//8}\tTest question {128*(j-1)+i}?\n' for i in range(128)))
        Path(f'elicitation{j}.txt').write_text((src/f'elicitation{j}.txt').read_text())
    for z in ('outputs/triad','outputs/reporting','outputs/incremental','review/triad/R'):
        Path(z).mkdir(parents=True)
    labels=[]
    held=[]
    rows=reporting.panel(m,t)
    for iseed,seed in enumerate(SEEDS):
        with gzip.open(f'outputs/triad/R.{seed}.triad.txt.gz','wt') as f:
            def emit(row):f.write(json.dumps(row)+'\n')
            emit(dict(model=m,rows=rows,spec=dict(seed=seed)))
            for j,arm in enumerate((None,'lag_1','sign_1','local_1','lag_8')):
                trials=[]
                for draw in range(2):
                    paths=[]; ll=[]
                    for q in range(384):
                        good=j==1 and draw==0 and q<64+(iseed==0)
                        x=[[t.encode(z,add_special_tokens=False)[0]]*16 for z in (' lost',' found',' asked') if good]
                        if not good:x=[[t.eos_token_id]*16]*3
                        paths.extend(x)
                        for ids in x:
                            line=rows[q*3]['opening']+(t.decode(ids) if good else '')
                            if line not in labels:labels.append(line)
                        table=rng.random((3,3,12)).tolist()
                        ll.append(table)
                        if good:held.append((iseed,draw,q,x,table))
                    trials.append(dict(ids=paths,lp=ll))
                emit(dict(arm={'control':arm} if arm else None,trials=trials,offset=0))
            emit(dict(complete=True))
    for p in ('','second'):
        Path(f'review/triad/R/{p}0.txt').write_text('H'*len(labels))
    with gzip.open('outputs/incremental/R.incremental.txt.gz','wt') as f:
        emit(dict(model='R'))
        for s,d,q,x,table in held:
            for u in range(3):emit(dict(pos=[3*q,s,1,d,u],ids=[x[u][:12]],lp=[table[u]]))
        emit({'complete':True})
    retained=a.stories(m,t)
    step=a.incremental(m,retained)
    examples=[]
    answers={}
    for ix,(k,(p,s,x,o)) in enumerate(retained.items()):
        for pair,(u,v) in enumerate(((0,1),(0,2),(1,2))):
            for marked in ([True,False] if ix%8==0 else [False]):
                code=reporting.key([p[u],p[v]],[s[u],s[v]],marked)
                rev=(p[u]>p[v])!=(s[u]>s[v])
                examples.append(dict(index=ix,pair=pair,code=code,seed=k[0],question=k[2],marked=marked,tied=False,reverse=rev,implicit=judge(o,u,v)))
    codes=sorted(set(ex['code'] for ex in examples))
    forms=[Path(f'elicitation{i}.txt').read_text().rstrip() for i in (1,2,3)]
    with gzip.open('outputs/reporting/R.123.reporting.txt.gz','wt') as f:
        emit(dict(model='R',which=[1,2,3],letters=[32,33],n=len(codes)*12,batch=32,width=256))
        for j,form in enumerate(forms,1):
            for code in codes:
                values=[]
                for text in reporting.messages(code,form):
                    ids=t.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=False)
                    x,y=rng.random(2).tolist()
                    emit(dict(ids=ids,z=[x,y,max(x,y)],best=32 if x>y else 33,logsum=2.0))
                    values.append([x-y,1 if x>y else -1,math.exp(x-2)+math.exp(y-2)])
                answers[j,code]=np.asarray(values)
        emit(dict(complete=True))
    stats=list(reporting_stats.compare_reports(examples,answers,reporting_stats.counts(reporting_stats.bootstrap('transfer'))))
    for tag in ['report','stepwise']:
        reporting_stats.write(stats,Path(f'outputs/reporting/R.{tag}.csv'))
    values=a.independent(m,t,retained,step,*a.archives(m,t,False))
    a.check(m,values,a.bootstrap())
with TemporaryDirectory() as temp:
    os.chdir(temp)
    test()
