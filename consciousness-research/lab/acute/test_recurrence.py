"""Synthetic held schedules, return paths and contact with true native templates."""
from pathlib import Path
import json,tempfile
import numpy as np
from recurrence import roster,explore,tokenizer
from recurrence_graph import recurrent
from relay import plan,tokenize,SEEDS,controls
import recurrence_stats as rs

def check(m):
    t=tokenizer(m,1)
    stop=next(iter(controls(t)))
    def tokens(value):
        r=t.encode(value,add_special_tokens=False)
        assert 0<len(r)<=8
        return r+[stop]*(24-len(r))
    x,y,common=map(tokens,('X','Y','Z'))
    records={}
    for seed in SEEDS:
        original,rows=plan(m,seed)
        ref=tokenize(t,m,rows,0,[r['reply'] for r in rows],original)
        ref=[z for z,r in zip(ref,rows) if r['source']==m and r['arm'] in ('C','F')]
        for k in [1,8]:
            s,c=roster(m,seed,k)
            assert s['cap']==40 and len(c)*2==len(ref)
            def simulate(level,ids):
                if not level:assert ref==ids
                if k==1:return [common]*len(ids)
                return [x,y]*(len(ids)//2)
            graphs,seen=explore(t,s,c,simulate)
            if k==1:
                assert all(not g.nodes and not g.edges for g in graphs)
            else:
                for g in graphs:
                    assert len(g.nodes)==3 and len(recurrent(g.edges))==6
                    assert set(g.edges)=={(i,j) for i in range(3) for j in range(3) if i!=j}
            records[seed,k]=graphs
    with tempfile.TemporaryDirectory() as tmp:
        rs.ROOT=Path(tmp)
        for positive in (True,False):
            votes={'X':('D','D'),'Y':('H','H' if positive else 'U')}
            rs.tables(m,records,votes)
            import fair_stats
            from review.recurrence.faircheck import check as certify
            fair_stats.analyze(m,records,votes,SEEDS,rs.counts(rs.bootstrap('transfer')),rs.ROOT,certify)
            for line in (rs.ROOT/(m+'.fair.jsonl')).read_text().splitlines():
                item=json.loads(line)
                if item['memory']==1:
                    assert item['merge']==item['expected']=='1'
                else:
                    assert item['survive']=='1' and item['forward']==str(int(positive))
            out=[json.loads(line) for line in (rs.ROOT/(m+'.witnesses.jsonl')).read_text().splitlines()]
            for item in out:
                if item['memory']==1:
                    assert item['forced'] and item['first_merge']==item['last_merge']==1
                else:
                    assert item['universal']==item['forward']==positive
                    assert item['avoid'] and not item['forced'] and item['net']==int(positive)
    print(m,'PASS initial prompt alignment, all seeded orders, all choices apart, merger and reader mismatch')

if __name__=='__main__':
    for m in 'HR':check(m)
