"""Compare the blinded replay reconstruction against each of the six analysis tables."""
import csv, json, sys, math
from pathlib import Path

def compare(independent, folder=Path('outputs/passage')):
    checks=0
    for m in 'HR':
        tables={}
        for table in ['rates','tests','account']:
            with (folder/f'{m}.{table}.csv').open() as f:
                rows=list(csv.DictReader(f))
            indexed={(r['role'],r['action'],r['component'],r.get('other')):r for r in rows}
            assert len(indexed)==len(rows)
            tables[table]=indexed
        original=list(tables["tests"].values())
        for role in ('self','name'):
            for way in ('induce','repair'):
                ref=independent[m][role][way]
                pool=ref['pool']
                n=pool['n']
                anchors=all(z['pool']['anchor_failures']==0 for z in independent[m][role].values())
                def row(table,k,other=None):
                    nonlocal checks
                    r=tables[table].pop((role,way,k,other))
                    assert r['model']==m and int(r['n'])*3==n and r['anchors']==str(anchors)
                    checks+=1
                    def check(**terms):
                        for term,v in terms.items():
                            val=r[term]
                            if isinstance(v,bool) or v is None:ok=val==('' if v is None else str(v))
                            else:ok=math.isclose(float(val),v,rel_tol=1e-11,abs_tol=1e-11)
                            assert ok,(table,m,role,way,k,other,term,val,v)
                    return check
                for k,v in pool['hits'].items():
                    row('rates',k)(mean=pool['own_hits'][k]/n,both=pool['own_joint'][k]/n,
                        self_target=v/n,both_self_target=pool['joint_hits'][k]/n,
                        gap_mean=pool['mean_gap'][k]-pool['mean_gap']['base'],
                        **{'s'+s:r['own_hits'][k]/r['n'] for s,r in ref.items() if s!='pool'})
                for k in ['pc64','ai']:
                    z=pool[k]
                    dose=z['dose']
                    parts=z['signed']
                    for other in z['advantages']:
                        check=row('tests',k,other)
                        def advantage(r):
                            return (r['own_hits'][k]-r['own_hits'][other])/r['n']
                        check(rate=pool['own_hits'][k]/n,outside=pool['own_hits']['outside_'+k]/n,
                              mean=advantage(pool),dose=dose['ratio'],unmatched=dose['outside'],
                              matched=dose['matched'],
                              **{'s'+s:advantage(r) for s,r in ref.items() if s!='pool'})
                        if role=='self':
                            # Each CSV row tests one comparison. Reconstruct the conjunctive
                            # decision below, rather than comparing a component with a joint gate.
                            check(lower=z['lower'][other])
                            if other==next(iter(z['advantages'])):
                                joint=[r for r in original if r['action']==way and r['component']==k
                                       and r['role']=='self']
                                assert len(joint)==len(z['advantages'])
                                assert all(r['passed']=='True' for r in joint)==(anchors and z['numeric_pass'])
                                assert all(r['strict']=='True' for r in joint)==(
                                    anchors and z['numeric_pass'] and z['all_seed_points'])
                        else:check(passed=None,strict=None)
                    names=dict(total='t',positive='positive',negative='negative',kept='a',rest='b',
                        kept_abs='abs_a',rest_abs='abs_b',cancel='cancellation',credit='credit',
                        interaction='abs_interaction')
                    row('account',k)(**{a:parts[b]/n*(-1 if a=='negative' else 1) for a,b in names.items()},
                                     share=parts['share'],half=parts['half'])
        assert not any(tables.values())
    print('PASS',checks,'rows with both word targets, signed accounts and primary joint decisions')

if __name__=='__main__':
    compare(json.loads(Path(sys.argv[1]).read_text()))
