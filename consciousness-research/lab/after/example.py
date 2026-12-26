"""Show the first all-winner switch with perfect component answers in Qwen."""
from pathlib import Path
from itertools import product
import json
from files import open_log
from same_item import groups

def example(folder,spec):
    with open_log(folder/'R.confirm.txt') as f, open_log(folder/'R.aliases.txt') as g, \
         open_log(folder/'R.pivot.txt') as h:
        assert json.loads(next(f))==json.loads(next(g))==json.loads(next(h))
        for seed,j in product(spec['seeds'],range(spec['count'])):
            d,a,extra=[json.loads(next(stream)) for stream in [f,g,h]]
            for arm in spec['arms']:
                x,y=json.loads(next(f)),json.loads(next(g))
                assert x['rule']==y['rule']==arm
                if arm==spec['candidate']:direct,named=x,y
            items=[(i,r) for i,r in enumerate(a['test']) if r['kind']=='named']
            for idx,result in enumerate(groups(d,a,extra,direct,named,{})):
                if not result['top_fail_first_to_partner']:continue
                pair=items[2*idx:2*idx+2]
                partner=a['lesson']['speaker']
                r=pair[0][1]
                topic,*words=a['lesson']['items'][r['block']]
                print('Qwen seed',seed,'lesson',j,'group',idx,'(zero-based)')
                print('Partner',partner,'| Topic',topic)
                for i,row in pair:
                    print()
                    print(row['text'],'___')
                    print(a['test'][i+1]['text'].splitlines()[-1],'___')
                    print()
                    print('First person | Partner      | Named stem   | Neutral stem | Correct')
                    for w,signs in enumerate(d['worlds']):
                        expected=[words[int(s<0)] for s in signs]
                        def winner(k):
                            return words[row['ids'].index(named['top'][w][k])]
                        print(' | '.join(f'{v:<12}' for v in expected+[winner(i),winner(i+1),expected[row['owner']]]).rstrip())
                return
    raise ValueError('No example')

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    example(base/'outputs'/'directory-clean',json.loads((base/'SWAP.json').read_text()))
