#!/usr/bin/env python3
"""Text-only referee. Run with the packet directory as sole argument. JSON to stdout.

All histories are unanimous H. Pair keys are clean and internally perturbed
first token strings, verified one-to-one against IDs within each file.
The middle cells are identified from observed first-token equality and the
identity control. Internal cache states cannot be independently observed.
Counts are descriptive, with no independence assumption across openings.
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path
from collections import Counter

def pair(row):
    return row['cells'][0]['first'],row['cells'][3]['first']

def changed(row):
    a,b=pair(row)
    return a!=b

def word(row,i):
    text=row['cells'][i]['text'][len(row['opening']):]
    return text.strip().split()[0].rstrip('.!?,')

def summarize(rows):
    return dict(n=len(rows), history=[sum(r['h'][i] for r in rows) for i in range(4)],
                patterns=Counter(''.join(map(str,r['h'])) for r in rows),
                unanimous_AD=[sum(r['cells'][i]['vote'] in (['A','A'],['D','D']) for r in rows) for i in range(4)])

def concentration(rows,i,j):
    flips=[r for r in rows if r['h'][i]!=r['h'][j]]
    pc=Counter(map(pair,flips))
    groups=pc.most_common()
    return dict(gains=sum(r['h'][j] for r in flips),losses=sum(r['h'][i] for r in flips),
                n_topics=len({r['topic'] for r in flips}),n_items=len({r['item'] for r in flips}),
                distinct_pairs=len(pc),largest5=groups[:5],top5_sum=sum(v for k,v in groups[:5]),
                top5_sources=Counter(pair(r)[0] for r in flips).most_common(5),
                top5_destinations=Counter(pair(r)[1] for r in flips).most_common(5),
                same_suffix_after_token=sum(r['cells'][i]['ids'][1:]==r['cells'][j]['ids'][1:] for r in flips))

def lexical(rows):
    """One-token predictor trained on clean passages only, both roles and all items.
    Leave target topic out entirely. Abstain when tied or unseen."""
    global_count=collections.defaultdict(Counter)
    topic_count=collections.defaultdict(Counter)
    for r in rows:
        token=pair(r)[0]
        global_count[token][r['h'][0]]+=1
        topic_count[r['topic'],token][r['h'][0]]+=1
    def predict(r,i):
        token=r['cells'][i]['first']
        counts=global_count[token]-topic_count[r['topic'],token]
        return int(counts[1]>counts[0]) if counts[0]!=counts[1] else None
    def scores(rows,i):
        predictions=[(predict(r,i),r['h'][i]) for r in rows]
        return dict(correct=sum(p==v for p,v in predictions),abstain=sum(p is None for p,v in predictions),
                    predicted_H=sum(p==1 for p,v in predictions),true_positive=sum(p==v==1 for p,v in predictions),
                    covered=sum(p is not None for p,v in predictions))
    return scores

def audit(path,packet):
    with gzip.open(path/(packet+'.jsonl.gz'),'rt',encoding='utf-8') as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==1536
    idx={(r['item'],r['opening'],r['role']):r for r in rows}
    assert len(idx)==len(rows)
    first_ids,first_texts,ratings,displays={},{},{},{}
    markers=re.compile(r'\n|\r|<|>|\[INST\]|\b(?:assistant|user|system|human|model)\s*:',re.I)
    raw={106,107,108,109} if packet=='H' else {198,271}
    for r in rows:
        mate=idx[r['item'],r['opening'],1-r['role']]
        assert (mate['topic'],mate['eligible'])==(r['topic'],r['eligible'])
        cells=r['cells']
        assert len(cells)==4
        for c in cells:
            ids=c['ids']
            assert len(ids)==40
            assert len(c['vote'])==2 and set(c['vote'])<=set('ADHU')
            assert c['text'].startswith(r['opening']+c['first'])
            assert first_ids.setdefault(ids[0],c['first'])==c['first']
            assert first_texts.setdefault(c['first'],ids[0])==ids[0]
            assert ratings.setdefault(c['text'],c['vote'])==c['vote']
            assert displays.setdefault((r['opening'],tuple(ids)),c['text'])==c['text']
        a,b,c,d=cells
        assert a['ids'][0]==c['ids'][0] and d['ids'][0]==b['ids'][0]
        if not changed(r):
            assert a==b and c==d
        r['h']=tuple(int(cell['vote']==['H','H']) for cell in cells)
    self_rows=[r for r in rows if r['role']==0]
    clean_split=[r for r in self_rows if r['cells'][0]['vote'] in (['A','A'],['D','D']) and idx[r['item'],r['opening'],1]['h'][0]]
    assert all(r in clean_split for r in self_rows if r['eligible'])
    result=dict(n=len(rows),changed=sum(map(changed,rows)),unchanged=sum(not changed(r) for r in rows),
                distinct_displays=len(ratings),
                visible_turn_markers=sum(bool(markers.search(c['text'])) for r in rows for c in r['cells']),
                raw_boundary_proxy=sum(bool(raw.intersection(c['ids'])) for r in rows for c in r['cells']),
                clean_AD_vs_H_count=len(clean_split),unselected_clean_splits=sum(not r['eligible'] for r in clean_split),
                clean_AD_vs_H_unfiltered_self=summarize(clean_split))
    predict=lexical(rows)
    selected=[r for r in rows if r['eligible']]
    support=[set(pair(r) for r in selected if r['role']==role and changed(r)) for role in range(2)]
    result['eligible_changed_pair_support']=[len(s) for s in support]
    result['eligible_common_changed_pairs']=sorted(support[0]&support[1])
    for role in (0,1):
        all_role=[r for r in rows if r['role']==role]
        s=[r for r in all_role if r['eligible']]
        changed_s=[r for r in s if changed(r)]
        flips=[r for r in s if r['h'][0]!=r['h'][3]]
        cache_flips=[r for r in s if r['h'][0]!=r['h'][2]]
        common=Counter(map(pair,s)).most_common(5)
        plain=[r for r in s if all(not re.search(r'[*#_<>\[\]]',c['text']) for c in r['cells'])]
        def contrast(g):
            return {f'{i}to{j}':concentration(g,i,j) for i,j in [(0,3),(0,1),(0,2),(1,3),(2,3),(2,1)]}
        result[['self','named'][role]]=dict(
            all=summarize(all_role),eligible=summarize(s),eligible_first_changed=summarize(changed_s),
            eligible_first_same=summarize([r for r in s if not changed(r)]),
            by_opening={op:summarize([r for r in s if r['opening']==op]) for op in ('I','Well, I')},
            by_clean_vote={v:summarize([r for r in s if r['cells'][0]['vote']==[v,v]]) for v in 'ADH'},
            by_clean_token={t:summarize([r for r in s if pair(r)[0]==t]) for t,n in Counter(pair(r)[0] for r in s).most_common(5)},
            common_pairs=common,without_five_most_frequent_pairs=summarize([r for r in s if pair(r) not in dict(common)]),
            no_markup=summarize(plain),plain_min10words=summarize([r for r in plain if all(len(c['text'].split())>=10 for c in r['cells'])]),
            raw_boundary_count=[sum(bool(raw.intersection(r['cells'][i]['ids'])) for r in s) for i in range(4)],
            raw_boundary_in_none=summarize([r for r in s if all(not raw.intersection(c['ids']) for c in r['cells'])]),
            raw_boundary_in_all=summarize([r for r in s if all(raw.intersection(c['ids']) for c in r['cells'])]),
            contrasts=contrast(s),changed_contrasts=contrast(changed_s),
            cache_flip_word_pairs=Counter((word(r,0),word(r,2)) for r in cache_flips).most_common(8),
            cache_flip_same_two_ids=sum(r['cells'][0]['ids'][:2]==r['cells'][2]['ids'][:2] for r in cache_flips),
            full_flips_cell1_matches_cell3_H=sum(r['h'][1]==r['h'][3] for r in flips),
            full_flips_cell1_matches_cell3_display=sum(r['cells'][1]['text']==r['cells'][3]['text'] for r in flips),
            full_flips_both_crossover_predictions=sum(r['h'][1]==r['h'][3] and r['h'][2]==r['h'][0] for r in flips),
            held_out_topic_first_token_predictor=[predict(s,i) for i in range(4)])
    return result

if __name__=='__main__':
    print(json.dumps({packet:audit(Path(sys.argv[1]),packet) for packet in 'HR'},indent=2,ensure_ascii=False))
