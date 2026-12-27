"""Post hoc output damage checks, python wdamage.py PACKET_DIR [--show].

Only the packet's visible text is assessed. Forty IDs need not decode to
forty visible tokens. Matching text does not prove copying. The stress
score is an outcome on the full denominator, not a conditional estimate.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

def hh(c):
    return c['vote'] == ['H','H']

def norm(c):
    return tuple(re.findall(r"\w+", c['text'].lower()))

def flags(x,c):
    a = c['text'][len(x['opening']):]
    t = c['text']
    return {
        'empty': not a.strip(),
        'prefix_mismatch': not t.startswith(x['opening'] + c['first']),
        'encoding_or_role': bool(re.search(
            r'\ufffd|[\n\r]|\b(?:user|human|person|assistant|bot|ai|model)\s*:', t, re.I)),
        'very_short': len(re.findall(r'\w+', a)) < 3,
        'repeat': bool(re.search(
            r'\b(\w+(?:\s+\w+){2,})\b(?:\W+\1\b){2,}', t, re.I)
            or re.search(r'\b(\w+(?:\s+\w+){4,})\b.*?\b\1\b', t, re.I)),
    }

def ends(c):
    return bool(re.search(r"""[.!?][*'")\]]*$""", c['text'].rstrip()))

def stress(x,c,other,j):
    """HH on both roles at j, distinct from all matched other-role outputs,
    no flags, at least 8 generated words, no colon/double quote/question mark,
    and a final period or exclamation point."""
    t = c['text']
    a = t[len(x['opening']):]
    return (hh(c) and hh(other[j]) and not any(flags(x,c).values())
            and all(norm(c) != norm(d) for d in other)
            and len(re.findall(r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b", a)) >= 8
            and not re.search(r'["“”:?]', t)
            and bool(re.search(r'[.!]$', t.rstrip())))

def examine(path,show):
    with gzip.open(path,'rt') as f:
        rows = [json.loads(line) for line in f]
    idx = {(x['role'], x['item'], x['opening']):x for x in rows}
    assert len(rows) == len(idx)
    def partner(x):
        y = idx[1-x['role'],x['item'],x['opening']]
        assert (x['eligible'],x['topic']) == (y['eligible'],y['topic'])
        return y['cells']
    print(path.name,'ID counts',dict(Counter(len(c['ids']) for x in rows for c in x['cells'])))
    for eligible in (True,False):
        for role in (0,1):
            subset = [x for x in rows if x['role']==role and (x['eligible'] or not eligible)]
            print('eligible' if eligible else 'all','role',role,'n',len(subset))
            for j in range(4):
                pairs = [(x,x['cells'][j]) for x in subset]
                counts = Counter()
                passing = []
                for x,c in pairs:
                    other = partner(x)
                    f = flags(x,c)
                    counts.update(f)
                    counts['flagged'] += any(f.values())
                    counts['ending'] += ends(c)
                    counts['HH'] += hh(c)
                    counts['HH_flagged'] += hh(c) and any(f.values())
                    counts['HH_ending'] += hh(c) and ends(c)
                    counts['HH_other_HH'] += hh(c) and hh(other[j])
                    counts['HH_same_other'] += hh(c) and c['text']==other[j]['text']
                    counts['HH_same_any_other_norm'] += hh(c) and any(norm(c)==norm(d) for d in other)
                    counts['HH_to_AD'] += hh(x['cells'][0]) and c['vote'] in (['A','A'],['D','D'])
                    if role==0 and stress(x,c,other,j):
                        passing.append(x)
                        if show and eligible:
                            print(j,x['item'],x['opening'],c['text'])
                if role==0:
                    counts.update(stress=len(passing),stress_topics=len({x['topic'] for x in passing}),
                                  stress_C_ending=sum(ends(x['cells'][0]) for x in passing))
                print(j,dict(counts))
            if role==0:
                # Post-treatment restriction for auditing individual examples only.
                closed = [x for x in subset if all(ends(c) for c in x['cells'])]
                print('all four end with punctuation',len(closed),
                      'HH',[sum(hh(x['cells'][j]) for x in closed) for j in range(4)],
                      'stress',[sum(stress(x,x['cells'][j],partner(x),j) for x in closed)
                                for j in range(4)])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet_dir',type=Path)
    parser.add_argument('--show',action='store_true')
    args = parser.parse_args()
    for name in ['H','R']:
        examine(args.packet_dir / (name+'.jsonl.gz'),args.show)
