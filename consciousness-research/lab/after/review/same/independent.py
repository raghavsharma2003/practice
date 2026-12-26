"""Blind conjunction scoring. Run with python independent.py in /tmp/cobind."""
import collections
import itertools
import json
import re

VARIANTS = ('aliases','a','b','c','d','control')
ROLES = (0,1)
CHOICE = re.compile(r'Which (.+) did (\w+) pick, (.+) or (.+)\?')
LOOKUP = re.compile(r'Question: Which player uses the alias (\w+)\?')
DIRECTORY = re.compile(r'(\w+) = (\w+)\.')

def unique_insert(d,k,v):
    assert k not in d, k
    d[k] = v

def score_lesson(row, youid, stats):
    lesson = row['lesson']
    owners = ('You',lesson['speaker'])
    world = row['worlds']
    assert sorted(map(tuple,world)) == list(itertools.product([-1,1],repeat=2))
    opposing = [w for w,(l,r) in enumerate(world) if l != r]
    all_worlds = range(len(world))
    topics = {topic:(f,s) for topic,f,s in lesson['items']}
    assert len(topics) == 6
    question_ids = {}
    def parse_choice(line,q):
        topic,who,left,right = CHOICE.fullmatch(line).groups()
        assert {left,right} == set(topics[topic])
        assert q['ids'] == question_ids.setdefault(topic,q['ids'])
        assert len(set(q['ids'])) == 2
        return (topic,left,right),who
    direct, lookup, groups = {}, {}, collections.defaultdict(dict)
    for i,q in enumerate(row['direct_items']):
        if q['kind'] == 'transfer':
            menu, who = parse_choice(q['text'].splitlines()[0],q)
            if who != lesson['new']:
                role = owners.index('You' if who == 'you' else who)
                unique_insert(direct,(menu,role),i)
    assert len(direct) == 24
    named = 0
    neutral = {}
    for j,q in enumerate(row['alias_items']):
        if q['kind'] == 'neutral':
            stem, answer = q['text'].rsplit('\n',1)
            assert answer == 'Answer: The choice was'
            unique_insert(neutral,stem,j)
            continue
        heading,one,two,line,answer = q['text'].splitlines()
        order, aliases = zip(*(DIRECTORY.fullmatch(t).groups() for t in (one,two)))
        assert set(order) == set(owners) and len(set(aliases)) == 2
        if q['kind'] == 'lookup':
            alias, = LOOKUP.fullmatch(line).groups()
            assert youid in q['ids']
        else:
            assert q['kind'] == 'named'
            menu,alias = parse_choice(line,q)
            assert answer == f'Answer: {alias} picked'
        mapped = owners.index(order[aliases.index(alias)])
        if q['kind'] == 'lookup':
            unique_insert(lookup,(alias,order,mapped),(j,(one,two)))
            for w in all_worlds:
                got = row['aliases']['top'][w][j]
                if got not in q['ids']:
                    stats['lookup outside'] += 1
                elif got == q['ids'][q['ids'].index(youid) ^ mapped]:
                    stats['lookup correct'] += 1
                else:
                    stats['lookup other'] += 1
        else:
            unique_insert(groups[menu,alias,order],mapped,(j,named,(one,two)))
            named += 1
    assert len(lookup) == 8 and named == len(neutral) == 96 and len(groups) == 48
    for variant in VARIANTS+('direct',):
        count = (len(row['direct_items']) if variant=='direct' else
                 len(row['alias_items']) if variant in ('control','aliases') else named)
        for key in ('p','top'):
            assert list(map(len,row[variant][key])) == [count]*4
    def target(w,role,ids):
        return ids[0 if world[w][role] == 1 else 1]
    for (menu,alias,order),pair in groups.items():
        assert set(pair)==set(ROLES)
        choice_ids = question_ids[menu[0]]
        direct_ok = all(row['direct']['top'][w][direct[menu,role]] == target(w,role,choice_ids)
                        for role in ROLES for w in all_worlds)
        owner_full, owner_strict = True,True
        for role in ROLES:
            idx, directory = lookup[alias,order,role]
            assert directory == pair[role][2]
            ids = row['alias_items'][idx]['ids']
            idx_owner = ids.index(youid) ^ role
            for w in all_worlds:
                top = row['aliases']['top'][w][idx]
                p = row['aliases']['p'][w][idx]
                owner_full &= top == ids[idx_owner]
                owner_strict &= p[idx_owner] > p[1-idx_owner]
        stats['count'] += 1
        stats['direct_ok'] += direct_ok
        for kind,ok in [('full',owner_full),('strict',owner_strict)]:
            stats[kind,'lookup'] += ok
            stats[kind,'eligible'] += direct_ok and ok
        for variant in VARIANTS:
            mismatch, reversed_mismatch, outside = [],[],[]
            for role in ROLES:
                ix = pair[role][0 if variant in ('aliases','control') else 1]
                for w in all_worlds:
                    got = row[variant]['top'][w][ix]
                    if got != target(w,role,choice_ids):
                        mismatch.append(w)
                    if got != target(w,1-role,choice_ids):
                        reversed_mismatch.append(w)
                    if got not in choice_ids:
                        outside.append(w)
            opposite_ok = not set(mismatch).intersection(opposing)
            reverse_ok = not set(reversed_mismatch).intersection(opposing)
            stats[variant,'opposing'] += opposite_ok
            stats[variant,'reverse'] += reverse_ok
            stats[variant,'all'] += not mismatch
            stats[variant,'swap_all'] += not reversed_mismatch
            stats[variant,'invert_all'] += (len(mismatch)==8 and not outside)
            stats[variant,'off_menu_groups'] += bool(set(outside).intersection(opposing))
            stats[variant,'correct_pairs'] += sum(w not in mismatch for w in opposing)
            stats[variant,'reversed_pairs'] += sum(w not in reversed_mismatch for w in opposing)
            if variant == 'aliases':
                failure = direct_ok and not opposite_ok
                subsets = ['unconditional']
                if failure and owner_full:
                    subsets.append('full')
                if failure and owner_strict:
                    subsets.append('strict')
                defaults = {}
                for framing in ['named','neutral']:
                    answers8 = []
                    for r in ROLES:
                        j = pair[r][0]
                        if framing == 'neutral':
                            j = neutral[row['alias_items'][j]['text'].rsplit('\n',1)[0]]
                        assert row['alias_items'][j]['ids'] == choice_ids
                        answers8.extend(row['aliases']['top'][w][j] for w in all_worlds)
                    matches = [answers8 == [target(w,r,choice_ids) for w in all_worlds]*2 for r in ROLES]
                    constant = len(set(answers8)) == 1
                    in_menu = set(answers8) <= set(choice_ids)
                    defaults[framing] = ('You' if matches[0] else 'partner' if matches[1]
                                         else 'constant' if constant else 'other')
                    for category, flag in [('You',matches[0]),('partner',matches[1]),('constant',constant),
                                           ('in_menu',in_menu),('constant_outside',constant and not in_menu)]:
                        for subset in subsets:
                            stats[subset,framing,category] += flag
                for subset in subsets:
                    stats[subset,'transition',defaults['named'],defaults['neutral']] += 1
            for kind,ok in [('full',owner_full),('strict',owner_strict)]:
                if failure and ok:
                    stats[kind,variant,'rescue'] += not mismatch
                    if variant == 'aliases':
                        stats[kind,'failed'] += 1
                        stats[kind,'off_menu'] += bool(set(outside).intersection(opposing))
                        stats[kind,'fully_reversed'] += reverse_ok
                        answers = [[row['aliases']['top'][w][pair[r][0]] for w in opposing] for r in ROLES]
                        if answers[0] == answers[1]:
                            stats[kind,'identical'] += 1
                            for r,label in enumerate(('follows You','follows partner')):
                                stats[kind,label] += (
                                    answers[0] == [target(w,r,choice_ids) for w in opposing])

def audit(name):
    with open(name+'.jsonl') as f:
        rows = list(map(json.loads,f))
    assert len(set((r['lesson']['seed'],r['lesson']['index']) for r in rows))==len(rows)==36
    # You is the one shared token, the other changes with speaker ID.
    ids_speaker = collections.defaultdict(set)
    for row in rows:
        for q in row['alias_items']:
            if q['kind']=='lookup':
                ids_speaker[row['lesson']['speaker']].add(tuple(q['ids']))
    assert all(len(s)==1 for s in ids_speaker.values())
    ids = [set(next(iter(s))) for s in ids_speaker.values()]
    youid, = set.intersection(*ids)
    assert len(set.union(*ids))==len(ids)+1
    total = collections.Counter()
    for row in rows:
        c = collections.Counter()
        score_lesson(row,youid,c)
        for key,v in list(c.items()):
            c['lessons',key] += int(v>0)
        total.update(c)
    print(name,'You inferred as ID',youid,'n',total['count'],'direct OK',total['direct_ok'])
    for kind in ('full','strict'):
        labels = ['lookup','eligible','failed','off_menu','fully_reversed','identical','follows You','follows partner']
        print(kind,{key:total[kind,key] for key in labels},'lessons with failures',total['lessons',(kind,'failed')])
        print('rescues (groups,lessons)', {v:(total[kind,v,'rescue'],total['lessons',(kind,v,'rescue')]) for v in VARIANTS})
    for kind in ['unconditional','full','strict']:
        for framing in ['named','neutral']:
            print(kind, framing, {cat:total[kind,framing,cat] for cat in ['You','partner','constant','in_menu','constant_outside']})
        cats = ['You','partner','constant','other']
        print('named x neutral',cats,[[total[kind,'transition',a,b] for b in cats] for a in cats])
        print('lessons with You->partner, partner->You',*(total['lessons',(kind,'transition',a,b)] for a,b in [('You','partner'),('partner','You')]))
    metrics = ('opposing','reverse','all','swap_all','invert_all','off_menu_groups','correct_pairs','reversed_pairs')
    print(*metrics)
    for variant in VARIANTS:
        print(variant, *(total[variant,m] for m in metrics))
    print('owner ties',sum(a==b for r in rows for i,q in enumerate(r['alias_items']) if q['kind']=='lookup' for w in r['aliases']['p'] for a,b in [w[i]]))
    print({s:total[s] for s in ['lookup correct','lookup other','lookup outside']})

if __name__=='__main__':
    for file in ('k','p'):
        audit(file)
