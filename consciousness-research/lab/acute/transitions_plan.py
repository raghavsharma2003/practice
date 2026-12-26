DOSES=[.08,.15]
UNIT=[2437,4933,8363]+list(range(17301,17310))
NOISE=[2437,4933,8363]

def arms():
    yield 'pulse',None,0
    for k,idx in [('units',UNIT),('noise',NOISE)]:
        for seed in idx:yield k+str(seed),k,seed

def rules(m):
    if m=='R':
        templates=[['phase','all','branch',.1],['past4','early','branch',.1],
                   ['past8','early','gate',.22]]
    else:
        assert m=='H'
        templates=[['phase','middle','gatelag_0.75',.1],['past1','middle','apart',.22],
                   ['past8','middle','gatelag_0.75',.22]]
    for clock,band,base,amount in templates:
        for tag in ['','entered','left','stayed','switched','opposes','supports','weaker','stronger']:
            yield [clock,band,base+('/'+tag if tag else ''),amount]
