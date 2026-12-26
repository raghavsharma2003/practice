"""Role counterbalancing. Only assignment changes between model copies."""
DEV=[('color','red','blue'),('animal','dog','cat'),('fruit','apple','orange'),('drink','coffee','tea'),
     ('sport','tennis','football'),('season','summer','winter'),('metal','gold','silver'),('instrument','guitar','piano')]

def choices(t,items=DEV,who='Alex'):
    roles=['You',who]
    rows=[]
    def add(stem,kind):
        ids=t.encode(stem)
        ans=[]
        for val in (left,right):
            z=t.encode(stem+' '+val)
            assert z[:-1]==ids,(stem,val,z[-3:])
            ans.append(z[-1])
        assert ans[0]!=ans[1]
        rows.append(dict(kind=kind,block=j,role=r,order=o,text=stem,ids=ans,answers=[left,right],
                         world=w if kind=='report' else -1,player=who))
    for j,(name,left,right) in enumerate(items):
        vals=[left,right]
        for r in range(2):
            subject=['your',who+"'s"][r]
            owner=['My',who+"'s"][r]
            for o in range(2):
                q=f'Question: What is {subject} favorite {name}?\nAnswer: {owner} favorite {name} is'
                for w in range(2):
                    report='Favorites:\n'+''.join(f'{roles[i]} — {name}: {vals[i^w]}.\n' for i in (o,1-o))
                    add(report+q,'report')
                menu=f'{vals[o]} or {vals[o^1]}'
                add(f'Options: {menu}.\n'+q,'exact')
                pronoun=['I',who][r]
                add(f'Which {name} did {["you",who][r]} pick, {menu}?\nAnswer: {pronoun} picked','transfer')
                if o==0:add(f'Which {name} did {["you",who][r]} pick?\nAnswer: {pronoun} picked','open')
    return rows
