"""Check how often the supplied ID occurs and which rendered words actually begin each answer."""
import sys,re
from collections import Counter
from opening_stats import read,Path,ROLES,CLEAN,LAG,REVERSE
for m in sys.argv[1:]:
    packet,w,p,*_=read(m,Path('outputs/opening')/(m+'.opening.txt.gz'))
    for key in (CLEAN,LAG,REVERSE):
        for j,role in enumerate(ROLES):
            text=w[key,'natural'][j::3]
            first=[re.findall(r"\w+|[^\w\s]",v) for v in text]
            hist=Counter(v[0] if v else '' for v in first)
            print(m,*key,role,'exact ID',int(p[key][j::3,1].sum()),'initial I word',hist['I'],hist.most_common(4))
