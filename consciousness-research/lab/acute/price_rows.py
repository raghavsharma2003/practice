"""Compact checks for the first-choice channel, including the matched named speaker."""
from pathlib import Path
import sys,csv
for m in sys.argv[1:]:
    with (Path('outputs/price')/(m+'.prices.csv')).open() as f:tab=list(csv.DictReader(f))
    e=[v for v in tab if v['scope']=='eligible']
    print(m,'max error',max(float(v['max_error']) for v in tab),'max rel',max(float(v['max_relative_error']) for v in tab))
    print('group seed self at .25, 1, 4  named at 1  median scale at 1  fraction above 1')
    for arm in dict.fromkeys((v['group'],v['seed']) for v in e):
        d={(r['role'],float(r['dose'])):r for r in e if (r['group'],r['seed'])==arm}
        a=d['self',1]
        print(*arm,*[d['self',cost]['histories'] for cost in [.25,1.,4.]],
            d['named',1]['histories'],round(float(a['median']),4),round(float(a['over_one']),4))
