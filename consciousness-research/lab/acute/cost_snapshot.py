"""Conservative instance time through a fixed ledger observation. No account identifiers."""
import csv,math
from pathlib import Path
rows=list(csv.DictReader(Path('cost_snapshot.csv').read_text().splitlines()))
assert len({r['worker'] for r in rows})==len(rows)
assert len({r['snapshot_utc'] for r in rows})==1
assert all(float(r['seconds'])>0 and r['closed'] in ('0','1') for r in rows)
def price(s):return math.ceil(s*2.27/36)/100
print(rows[0]['snapshot_utc'])
for k in ('1','0'):
    v=[float(r['seconds']) for r in rows if r['closed']==k]
    print('closed' if int(k) else 'pending end',len(v),round(sum(v),2),price(sum(v)))
seconds=sum(float(r['seconds']) for r in rows)
print('acute upper-rate USD',price(seconds),'with prior project estimate',round(21.7+price(seconds),2))
# December 28. Round each duration upward before summing, at least one minute.
billable=sum(max(60,math.ceil(float(r['seconds']))) for r in rows)
upper_cents=2170+math.ceil(billable*227/3600)
print('project ceiling at rounded seconds',upper_cents/100,
      'hours including prior jobs in this ledger',round(billable/3600,3))
