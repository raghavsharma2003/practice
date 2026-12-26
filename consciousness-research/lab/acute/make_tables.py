"""Build and immediately verify the tables from fresh transfer tapes."""
import sys
from pathlib import Path
from analyze import write,analyze
from sensitivity import inspect
from deletion import yield_stats
from attribution import analyze as role
from transfer_check import check
import json

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    folder,lock=map(Path,sys.argv[1:3])
    for m in sys.argv[3:] or ['H','R']:
        spec=json.loads(lock.read_text())[m]
        assert spec['bank']=='transfer'
        analyze(folder,lock,m)
        write(list(inspect(folder,m,spec)),folder/(m+'.sensitivity.csv'))
        write(list(yield_stats(folder,lock,m)),folder/(m+'.deletion.csv'))
        write(list(role(folder,lock,m)),folder/(m+'.attribution.csv'))
        print(m,'preliminary',check(folder,None,lock,m))
