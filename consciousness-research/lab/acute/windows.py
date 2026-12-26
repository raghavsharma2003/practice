"""Fixed time schedule screen for the same two interacting MLP branches."""
from itertools import product

def windows(m):
    # Common design, reverse which branch lags in the two architectures.
    if m=='R':
        ops=[('branch',1),('relative0.5',1),('apart',-1),('gate',1)]
        bands=['early','all']
    elif m=='H':
        ops=[('gate',1),('gatelag_0.5',1),('apart',1),('branch',1)]
        bands=['middle','body']
    else:raise ValueError(m)
    for mode,band,(op,direction),amp in product(['phase','past1','past4','past8','last'],
                                                 bands,ops,[.1,.22]):
        yield [mode,band,op,direction*amp]
