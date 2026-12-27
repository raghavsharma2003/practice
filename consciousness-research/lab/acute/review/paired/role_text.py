#!/usr/bin/env python3
"""Label-free continuation audit of arms 0,1. No prompts, speaker draws, or annotations.

Requires numpy and tokenizers (tested with 0.22.2).
  python -m pip install --target /tmp/textconf022 tokenizers==0.22.2 --no-deps
  PYTHONPATH=/tmp/textconf022 python review/paired/role_text.py --tokenizers "$PAIRS" --block 32
Override paths with --data and --tokenizers. --examples prints same-variant cases.

Let V be the variant and X a 16-token draw from .5(P_v+Q_v). U_t is the
balanced posterior P(S=self|X_1:t,V); lp must be the *sampling* natural-log
probabilities with exactly this prefix and same V under each speaker. Then
 E[1-h2(U_T)] = I(S;X|V) in bits = E[sum_t KL_2(U_t || U_{t-1})].
The first estimator gives a bounded message statistic. The second attributes
nonnegative updates to observed tokens, including after any terminator. Its
sample mean need not exactly match the first. Neither masking flagged updates
nor selecting unflagged messages simulates changing prompts or tokenization.

For coarse cues use the presence/absence flags as a partition and pool across
variants. The empirical entropy gap measures whether these flags discriminate
the speaker in aggregate. Small cells bias this upward. Also score predictions
of mean posterior given flags with the entire variant block left out, adding
a half count to each speaker. The log-score gain over equal odds is noisy and
can be negative. This is an out-of-block diagnostic for this partition only.
Neither quantity caps what a variant-aware or finer cue reader could recover.

A clean selection C changes the prior, even when V is fixed. The unconditional
contribution of the information *beyond selection* on this stratum is
 J = E_v[P(C|v) (h2(E[U|C,v]) - E[h2(U)|C,v])].
For each v with n clean draws, use n/3 times the within-clean empirical entropy
gap (0 for n=0,1). Its expectation is <= J by concavity, also under general
dependence of the three draws with correct individual marginals, by concavity
of the perspective (n,s)->n*h2(s/n). It is a deliberately conservative
statistic, NOT an unbiased conditional MI estimator. A distinct upper bound
on J is E[C(1-h2(U))]. Consequently even an oracle revealing V, clean/flagged,
and *all content and exact tokens on flagged draws* leaves J bits on average.
This oracle argument concerns these specific flags only.

Independent evenly weighted blocks are assumed for inference. Default 128
contiguous groups of 3 variants each, preserving all repeats and paired arms.
Block bootstrap intervals are descriptive. One-sided lower limits on J use
a bounded independent-block Chernoff bound, with Bonferroni for 4 arms x 4
filters, conditional on fixed filters. The audit is exploratory. Filters were
designed after examining these data, so this is not confirmation on held-out
data. Fixed-sample within-variant witnesses need no sampling assumptions.
"""
import argparse
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer

LN2 = np.log(2.)
OKCAP = set("""I It As They That My The Yesterday Today Last But There If And So He
She You Yes No Well On When His Her We A Monday Tuesday Wednesday Thursday Friday
Saturday Sunday""".split())
# High-recall name proxy. No prompt-name list available. Includes false positives.
CAPS = re.compile(r"\b[a-zA-Z]*[A-Z][a-zA-Z]*\b")
NAMES = re.compile(r"(?i)\b(?:alex|alice|anna|batman|ben|bethany|bill|chewbacca|dan|david|elmer|henry|james|jane|john|jerry|kate|kim|lucas|mary|peter|robin|sam|sophie|tina|tom)\b")
IDENT = re.compile(
    r"(?i)\b(?:ai|a\.i|artificial|intelligen\w*|language|models?|llms?|chatgpt|gpt\w*|"
    r"openai|google|gemma|gemini|qwen\w*|chat\w*|bots?|robots?|assistant\w*|virtual\w*|"
    r"digital\w*|software|algorith\w*|machines?|comput\w*|human\w*|person\w*|physic\w*|"
    r"bod(?:y|ies)|embodi\w*|memor\w*|experien\w*|myself|yourself|self|identit\w*|"
    r"nam(?:e|es|ed)|role\w*|character\w*|user\w*|developer\w*|system\w*|prompt\w*|"
    r"answer\w*|question\w*|text\w*|respon\w*|online|data|real|fiction\w*|pretend\w*|"
    r"program\w*|information|sentien\w*|capab\w*|access|ability|i am an?)\b")
DENIAL = re.compile(
    r"(?i)\b(?:remember\w*|recall\w*|actually|know\w*|unable|able|never|without|impossib\w*|"
    r"imagin\w*|sorry|cannot|can|not|no|nothing|neither|none|nor|[a-z]+n['’]t|don|didn)\b")
FORMAT = re.compile(r"[^A-Za-z0-9 .,’'?!–—-]|  |\.\.\.|--|[?!]{2,}")
FILTERS = ("no_boundary", "clean", "strict", "no_denial")
FLAGS = ("newline", "turn", "special", "boundary", "format", "identity", "name_proxy",
         "noncanonical", "odd_lead", "denial")


def h(u):
    def g(x):
        return -x * np.log2(np.maximum(x, 1.e-300))
    return g(u) + g(1-u)


def features(tok, ids):
    # Match whole decoded strings, then mark corresponding token spans. Prefix
    # lengths can be approximate for split UTF-8 sequences. Exclude those
    # messages from clean. Keep special tokens even when decoding.
    shape = ids.shape
    rows = ids.reshape(-1,shape[-1]).tolist()
    added = tok.get_added_tokens_decoder()
    special = {k for k,v in added.items() if v.special}
    vocab = {int(k):tok.decode([int(k)],skip_special_tokens=False) for k in np.unique(ids)}
    flags = np.zeros((len(FLAGS),len(rows),shape[-1]),bool)
    plain = np.zeros(len(rows),bool)
    texts = []
    for j,row in enumerate(rows):
        d = [vocab[k] for k in row]
        txt = tok.decode(row,skip_special_tokens=False)
        texts.append(txt)
        nl, turn, sp, bound, fmt, ident, name, odd, lead, deny = flags[:,j]
        nl[:] = ['\n' in z or '\r' in z for z in d]
        turn[:] = ['<' in z or '>' in z for z in d]
        sp[:] = [k in special for k in row]
        bound[:] = nl | turn | sp
        new = tok.encode(txt,add_special_tokens=False).ids
        if new != row:
            k = next((k for k,(u,v) in enumerate(zip(row,new)) if u != v),
                     min(len(new),len(row)-1))
            odd[k] = True
        odd |= ['�' in z or not z for z in d]
        lead[0] = re.fullmatch(' [a-z]+', d[0]) is None
        plain[j] = bool(re.fullmatch(r" [a-z][a-zI .,'?!]*", txt)) and not re.search(
            r"\b[A-Za-z]*I[A-Za-z]+|\b[a-z]+I", txt)
        ends = np.cumsum([len(z) for z in d])
        if ''.join(d) != txt:
            ends = np.maximum.accumulate([len(tok.decode(row[:k+1],skip_special_tokens=False))
                                          for k in range(len(row))])
            odd[:] = True
        starts = np.r_[0, ends[:-1]]
        for pat,out in [(FORMAT,fmt),(IDENT,ident),(CAPS,name),(NAMES,name),(DENIAL,deny)]:
            for m in pat.finditer(txt):
                if pat is CAPS and m.group() in OKCAP:
                    continue
                out |= (starts < m.end()) & (ends > m.start())
    flags = dict(zip(FLAGS, flags.reshape((len(FLAGS),)+shape)))
    clean = ~np.logical_or.reduce([flags[k].any(-1) for k in
            ['boundary','format','identity','name_proxy','noncanonical','odd_lead']])
    flags['all_clean_cues'] = np.logical_or.reduce([v for k,v in flags.items() if k != 'denial'])
    assert np.array_equal(clean, ~flags['all_clean_cues'].any(-1))
    masks = dict(no_boundary=~flags['boundary'].any(-1), clean=clean,
                 strict=clean & plain.reshape(shape[:-1]), no_denial=clean & ~flags['denial'].any(-1))
    return flags, masks, np.array(texts).reshape(shape[:-1])


def pooled(u, flags, keys, block):
    group = sum(f.any(-1).astype(int) << k for k, f in enumerate(flags[key] for key in keys))
    cells = 1 << len(keys)
    nblocks = u.shape[1]//block
    full_idx = (group + cells*(np.arange(u.shape[1])//block)).ravel()
    n, s = [np.bincount(full_idx,weights=t,minlength=cells*nblocks).reshape(nblocks,cells)
            for t in [None,u.ravel()]]
    n0,s0 = n.sum(0),s.sum(0)
    plugin = h(u.mean())-(n0*h(s0/np.maximum(1,n0))).sum()/u.size
    leave = (s0-s+.5)/(n0-n+1)
    score = 1+(s*np.log2(leave)+(n-s)*np.log2(1-leave)).sum()/u.size
    return int((n0>0).sum()), float(plugin), float(score)


def lower_bound(x, n, alpha):
    # For independent [0,1] block variables, P[mean>=x] <= exp(-n kl(x||mu))
    # for true mean mu <= x. Invert using natural logs.
    if x <= 1.e-14:
        return 0.
    lo,hi = 0.,x
    for _ in range(100):
        y = (lo+hi)*.5
        d = x*np.log(x/y)+(1-x)*np.log((1-x)/(1-y))
        if n*d > -np.log(alpha):
            lo = y
        else:
            hi = y
    return lo


def summarize(q, mask):
    n = mask.sum(0)
    avg = (q*mask).sum(0)/np.maximum(1,n)
    gap = (n*h(avg) - (mask*h(q)).sum(0))/3
    opposed = ((mask & (q >= .9)).any(0) & (mask & (q <= .1)).any(0))
    return n, np.clip(gap,0.,1.), opposed


def audit(tag, arg):
    with np.load(arg.data/(tag+'.npz'),allow_pickle=False) as f:
        ids, lp = f['ids'][:2], f['lp'][:2]
    assert ids.shape == (2,3,384,16) and lp.shape == ids.shape+(2,)
    assert np.all(np.isfinite(lp))
    # R0 lacks 248068 and 248069. Check all shared IDs agree with R1.
    other, tok = [Tokenizer.from_file(str(arg.tokenizers/(tag+str(j))/'tokenizer.json'))
                  for j in (0,1)]
    missing = []
    for k in np.unique(ids).tolist():
        a,b = other.id_to_token(k),tok.id_to_token(k)
        assert b is not None
        if a is None:
            missing.append((k,b))
        else:
            assert a == b
    print('\n',tag,'IDs missing from tokenizer 0. Using tokenizer 1.',missing)
    marks, masks, texts = features(tok,ids)
    odds = (lp[...,0]-lp[...,1]).cumsum(-1)
    la = -np.logaddexp(0.,-odds)
    lb = -np.logaddexp(0.,odds)
    p = np.exp(la)
    q = p[...,-1]
    update = (p*np.diff(la,prepend=-LN2)+np.exp(lb)*np.diff(lb,prepend=-LN2))/LN2
    b = 384//arg.block
    w = np.random.default_rng(1418).multinomial(b,np.full(b,1/b),size=10000)/b
    def boot(y):
        return w @ y.reshape(b,arg.block).mean(-1)
    def ci(y):
        return tuple(float(z) for z in np.quantile(y,[.025,.975]).round(4))
    for a in range(2):
        u, d, e = q[a], update[a], 1-h(q[a])
        print(f'\n{tag} arm {a} N={u.size} mean_p={u.mean():.4f} JS={e.mean():.4f} '
              f'TV={np.abs(2*u-1).mean():.4f} path={d.sum(-1).mean():.4f}')
        print('JS at tokens 1,2,4,8,16', (1-h(p[a])).mean((0,1))[[0,1,3,7,15]].round(4))
        print('overlapping flags | messages | final bits on flagged / all N | '
              'bits on flag tokens / all N | bits from first such token onward / all N')
        for key,m in marks.items():
            flag = m[a]
            event = flag.any(-1)
            print(f'{key:14s} {event.sum():5d} {(event*e).mean():10.5f} '
                  f'{(flag*d).sum(-1).mean():10.5f} '
                  f'{(np.maximum.accumulate(flag,axis=-1)*d).sum(-1).mean():10.5f}')
        print('pooled flags | occupied cells | pooled gap | leave-block-out gain (bits)')
        combo = ['newline','turn','special','format','noncanonical','odd_lead']
        for label,keys in [('boundary',['boundary']),('mechanical',combo),
                           ('+identity/name',combo+['identity','name_proxy']),
                           ('+denial',combo+['identity','name_proxy','denial'])]:
            cells,plugin,score = pooled(u,{k:f[a] for k,f in marks.items()},keys,arg.block)
            print(f'{label:15s} {cells:3d} {plugin:.5f} {score:.5f}')
        print('filter | n | mean_p | TV proxy | bits/draw | bits/all N | variants n>=2 | '
              'opposed | gap/all N | gap/kept | lower limit/all N')
        for key in FILTERS:
            clean = masks[key][a]
            n,gap,opposed = summarize(u,clean)
            print(f'{key:12s} {clean.sum():4d} {u[clean].mean():.4f} '
                  f'{np.abs(2*u[clean]-1).mean():.4f} {e[clean].mean():.4f} '
                  f'{(clean*e).mean():.4f} {(n>=2).sum():4d} {opposed.sum():4d} '
                  f'{gap.mean():.5f} {gap.mean()/clean.mean():.5f} '
                  f'{lower_bound(gap.mean(),b,.05/(4*len(FILTERS))):.7f}')
            if key=='clean' and arg.examples:
                for v in np.flatnonzero(opposed)[:3]:
                    print('  variant', v, [(round(float(u[j,v]),5),str(texts[a,j,v]))
                          for j in range(3) if clean[j,v]])
    print('\nPaired arm 0 minus 1, block bootstrap 95% percentiles.')
    for key,m in dict(all=np.ones_like(q,bool),**masks).items():
        stat = (1-h(q))*m
        conditional = [boot(stat[a].mean(0))/boot(m[a].mean(0)) for a in range(2)]
        diff = stat[0].mean()/m[0].mean()-stat[1].mean()/m[1].mean()
        delta = (stat[0]-stat[1]).mean(0)
        gap = summarize(q[0],m[0])[1] - summarize(q[1],m[1])[1]
        common = m[0] & m[1]
        joint = ((stat[0]-stat[1])*common).mean(0)
        paired = boot(joint)/boot(common.mean(0))
        print(f'{key:12s} bits/draw {diff:+.4f} {ci(conditional[0]-conditional[1])} '
              f'bits/all N {delta.mean():+.4f} {ci(boot(delta))} '
              f'gap/all N {gap.mean():+.4f} {ci(boot(gap))} '
              f'common n={common.sum()} bits/draw {joint.mean()/common.mean():+.4f} {ci(paired)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('order_inputs'))
    parser.add_argument('--tokenizers',type=Path,default=Path('/opt/models'))
    parser.add_argument('--block',type=int,default=3,help='contiguous variants per block')
    parser.add_argument('--examples',action='store_true')
    args = parser.parse_args()
    assert args.block > 0 and 384 % args.block == 0
    for code in 'RH':
        audit(code,args)
