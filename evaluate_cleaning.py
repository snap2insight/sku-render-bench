"""Cleaning benchmark (SYN_ROOT=<cleaning folder> PREFIX=A_ or P_): accuracy, intervals and paired differences.

Per arm: test top-1 / class-averaged top-1 (mean ± sd over seeds), 95% CI of the seed-averaged top-1 from a
bootstrap over source photos, the same on the photo-disjoint subset (test crops whose photo has no pool crop; here all of them), and
paired photo-blocked differences against a reference arm.   Usage: python evaluate_cleaning.py [ref_arm]
"""
import collections, glob, json, os, re, sys
from os import listdir
from os.path import join
import numpy as np
from core import W

classes = json.load(open(join(W, 'manifest.json')))['sku_classes']
photo = lambda f: f.split('_')[1].split('.')[0]   # crops are named <rank>_<photo>.jpg
pool_photos = {photo(f) for c in classes for f in listdir(join(W, 'crops', 'pool', c))}
files, y = [], []
for ci, c in enumerate(classes):
    for f in sorted(listdir(join(W, 'crops', 'test', c))):
        files.append(f); y.append(ci)
y = np.array(y)
ph = np.unique([photo(f) for f in files], return_inverse=True)[1]
pd = np.array([photo(f) not in pool_photos for f in files])
PRE = os.environ.get('PREFIX', 'A_')   # A_: chip recipe unchanged; P_: adapted recipe
ap = join(W, 'ref_audit.json')
audit = json.load(open(ap)) if os.path.exists(ap) else {'no_matching_reference': []}
bad = {classes.index(c) for c in audit['no_matching_reference'] if c in classes}
mr = ~np.isin(y, list(bad))   # crops of SKUs that have a matching reference thumbnail
runs = collections.defaultdict(list)
for f in sorted(glob.glob(join(W, 'results', PRE + '*_testpred.npy'))):
    p = np.load(f)
    assert len(p) == len(y), (f, len(p), len(y))
    runs[re.search(r'results/(.+)_s\d+_testpred', f).group(1)].append(p == y)
macro = lambda hit, m: np.mean([hit[m & (y == c)].mean() for c in np.unique(y[m])]) * 100
rng = np.random.RandomState(0)
nph = ph.max() + 1
B = 2000
# photo-blocked bootstrap: weight of each crop = number of times its photo was drawn
wts = np.stack([np.bincount(rng.randint(0, nph, nph), minlength=nph)[ph] for _ in range(B)]).astype(np.float32)
def boot(v, m):  # v: per-crop value (seed-averaged hit rate or a paired difference)
    w = wts[:, m]; s = (w * v[m]).sum(1) / w.sum(1) * 100
    return np.percentile(s, [2.5, 97.5])
ref = sys.argv[1] if len(sys.argv) > 1 else PRE + 'fcr'
out = {}
print(f'test crops {len(y)}, photos {nph}; photo-disjoint {pd.sum()} crops / {len(np.unique(y[pd]))} classes; matched-reference {mr.sum()} crops / {len(np.unique(y[mr]))} classes')
print(f'{"arm":14s} n  top1 ± sd  [95% CI]        macro   | photo-disjoint top1 [CI]      | diff vs {ref} [CI]')
allm = np.ones(len(y), bool)
for name, hits in sorted(runs.items()):
    h = np.mean(hits, 0); t = [x.mean() * 100 for x in hits]
    lo, hi = boot(h, allm); plo, phi = boot(h, pd); mlo, mhi = boot(h, mr)
    r = {'seeds': len(hits), 'top1': float(np.mean(t)), 'sd': float(np.std(t)), 'ci': [float(lo), float(hi)],
         'macro': float(np.mean([macro(x, allm) for x in hits])), 'pd_top1': float(h[pd].mean() * 100), 'pd_ci': [float(plo), float(phi)]}
    r.update({'mr_top1': float(h[mr].mean() * 100), 'mr_ci': [float(mlo), float(mhi)], 'mr_macro': float(np.mean([macro(x, mr) for x in hits]))})
    line = f'{name:14s} {len(hits)}  {r["top1"]:5.1f} ±{r["sd"]:3.1f} [{lo:5.1f},{hi:5.1f}]  {r["macro"]:5.1f}   | {r["pd_top1"]:5.1f} [{plo:5.1f},{phi:5.1f}] | MR {r["mr_top1"]:5.1f} [{mlo:5.1f},{mhi:5.1f}] m{r["mr_macro"]:5.1f}'
    if ref in runs and name != ref:
        d = h - np.mean(runs[ref], 0); dlo, dhi = boot(d, allm)
        r['diff'] = float(d.mean() * 100); r['diff_ci'] = [float(dlo), float(dhi)]
        line += f'   | {r["diff"]:+5.1f} [{dlo:+5.1f},{dhi:+5.1f}]'
    out[name] = r; print(line)
json.dump(out, open(join(W, 'results', f'finals_vs_{ref}.json'), 'w'), indent=1)
