"""Chips benchmark: every number of the paper's tables from the prediction files.  Run with SYN_ROOT=<chips folder>.

Per arm: test top-1 (mean, sample sd over seeds, per-seed values), photo-blocked bootstrap 95% CI of the seed-averaged top-1,
class-averaged top-1, and the same top-1 on three subsets: the 187 SKUs that have real training crops,
bag SKUs, multipack-carton SKUs.  Then paired photo-blocked differences for the comparisons the paper makes.
"""
import collections, glob, json, os, re, sys
from os import listdir
from os.path import join
import numpy as np
from core import W

classes = json.load(open(join(W, 'manifest.json')))['sku_classes']
titles = json.load(open(join(W, 'sku_titles.json')))
photo = lambda f: f.split('_')[1].split('.')[0]   # crops are named <rank>_<photo>.jpg
files, y = [], []
for ci, c in enumerate(classes):
    for f in sorted(listdir(join(W, 'crops', 'test', c))):
        files.append(f); y.append(ci)
y = np.array(y)
assert len(y) == 8987 and len(classes) == 190, (len(y), len(classes))
pool_photos = {photo(f) for c in classes for f in listdir(join(W, 'crops', 'pool', c))}
assert not ({photo(f) for f in files} & pool_photos), 'photo overlap between halves'
ph = np.unique([photo(f) for f in files], return_inverse=True)[1]
has_real = np.array([len(listdir(join(W, 'crops', 'pool', c))) > 0 for c in classes])
CARTON = re.compile(r'variety|multipack|multi-pack|\bct\b|count|\bpack\b', re.I)
is_carton = np.array([bool(CARTON.search(str(titles.get(c, '')))) for c in classes])
M = {'all': np.ones(len(y), bool), 'c187': has_real[y], 'bag': ~is_carton[y], 'carton': is_carton[y]}
print(f'test crops {len(y)}, photos {ph.max() + 1}, classes {len(classes)}; SKUs without real training crops {int((~has_real).sum())} '
      f'({int((~M["c187"]).sum())} crops); carton SKUs {int(is_carton.sum())} ({int(M["carton"].sum())} crops)')
if '-v' in sys.argv:
    for c in np.array(classes)[is_carton]: print('  carton', c, titles.get(c))
PRE = os.environ.get('PREFIX', 'V')
runs = collections.defaultdict(dict)
for f in sorted(glob.glob(join(W, 'results', PRE + '*_testpred.npy'))):
    p = np.load(f); assert len(p) == len(y), (f, len(p))
    g = re.search(r'results/(.+)_s(\d+)_testpred', f)
    if int(g.group(2)) <= int(os.environ.get('MAXSEED', '99')): runs[g.group(1)][int(g.group(2))] = (p == y)
rng = np.random.RandomState(0); nph = ph.max() + 1; B = 2000
wts = np.stack([np.bincount(rng.randint(0, nph, nph), minlength=nph)[ph] for _ in range(B)]).astype(np.float32)
def boot(v, m):
    w = wts[:, m]; return np.percentile((w * v[m]).sum(1) / w.sum(1) * 100, [2.5, 97.5])
macro = lambda hit, m: np.mean([hit[m & (y == c)].mean() for c in np.unique(y[m])]) * 100
out = {}
print(f'\n{"arm":16s} n  top1  sd   [95% CI]      macro | 187-SKU  bag   carton | seeds')
for name, d in sorted(runs.items()):
    hits = [d[s] for s in sorted(d)]; h = np.mean(hits, 0); t = [x.mean() * 100 for x in hits]
    lo, hi = boot(h, M['all'])
    r = {'seeds': sorted(d), 'top1': float(np.mean(t)), 'sd': float(np.std(t, ddof=1)) if len(t) > 1 else 0.0, 'ci': [float(lo), float(hi)], 'per_seed': [float(v) for v in t],
         'macro': float(np.mean([macro(x, M['all']) for x in hits]))}
    for k in ('c187', 'bag', 'carton'): r[k] = float(h[M[k]].mean() * 100)
    out[name] = r
    print(f'{name:16s} {len(hits)}  {r["top1"]:5.1f} {r["sd"]:3.1f}  [{lo:5.1f},{hi:5.1f}]  {r["macro"]:5.1f} | {r["c187"]:5.1f}  {r["bag"]:5.1f}  {r["carton"]:5.1f} | ' + ' '.join(f'{v:.1f}' for v in t))
PAIRS = [('V_thumb', 'V_fcr'), ('V_paste', 'V_fcr'), ('V_fflat', 'V_fcr'), ('V_fmesh', 'V_fcr'), ('V_photo14', 'V_fcr14'), ('VN_photo14', 'VN_fcr14'), ('V_fcr5', 'V_fcr'), ('V_fcr11', 'V_fcr'), ('V_fcr28', 'V_fcr'),
         ('V_nomix_fcrm', 'V_fcrm'), ('V_mild_fcrm', 'V_nomix_fcrm'), ('V_nomix_photo14', 'V_photo14'), ('V_mild_photo14', 'V_nomix_photo14'), ('V_nomix_fmesh14', 'V_fmesh14'), ('V_mild_fmesh14', 'V_nomix_fmesh14'), ('V_nomix_photo14', 'V_nomix_fcrm'), ('V_mild_photo14', 'V_mild_fcrm'), ('Vrep_fcr', 'V_fcr'),
         ('V_ccr', 'V_fcrm'), ('VN_ccr', 'VN_fcrm'), ('V_photo14', 'V_fcrm'), ('V_photo14', 'V_fmesh14'), ('VN_photo14', 'VN_fcrm'), ('VN_photo14', 'VN_fmesh14'),
         ('V_fmesh14', 'V_fcr14'), ('VN_fmesh14', 'VN_fcr14'), ('V_fcrm', 'V_fcr14'), ('VN_fcrm', 'VN_fcr14'), ('V_fcr14', 'V_fcr'),
         ('V_paste', 'V_thumb'), ('V_fflat', 'V_paste'), ('V_fcr', 'V_fflat'), ('V_fcr', 'V_fmesh'), ('V_fcr', 'V_thumb'), ('V_shelf', 'V_fcr'),
         ('V_fcr', 'V_real1'), ('V_fcr', 'V_real5'), ('V_fcr', 'V_real10'), ('V_fcr', 'V_realall'),
         ('V_fcr', 'VT_real1'), ('V_fcr', 'VT_real5'), ('V_fcr', 'VT_real10'), ('VT_real1', 'V_real1'), ('VT_real5', 'V_real5'), ('VT_real10', 'V_real10'), ('V_fcrn', 'V_fcr'),
         ('V_fcr_real1', 'V_fcr'), ('V_fcr_real5', 'V_fcr'), ('V_fcr_real10', 'V_fcr'), ('V_fcr_real1', 'V_real1'), ('V_fcr_real5', 'V_real5'), ('V_fcr_real10', 'V_real10'),
         ('V_mild', 'V_fcr'), ('V_real5_mild', 'V_real5')]
print(f'\n{"A - B":28s} seeds  diff  [95% CI]        | 187-SKU [CI]          | bag-only [CI]         | per-seed diffs')
out['pairs'] = {}
for a, b in PAIRS:
    if a not in runs or b not in runs: continue
    ss = sorted(set(runs[a]) & set(runs[b]))
    if not ss: continue
    d = np.mean([runs[a][s] for s in ss], 0) - np.mean([runs[b][s] for s in ss], 0)
    r = {'seeds': ss, 'per_seed': [float((runs[a][s].mean() - runs[b][s].mean()) * 100) for s in ss]}
    line = f'{a + " - " + b:28s} {len(ss)}  '
    for k in ('all', 'c187', 'bag'):
        lo, hi = boot(d, M[k]); r[k] = float(d[M[k]].mean() * 100); r[k + '_ci'] = [float(lo), float(hi)]
        line += f'{r[k]:+5.1f} [{lo:+5.1f},{hi:+5.1f}]  | '
    out['pairs'][f'{a}-{b}'] = r
    print(line + ' '.join(f'{v:+.1f}' for v in r['per_seed']))
json.dump(out, open(join(W, 'results', 'finals%s.json' % ('_s' + os.environ['MAXSEED'] if 'MAXSEED' in os.environ else '')), 'w'), indent=1)
