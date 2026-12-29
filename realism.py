"""How close is each synthetic set to real shelf crops?  (crops of crops/pool only)

For every source: class-balanced KID in frozen DINOv3 ViT-B/16 feature space against real pool crops, and the
cross-validated AUC of a linear real-vs-synthetic domain classifier on the same features (0.5 = indistinguishable).

Usage: python realism.py thumb paste fflat fmesh fcr fcrm ccr photo
"""
import json
import sys
from os.path import join

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from core import W, Net, get_source, to_float

PER_CLASS = 20


@torch.no_grad()
def feats(model, x, bs=128):
    out = []
    for i in range(0, len(x), bs):
        xb = F.interpolate(to_float(x[i:i + bs], 'cuda'), size=224, mode='bilinear', antialias=True)
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(model(xb)[1].float().cpu())
    return torch.cat(out).numpy()


def balanced(y, rng):   # at most PER_CLASS images of every class
    idx = np.concatenate([rng.permutation(np.where(y == c)[0])[:PER_CLASS] for c in np.unique(y)])
    return np.sort(idx)


def kid(a, b, rng, subsets=50, size=1000):
    """Unbiased MMD^2 with the cubic polynomial kernel, averaged over random subsets."""
    d = a.shape[1]
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), min(size, len(a)), replace=False)]
        y = b[rng.choice(len(b), min(size, len(b)), replace=False)]
        k = lambda p, q: (p @ q.T / d + 1) ** 3
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        m, n = len(x), len(y)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    manifest = json.load(open(join(W, 'manifest.json')))
    classes, thumbs = manifest['sku_classes'], manifest['thumbs']
    rng = np.random.RandomState(0)
    model = Net('dinov3_vitb16', 1).cuda().eval()
    rx, ry = get_source('real:all', classes, thumbs, 0)
    ri = balanced(ry, rng)
    rf = feats(model, rx[ri])
    half = rng.permutation(len(rf))
    res = {'real_vs_real': {'kid': kid(rf[half[::2]], rf[half[1::2]], rng)[0]}}
    print('real crops used', len(rf), '| real-vs-real KID', round(res['real_vs_real']['kid'], 4), flush=True)
    for name in sys.argv[1:]:
        sx, sy = get_source(name, classes, thumbs, 0)
        keep = np.isin(sy, np.unique(ry[ri]))
        si = balanced(sy[keep], rng)
        sf = feats(model, sx[keep][si])
        k, ks = kid(rf, sf, rng)
        X = np.concatenate([rf, sf])
        lab = np.concatenate([np.zeros(len(rf)), np.ones(len(sf))])
        Xn = (X - X.mean(0)) / (X.std(0) + 1e-6)
        p = cross_val_predict(LogisticRegression(C=0.01, max_iter=500), Xn, lab, cv=5, method='predict_proba')[:, 1]
        auc = float(roc_auc_score(lab, p))
        res[name] = {'kid': k, 'kid_std': ks, 'domain_auc': auc, 'n': int(len(sf))}
        print(f'{name:10s} n={len(sf):5d}  KID {k:.4f} ± {ks:.4f}   domain-classifier AUC {auc:.4f}', flush=True)
    json.dump(res, open(join(W, 'results', 'realism.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
