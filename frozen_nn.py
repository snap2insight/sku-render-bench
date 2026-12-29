"""Frozen-backbone baselines on the test crops, without training.

For each backbone: (a) nearest thumbnail, (b) nearest class prototype built from the crumple renders (mean of
L2-normalised features per class). No training. Writes results/Z_<arch>_<gallery>_s0_testpred.npy so that
they can be scored like trained runs.

Usage: python frozen_nn.py <arch> [<arch> ...]
"""
import json, sys
from os.path import join
import numpy as np
import torch
import torch.nn.functional as F
from core import W, Net, get_source, get_test, to_float


@torch.no_grad()
def feats(model, x, res, bs=128):
    out = []
    for i in range(0, len(x), bs):
        xb = F.interpolate(to_float(x[i:i + bs], 'cuda'), size=res, mode='bilinear', antialias=True)
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(F.normalize(model(xb)[1].float(), dim=1).cpu())
    return torch.cat(out)


def main():
    m = json.load(open(join(W, 'manifest.json'))); classes, thumbs = m['sku_classes'], m['thumbs']
    tx, ty = get_test(classes, clean=True)
    for arch in sys.argv[1:]:
        model = Net(arch, 1).cuda().eval()
        res = 224 if arch.startswith('dinov3') else model.body.pretrained_cfg['input_size'][-1]
        q = feats(model, tx, res)
        for gal in ('thumb', 'fcr'):
            gx, gy = get_source(gal, classes, thumbs, 0)
            g = feats(model, gx, res); gy = torch.from_numpy(gy)
            if gal == 'fcr':   # class prototypes
                g = torch.stack([F.normalize(g[gy == c].mean(0), dim=0) for c in range(len(classes))]); gy = torch.arange(len(classes))
            pred = gy[(q @ g.T).argmax(1)].numpy()
            tag = arch.split('.')[0]
            np.save(join(W, 'results', f'Z_{tag}_{gal}_s0_testpred.npy'), pred)
            hit = pred == ty
            print(f'{arch:45s} {gal:6s} top1 {hit.mean()*100:5.1f}  macro {np.mean([hit[ty == c].mean() for c in np.unique(ty)])*100:5.1f}', flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
