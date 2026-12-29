"""Data sources, the perspective-warp helper and the model, shared by every script.

Sources (comma separated, --sources of train.py):
  thumb            the reference thumbnails (white background)
  paste            matted thumbnail pasted on a random texture (2D cut-paste)
  <render set>     a folder of renders/ : fcr (crumple, rasterised), fflat (flat sheet), fmesh (bag mesh),
                   fcrm (crumple, rasterised on the view list of ccr), ccr (crumple, path-traced), photo (path-traced shelf scene), ...
  real:K           K real crops per SKU from crops/pool (K=all for every crop)
  <source>@N       N random images per SKU from a source

SYN_ROOT is the dataset folder (chips or cleaning).
"""
import glob
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from os import listdir, makedirs
from os.path import exists, join, splitext

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

W = os.environ.get('SYN_ROOT', '.')   # dataset folder
DTD = os.environ.get('DTD_DIR', 'dtd/images')   # Describable Textures Dataset
DINOV3_DIR = os.environ.get('DINOV3_DIR', 'dinov3')   # clone of the DINOv3 repository with the checkpoints inside
TRAIN_RES, TEST_RES = 256, 224
N_PASTE = 55
# file-name pattern of renders; the raw archive had such files mixed into the crop folders (none in the release)
OLD_RENDER = re.compile(r'-\d{3}_-?\d{2,3}_-?\d{2,3}_-?\d{2,3}\.jpg$')


LETTERBOX = False   # set by train.py --letterbox before any data is loaded; caches are kept apart


def _load(args):
    path, res = args
    try:
        im = Image.open(path).convert('RGB')
        if LETTERBOX:   # keep the aspect ratio: fit inside res x res, pad with mid-grey
            k = res / max(im.size); im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BICUBIC)
            sq = Image.new('RGB', (res, res), (124, 116, 104)); sq.paste(im, ((res - im.width) // 2, (res - im.height) // 2))
            return np.asarray(sq)
        return np.asarray(im.resize((res, res), Image.BICUBIC))
    except Exception as e:  # unreadable file
        print('bad image', path, e)
        return np.zeros((res, res, 3), np.uint8)


def load_many(paths, res):
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(_load, [(p, res) for p in paths])))


def cached(name, build):
    makedirs(join(W, 'cache'), exist_ok=True)
    name = name + ('_lb' if LETTERBOX else '')
    fx, fy = join(W, 'cache', name + '_x.npy'), join(W, 'cache', name + '_y.npy')
    if not exists(fy):
        x, y = build()
        np.save(fx, x)
        np.save(fy, y)
    return np.load(fx, mmap_mode='r'), np.load(fy)


def build_paste(classes, thumbs):
    rng = random.Random(0)
    bgs = sorted(glob.glob(join(DTD, '**', '*.jpg'), recursive=True))
    xs, ys = [], []
    for ci, c in enumerate(classes):
        for t in thumbs[c]:
            p = join(W, 'mattes', splitext(t)[0] + '.png')
            if not exists(p):
                continue
            fg = Image.open(p).convert('RGBA')
            bbox = fg.getchannel('A').point(lambda v: 255 if v > 10 else 0).getbbox()
            if bbox is None:
                continue
            fg = fg.crop(bbox)
            for _ in range(N_PASTE):
                m = rng.uniform(0, 0.1)
                cw, ch = int(fg.width * (1 + 2 * m)), int(fg.height * (1 + 2 * m))
                bg = Image.open(rng.choice(bgs)).convert('RGB').resize((cw, ch))
                bg.paste(fg, (int(fg.width * m), int(fg.height * m)), fg)
                xs.append(np.asarray(bg.resize((TRAIN_RES, TRAIN_RES), Image.BICUBIC)))
                ys.append(ci)
    return np.stack(xs), np.array(ys)


def get_source(name, classes, thumbs, seed):
    if '@' in name:  # e.g. fcr@14 -> 14 random images per class from that source
        base, n = name.split('@')
        x, y = get_source(base, classes, thumbs, seed)
        rng = np.random.RandomState(seed)
        idx = np.sort(np.concatenate([rng.permutation(np.where(y == c)[0])[: int(n)] for c in np.unique(y)]))
        return x[idx], y[idx]
    if name == 'thumb':
        def build():
            pl = [(join(W, 'thumbnails', t), ci) for ci, c in enumerate(classes) for t in thumbs[c]]
            return load_many([p for p, _ in pl], TRAIN_RES), np.array([l for _, l in pl])
        return cached('thumb', build)
    if name == 'paste':
        return cached('paste', lambda: build_paste(classes, thumbs))
    if exists(join(W, 'renders', name)):   # any render set, e.g. fcr, fflat, fmesh, fcrm, ccr, photo
        def build():
            pl = []
            for ci, c in enumerate(classes):
                for t in thumbs.get(c, []):
                    for p in sorted(glob.glob(join(W, 'renders', name, splitext(t)[0], '*.jpg'))):
                        pl.append((p, ci))
            return load_many([p for p, _ in pl], TRAIN_RES), np.array([l for _, l in pl])
        return cached(name, build)
    if name.startswith('real:'):
        def build():
            test_names = {f for c in classes for f in listdir(join(W, 'crops', 'test', c))}
            pl = []
            for ci, c in enumerate(classes):
                d = join(W, 'crops', 'pool', c)
                for f in sorted(listdir(d)) if exists(d) else []:
                    if f not in test_names and not OLD_RENDER.search(f):
                        pl.append((join(d, f), ci))
            return load_many([p for p, _ in pl], TRAIN_RES), np.array([l for _, l in pl])
        x, y = cached('real2', build)
        k = name.split(':')[1]
        if k == 'all':
            return x, y
        rng = np.random.RandomState(seed)
        idx = np.concatenate([rng.permutation(np.where(y == c)[0])[: int(k)] for c in np.unique(y)])
        idx.sort()
        return x[idx], y[idx]
    raise ValueError(name)


def get_test(classes, clean=False):
    """The test crops, in sorted order per SKU (clean=True also filters render-named files; a no-op on the release)."""
    def build():
        pl = [(join(W, 'crops', 'test', c, f), ci) for ci, c in enumerate(classes)
              for f in sorted(listdir(join(W, 'crops', 'test', c))) if not (clean and OLD_RENDER.search(f))]
        return load_many([p for p, _ in pl], TEST_RES), np.array([l for _, l in pl])
    return cached('test2' if clean else 'test', build)


# ---------------------------------------------------------------- perspective warp
def _homography(dst, src):
    """Batched H with src ~ H @ dst. dst, src: B x 4 x 2."""
    B = dst.size(0)
    x, y, u, v = dst[..., 0], dst[..., 1], src[..., 0], src[..., 1]
    z, o = torch.zeros_like(x), torch.ones_like(x)
    A = torch.cat([torch.stack([x, y, o, z, z, z, -u * x, -u * y], -1),
                   torch.stack([z, z, z, x, y, o, -v * x, -v * y], -1)], 1)
    b = torch.cat([u, v], 1).unsqueeze(-1)
    h = torch.linalg.solve(A, b).squeeze(-1)
    return torch.cat([h, torch.ones(B, 1, device=h.device)], 1).view(B, 3, 3)


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, arch, ncls):
        super().__init__()
        if arch.startswith('dinov3'):
            ckpt = sorted(f for f in listdir(DINOV3_DIR) if f.startswith(arch + '_') and f.endswith('.pth'))[0]
            self.body = torch.hub.load(DINOV3_DIR, arch, source='local', weights=join(DINOV3_DIR, ckpt))
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            dim = self.body.embed_dim
        else:
            self.body = timm.create_model(arch, pretrained=True, num_classes=0)
            mean, std = self.body.pretrained_cfg['mean'], self.body.pretrained_cfg['std']
            dim = self.body.num_features
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
        self.head = nn.Linear(dim, ncls)

    def forward(self, x):
        f = self.body((x - self.mean) / self.std)
        return self.head(f), f


def to_float(xb, dev):
    return torch.from_numpy(np.ascontiguousarray(xb)).to(dev).permute(0, 3, 1, 2).float() / 255
