"""Train a closed-set SKU classifier on synthetic and/or real sources and score it on real shelf crops.

Every run is scored on the crops of crops/pool ("val"; never trained on by zero-real runs) and, with --final, on
crops/test.  Writes results/<name>_s<seed>.json and the predictions next to it.  See runs/ for the exact commands.
"""
import argparse
import json
import math
import random
import time
from os import makedirs
from os.path import join

import numpy as np
import torch
import torch.nn.functional as F

from core import W, Net, _homography, get_source, get_test, to_float


def augment(x, a, out):
    """x: B x 3 x H x W in [0, 1]; a: argparse namespace with augmentation knobs."""
    B, dev = x.size(0), x.device

    def coin(p):
        return (torch.rand(B, device=dev) < p).view(B, 1, 1, 1)

    x = torch.where(coin(a.hflip), x.flip(3), x)
    x = torch.where(coin(a.vflip), x.flip(2), x)
    x = torch.where(coin(a.rot90), x.transpose(2, 3).flip(3), x)

    # neighbour bleed: widen the field of view so strips of other products appear at the left/right edges
    if a.nbr_p > 0:
        canvas = torch.cat([x[torch.randperm(B, device=dev)], x, x[torch.randperm(B, device=dev)]], 3)
        on = (torch.rand(B, device=dev) < a.nbr_p).float()
        la = torch.rand(B, device=dev) * a.nbr_max * on
        rb = torch.rand(B, device=dev) * a.nbr_max * on
        u0, u1 = -(1 + 2 * la) / 3, (1 + 2 * rb) / 3
        lin = torch.linspace(0, 1, x.size(3), device=dev).view(1, 1, -1)
        gx = (u0.view(B, 1, 1) + (u1 - u0).view(B, 1, 1) * lin).expand(B, x.size(2), -1)
        gy = torch.linspace(-1, 1, x.size(2), device=dev).view(1, -1, 1).expand(B, -1, x.size(3))
        x = F.grid_sample(canvas, torch.stack([gx, gy], -1), mode='bilinear', padding_mode='border', align_corners=True)

    # random resized crop + perspective in one warp
    area = torch.empty(B, device=dev).uniform_(a.rrc_min, 1)
    logr = torch.empty(B, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3))
    w = (area * torch.exp(logr)).sqrt().clamp(max=1)
    h = (area / torch.exp(logr)).sqrt().clamp(max=1)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    corners = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], device=dev)
    wh = torch.stack([w, h], 1).unsqueeze(1)
    src = corners.unsqueeze(0) * wh + torch.stack([cx, cy], 1).unsqueeze(1)
    jit = torch.rand(B, 4, 2, device=dev) * a.persp_ds * wh * -corners.unsqueeze(0)
    src = src + jit * (torch.rand(B, 1, 1, device=dev) < a.persp_p)
    H = _homography(corners.unsqueeze(0).expand(B, -1, -1), src)
    lin = torch.linspace(-1 + 1 / out, 1 - 1 / out, out, device=dev)
    gy, gx = torch.meshgrid(lin, lin, indexing='ij')
    g = torch.stack([gx, gy, torch.ones_like(gx)], -1).view(1, -1, 3).expand(B, -1, -1)
    p = g @ H.transpose(1, 2)
    grid = (p[..., :2] / p[..., 2:].clamp(min=1e-6)).view(B, out, out, 2)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

    # occluders: a patch of another product anywhere, and a bright price-tag-like strip at the bottom edge
    if a.occ_p > 0 or a.tag_p > 0:
        yy = torch.linspace(0, 1, out, device=dev).view(1, 1, out, 1)
        xx = torch.linspace(0, 1, out, device=dev).view(1, 1, 1, out)

        def box(p, w_rng, h_rng, bottom):
            bw = torch.empty(B, 1, 1, 1, device=dev).uniform_(*w_rng)
            bh = torch.empty(B, 1, 1, 1, device=dev).uniform_(*h_rng)
            x0 = torch.rand(B, 1, 1, 1, device=dev) * (1 - bw)
            y0 = (1 - bh) if bottom else torch.rand(B, 1, 1, 1, device=dev) * (1 - bh)
            return (xx >= x0) & (xx <= x0 + bw) & (yy >= y0) & (yy <= y0 + bh) & coin(p)

        m = box(a.occ_p, (0.1, 0.4), (0.1, 0.4), False)
        x = torch.where(m, x[torch.randperm(B, device=dev)].flip(3), x)
        m = box(a.tag_p, (0.2, 0.6), (0.06, 0.2), True)
        tag = torch.rand(B, 3, 1, 1, device=dev) * 0.3 + 0.7
        x = torch.where(m, tag + 0.05 * torch.randn_like(x), x).clamp(0, 1)

    # resolution loss: downsample to a random small size and back
    if a.lowres_p > 0:
        s = random.randint(a.lowres_min, out)
        lo = F.interpolate(F.interpolate(x, size=s, mode='bilinear', antialias=True), size=out, mode='bilinear')
        x = torch.where(coin(a.lowres_p), lo, x)

    # gaussian blur with per-sample sigma
    if a.blur_p > 0:
        sig = torch.empty(B, device=dev).uniform_(0.1, a.blur_max)
        sig = torch.where(torch.rand(B, device=dev) < a.blur_p, sig, torch.full_like(sig, 1e-3))
        k = torch.arange(-4, 5, device=dev).float()
        ker = torch.exp(-k.view(1, -1) ** 2 / (2 * sig.view(-1, 1) ** 2))
        ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(3, 0)
        xb = F.pad(x.reshape(1, B * 3, out, out), (4, 4, 0, 0), mode='reflect')
        xb = F.conv2d(xb, ker.view(B * 3, 1, 1, 9), groups=B * 3)
        xb = F.pad(xb, (0, 0, 4, 4), mode='reflect')
        x = F.conv2d(xb, ker.view(B * 3, 1, 9, 1), groups=B * 3).view(B, 3, out, out)

    # colour: brightness, saturation, contrast
    def fac(r):
        return torch.empty(B, 1, 1, 1, device=dev).uniform_(max(0, 1 - r), 1 + r)

    x = (x * fac(a.cj_b)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = (gray + (x - gray) * fac(a.cj_s)).clamp(0, 1)
    m = gray.mean((1, 2, 3), keepdim=True)
    x = (m + (x - m) * fac(a.cj_c)).clamp(0, 1)
    return x


@torch.no_grad()
def evaluate(model, x, y, res, bs=256):
    model.eval()
    preds = []
    for i in range(0, len(x), bs):
        xb = to_float(x[i:i + bs], 'cuda')
        if xb.size(-1) != res:
            xb = F.interpolate(xb, size=res, mode='bilinear', antialias=True)
        with torch.autocast('cuda', dtype=torch.float16):
            preds.append(model(xb)[0].argmax(1).cpu())
    pred, y = torch.cat(preds).numpy(), np.asarray(y)
    hit = pred == y
    return {'top1': float(hit.mean()), 'macro_top1': float(np.mean([hit[y == c].mean() for c in np.unique(y)]))}, pred


@torch.no_grad()
def class_loss(model, x, idx, y, ncls, args, aug, bs=256):
    """Mean cross-entropy per class over x[idx] (optionally under the training augmentation). NaN = class absent."""
    model.eval()
    tot, cnt = np.zeros(ncls), np.zeros(ncls)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        xb = to_float(x[np.sort(j)], 'cuda')
        yb = torch.tensor(y[np.sort(j)], device='cuda')
        xb = augment(xb, args, args.res) if aug else F.interpolate(xb, size=args.res, mode='bilinear', antialias=True)
        with torch.autocast('cuda', dtype=torch.float16):
            l = F.cross_entropy(model(xb)[0].float(), yb, reduction='none').cpu().numpy()
        np.add.at(tot, yb.cpu().numpy(), l)
        np.add.at(cnt, yb.cpu().numpy(), 1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adaptive', default='', help='n0,step,rounds: start with n0 views per class, after each of '
                    'rounds-1 checkpoints give `step` more views to the weakest quarter of classes')
    ap.add_argument('--adaptive_guide', default='synth', choices=['synth', 'val', 'random'],
                    help='weakness measured on held-out augmented renders, on pool crops, or classes picked at random')
    ap.add_argument('--name', required=True)
    ap.add_argument('--sources', required=True)
    ap.add_argument('--arch', default='nextvit_small.bd_ssld_6m_in1k')
    ap.add_argument('--iters', type=int, default=1000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--head_mult', type=float, default=10)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--ls', type=float, default=0.1)
    ap.add_argument('--mix', default='mixup', choices=['mixup', 'cutmix', 'none'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--final', action='store_true', help='also evaluate the test set (finals only)')
    # augmentation knobs
    ap.add_argument('--hflip', type=float, default=0.25)
    ap.add_argument('--vflip', type=float, default=0.25)
    ap.add_argument('--rot90', type=float, default=0.25)
    ap.add_argument('--rrc_min', type=float, default=0.65)
    ap.add_argument('--persp_p', type=float, default=0.65)
    ap.add_argument('--persp_ds', type=float, default=0.4)
    ap.add_argument('--blur_p', type=float, default=0.6)
    ap.add_argument('--blur_max', type=float, default=5.0)
    ap.add_argument('--cj_b', type=float, default=0.0)
    ap.add_argument('--cj_s', type=float, default=0.95)
    ap.add_argument('--cj_c', type=float, default=1.0)
    ap.add_argument('--nbr_p', type=float, default=0.0)
    ap.add_argument('--nbr_max', type=float, default=0.25)
    ap.add_argument('--occ_p', type=float, default=0.0)
    ap.add_argument('--tag_p', type=float, default=0.0)
    ap.add_argument('--lowres_p', type=float, default=0.0)
    ap.add_argument('--lowres_min', type=int, default=48)
    ap.add_argument('--letterbox', action='store_true', help='keep aspect ratio (pad to square) instead of squashing')
    args = ap.parse_args()
    if args.letterbox:
        import core; core.LETTERBOX = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest = json.load(open(join(W, 'manifest.json')))
    classes, thumbs = manifest['sku_classes'], manifest['thumbs']
    ncls = len(classes)

    sources = []
    for s in args.sources.split(','):
        x, y = get_source(s, classes, thumbs, args.seed)
        by_cls = [np.where(y == c)[0] for c in range(ncls)]
        have = [c for c in range(ncls) if len(by_cls[c])]
        print(f'source {s}: {len(y)} images, {len(have)}/{ncls} classes', flush=True)
        sources.append((x, by_cls, have))
    dx, dy = get_source('real:all', classes, thumbs, 0)

    grow_at = {}
    if args.adaptive:
        assert len(sources) == 1, 'adaptive budget works on one source'
        n0, step, rounds = map(int, args.adaptive.split(','))
        ax, pool, have = sources[0]
        ay = np.zeros(len(ax), dtype=np.int64)
        for c in have:
            ay[pool[c]] = c
        rs = np.random.RandomState(args.seed)
        pool = [rs.permutation(q) for q in pool]
        chal = np.concatenate([q[:10] for q in pool])       # held-out renders that guide the adaptive sampler
        rest = [q[10:] for q in pool]
        count = np.array([min(n0, len(r)) for r in rest])
        sources[0] = (ax, [r[:k] for r, k in zip(rest, count)], have)
        grow_at = {args.iters * k // rounds for k in range(1, rounds)}

    model = Net(args.arch, ncls).cuda().to(memory_format=torch.channels_last)
    nparams = sum(p.numel() for p in model.body.parameters()) / 1e6
    opt = torch.optim.AdamW([{'params': model.body.parameters(), 'lr': args.lr},
                             {'params': model.head.parameters(), 'lr': args.lr * args.head_mult}], weight_decay=args.wd)
    warm = max(1, args.iters // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (args.iters - warm))))
    scaler = torch.amp.GradScaler('cuda')

    t0 = time.time()
    for it in range(args.iters):
        if it in grow_at:
            if args.adaptive_guide == 'synth':
                score = np.nanmean([class_loss(model, ax, chal, ay, ncls, args, True) for _ in range(2)], 0)
            elif args.adaptive_guide == 'val':
                score = class_loss(model, dx, np.arange(len(dx)), np.asarray(dy), ncls, args, False)
            else:
                score = np.random.rand(ncls)
            score = np.where(np.isnan(score), -1, score)
            weak = np.argsort(-score)[: ncls // 4]
            count[weak] = np.minimum(count[weak] + step, [len(rest[c]) for c in weak])
            sources[0] = (ax, [r[:k] for r, k in zip(rest, count)], have)
            print(f'it {it} grow: mean views/class {count.mean():.2f} max {count.max()} '
                  f'weak-class score {score[weak].mean():.3f} vs all {score[score >= 0].mean():.3f}', flush=True)
        model.train()
        xb, yb = [], []
        for _ in range(args.bs):
            x, by_cls, have = random.choice(sources)
            c = random.choice(have)
            xb.append(x[random.choice(by_cls[c])])
            yb.append(c)
        xb = augment(to_float(np.stack(xb), 'cuda'), args, args.res)
        yb = torch.tensor(yb, device='cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            if args.mix == 'cutmix':
                # single pass on cut-mixed images
                perm = torch.randperm(args.bs, device='cuda')
                lam = float(np.random.beta(1, 1))
                r = math.sqrt(1 - lam)
                cw, ch = int(args.res * r), int(args.res * r)
                x0, y0 = random.randint(0, args.res - cw), random.randint(0, args.res - ch)
                xb = xb.clone()
                xb[:, :, y0:y0 + ch, x0:x0 + cw] = xb[perm][:, :, y0:y0 + ch, x0:x0 + cw]
                lam = 1 - cw * ch / args.res ** 2
                logit = model(xb)[0].float()
                loss = lam * F.cross_entropy(logit, yb, label_smoothing=args.ls) + \
                    (1 - lam) * F.cross_entropy(logit, yb[perm], label_smoothing=args.ls)
            else:
                loss = F.cross_entropy(model(xb)[0].float(), yb, label_smoothing=args.ls)
                if args.mix == 'mixup':  # an extra mixed pass added to the clean loss
                    perm = torch.randperm(args.bs, device='cuda')
                    lam = torch.from_numpy(np.random.beta(1, 1, args.bs)).float().cuda()
                    mixed = lam.view(-1, 1, 1, 1) * xb + (1 - lam).view(-1, 1, 1, 1) * xb[perm]
                    lp = model(mixed)[0].float().log_softmax(1)
                    loss = loss - (lam * lp.gather(1, yb[:, None]).squeeze(1)
                                   + (1 - lam) * lp.gather(1, yb[perm][:, None]).squeeze(1)).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 200 == 0 or it == args.iters - 1:
            print(f'it {it} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
    train_s = time.time() - t0

    makedirs(join(W, 'results'), exist_ok=True)
    tag = f'{args.name}_s{args.seed}'
    dev, dpred = evaluate(model, dx, dy, args.res)
    res = {'val_top1': dev['top1'], 'val_macro': dev['macro_top1'], 'params_m': nparams, 'train_seconds': train_s}
    np.save(join(W, 'results', tag + '_valpred.npy'), dpred)
    if args.final:
        tx, ty = get_test(classes, clean=True)
        test, tpred = evaluate(model, tx, ty, args.res)
        res.update({'test_top1': test['top1'], 'test_macro': test['macro_top1']})
        np.save(join(W, 'results', tag + '_testpred.npy'), tpred)
    if args.adaptive:
        res.update({'views_mean': float(count.mean()), 'views_total': int(count.sum()), 'views_per_class': count.tolist()})
    res.update(vars(args))
    print('RESULT', json.dumps(res), flush=True)
    json.dump(res, open(join(W, 'results', tag + '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
