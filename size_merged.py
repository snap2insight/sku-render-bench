"""Cleaning benchmark: SKU and size-merged accuracy per run, on all crops and on the SKUs whose thumbnail shows
the shelf unit (MR).   Usage: python size_merged.py <cleaning folder>"""
import json, os, glob, sys, numpy as np
R = sys.argv[1]; cl = json.load(open(f"{R}/manifest.json"))["sku_classes"]; g = json.load(open(f"{R}/size_groups.json"))
gi = np.array([cl.index(g[c]) for c in cl])
ap = f"{R}/ref_audit.json"; bad = [cl.index(c) for c in json.load(open(ap))["no_matching_reference"]] if os.path.exists(ap) else []
for split, tag in [("pool", "val"), ("test", "test")]:
    y = np.array([ci for ci, c in enumerate(cl) for f in sorted(os.listdir(f"{R}/crops/{split}/{c}"))]); k = ~np.isin(y, bad)
    for f in sorted(glob.glob(f"{R}/results/*_{tag}pred.npy")):
        p = np.load(f); r = lambda v: f"{v.mean() * 100:5.1f}"
        print(f"{tag:4s} {os.path.basename(f)[:-len(tag) - 9]:24s} sku {r(p == y)}  size-merged {r(gi[p] == gi[y])} | MR({k.sum()}) sku {r((p == y)[k])}  size-merged {r((gi[p] == gi[y])[k])}")
