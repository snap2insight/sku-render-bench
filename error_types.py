"""Error taxonomy for an arm: is the wrong prediction a size variant of the same product, a sibling of the same
brand, or another brand?  Product names from sku_titles.json.   Usage: python error_types.py V_fcr V_realall"""
import glob, json, re, sys
from os import listdir
from os.path import join
import numpy as np
from core import W
classes = json.load(open(join(W, 'manifest.json')))['sku_classes']
T = json.load(open(join(W, 'sku_titles.json')))
SIZE = re.compile(r',?\s*\b(party|family|sharing|share|big|snack|large|xxl|xl|mega|grab|value)\s+(size|bag|pack)\b|,?\s*\b\d+(\.\d+)?\s*(oz|ounce|ct|count)\b', re.I)
norm = lambda t: re.sub(r'\s+', ' ', SIZE.sub('', t)).strip().lower()
brand = lambda t: t.split(',')[0].strip().lower()
y = np.array([ci for ci, c in enumerate(classes) for f in sorted(listdir(join(W, 'crops', 'test', c)))])
bad = {classes.index(c) for c in json.load(open(join(W, 'ref_audit.json')))['no_matching_reference']}
named = np.array([classes[c] in T for c in range(len(classes))])
print('classes with a product name:', named.sum(), '/', len(classes))
for arm in sys.argv[1:]:
    tot = {'no matching reference': 0, 'same product, other size': 0, 'same brand, other product': 0, 'other brand': 0, 'unnamed': 0}; n = 0
    for f in sorted(glob.glob(join(W, 'results', arm + '_s[0-9]_testpred.npy'))):
        p = np.load(f); n += 1
        for t, q in zip(y[p != y], p[p != y]):
            if t in bad: k = 'no matching reference'
            elif not (named[t] and named[q]): k = 'unnamed'
            elif norm(T[classes[t]]) == norm(T[classes[q]]): k = 'same product, other size'
            elif brand(T[classes[t]]) == brand(T[classes[q]]): k = 'same brand, other product'
            else: k = 'other brand'
            tot[k] += 1
    s = sum(tot.values())
    print(arm, f'seeds {n}, error rate {s / n / len(y) * 100:.1f}%:', ' | '.join(f'{k} {v / s * 100:.1f}%' for k, v in tot.items()))
