# Photorealism Is Overrated

Code and result files for the paper *Photorealism Is Overrated: Cheap 2.5D Synthesis Matches Path-Traced
Rendering for SKU Recognition from Thumbnails* (Balakumaran Nandagopal, Snap2Insight).

Paper: https://arxiv.org/abs/2612.47361

The method turns one product thumbnail into training images: the thumbnail's silhouette becomes a thin mesh,
simplex noise crumples it, and Blender's rasteriser renders it under a few lights and rotations. A small classifier
trained only on these renders is evaluated on real shelf crops.

The two benchmarks (thumbnails, mattes, real crops, all render sets) are distributed separately:

- salty snacks: https://huggingface.co/datasets/snap2insight/sku-transfer-chips
- household cleaning: https://huggingface.co/datasets/snap2insight/sku-transfer-cleaning

See their own READMEs. This repository holds the scripts, the exact command of every run in the paper, and the prediction file of
every run, so each table can be regenerated without training.

## Contents

| File | Purpose |
|---|---|
| `render_crumple.py` | The synthesis: silhouette mesh, crumple, rasterised or path-traced views (Blender) |
| `render_mesh.py` | Comparison arms: generic bag mesh, and the path-traced shelf scene (Blender) |
| `core.py` | Data sources, on-GPU augmentation, model |
| `train.py` | Trains and scores one run |
| `evaluate.py` | Chips: accuracy, photo-blocked bootstrap intervals, paired differences |
| `evaluate_cleaning.py`, `size_merged.py` | Household cleaning: the same, and size-merged accuracy |
| `frozen_nn.py` | Frozen-encoder baselines |
| `realism.py` | Distance of each synthetic set to real crops in feature space (KID, domain classifier) |
| `error_types.py` | Error breakdown by product name |
| `runs/chips.txt`, `runs/cleaning.txt` | One `train.py` command per run of the paper |
| `results/chips`, `results/cleaning` | Per-run settings and scores (`.json`) and predictions (`.npy`) |

## Setup

Python 3.10 or later with the packages in `requirements.txt` (the full environment of the reported runs is in
`results/chips/environment_pip_freeze.txt`), one CUDA GPU, and:

- **DINOv3**: a clone of the DINOv3 repository with the `dinov3_vits16` checkpoint inside it (and `vitb16`, `vitl16`
  for `frozen_nn.py` and `realism.py`). Set `DINOV3_DIR` to that folder. DINOv3 has its own licence.
- **Describable Textures Dataset** for backgrounds. Set `DTD_DIR` to its `images` folder.
- **A dataset folder** (chips or cleaning). Set `SYN_ROOT` to it.

Other backbones are loaded through `timm`.

## Regenerate the tables from the shipped predictions

```bash
export SYN_ROOT=/path/to/chips
ln -s $PWD/results/chips $SYN_ROOT/results
python evaluate.py -v                  # every chips number; compare with results/chips/finals.txt
python error_types.py V_fcr V_realall  # failure analysis

export SYN_ROOT=/path/to/cleaning
ln -s $PWD/results/cleaning $SYN_ROOT/results
PREFIX=A_ python evaluate_cleaning.py A_fcr   # chip recipe unchanged; compare with results/cleaning/finals_A.txt
PREFIX=P_ python evaluate_cleaning.py P_mix3  # adapted recipe; compare with results/cleaning/finals_P.txt
python size_merged.py $SYN_ROOT
```

`evaluate.py` reads `<name>_s<seed>_testpred.npy`, which holds the predicted class index of every test crop in
sorted order (SKU folders in manifest order, files sorted by name).

## Train

Each line of `runs/chips.txt` is one run. The main result is three runs, seeds 0 to 2 (`--seed` defaults to 0):

```bash
python train.py --name V_fcr --sources fcr --arch dinov3_vits16 --iters 2000 --lr 5e-05 --final
python train.py --name V_fcr --sources fcr --arch dinov3_vits16 --iters 2000 --lr 5e-05 --seed 1 --final
python train.py --name V_fcr --sources fcr --arch dinov3_vits16 --iters 2000 --lr 5e-05 --seed 2 --final
```

Notes:

- Training writes predictions to `$SYN_ROOT/results`. If that is the symlink to the shipped results, a run with a
  shipped name overwrites the shipped file; point it at a copy or use a new `--name`.
- Every run also prints its accuracy on the real-crop pool as a log line. Nothing in training uses that number.
- `evaluate.py` averages all seeds it finds. `MAXSEED=2 python evaluate.py` restricts every arm to seeds 0 to 2 and
  gives the three-seed figures (`results/chips/finals_s2.txt`), which the ablation tables use.
- `evaluate.py` prints the sample standard deviation over seeds; `evaluate_cleaning.py` prints the population one.
- The cut-paste arm draws its backgrounds from the sorted texture list. The reported runs used the unsorted listing
  of our file system, so a retrained cut-paste arm will not match image for image.

The first use of a source builds an array cache under `$SYN_ROOT/cache` (a few GB in total). A run takes about
20 minutes on a Tesla T4. Runs are not bit-reproducible across hardware: two repeats of `V_fcr` seed 0 on a
Tesla T4 gave 84.09 and 84.13, against 84.11 for the shipped run, so expect differences of a few hundredths of a
point.

Run names used in the paper:

| Name | Training images |
|---|---|
| `V_thumb`, `V_paste` | thumbnails with 2D augmentation; cut-paste on textures |
| `V_fflat`, `V_fmesh`, `V_fcr` | flat sheet, generic bag mesh, crumple (55 views per thumbnail) |
| `V_fcr14`, `V_fmesh14`, `V_photo14` | crumple, bag mesh, path-traced shelf scene at 14 images per SKU |
| `V_ccr`, `V_fcrm` | the matched pair: crumple path-traced, and rasterised on the same view list |
| `V_fcr5`, `V_fcr11`, `V_fcr28` | crumple at 5, 11, 28 images per SKU |
| `V_real1`, `V_real5`, `V_real10`, `V_realall` | real crops only |
| `V_fcr_real1`, `V_fcr_real5`, `V_fcr_real10` | crumple plus real crops |
| `VT_real1`, `VT_real5`, `VT_real10` | real crops only, with the recipe retuned for each budget on pool crops (no mixup term; mild augmentation; 4,000 steps) |
| `V_fcrn` | crumple with a new noise field for every view: `--sources fcr` on renders made with `SYN_NOISE=view` (keep them in a separate `SYN_ROOT`, they replace the `fcr` set) |
| `V_nomix_*`, `V_mild_*` | without the mixup term; with mild augmentation |
| `V_shelf` | crumple with shelf-style augmentation |
| `VN_*` | the same sets with NextViT-S |
| `Vrep_fcr` | a repeat of `V_fcr` seed 0, to confirm determinism |
| `Z_*` | frozen encoders (`frozen_nn.py`) |

For the cleaning benchmark, `A_*` runs use the chip recipe unchanged and `P_*` runs the adapted recipe. The
`B`, `C` and `D` runs are the validation-only exploration behind the adapted recipe; some of them use render sets
that are not in the dataset release (`fflat2`, `fbulge`, `fturn`) and can be rendered with `render_crumple.py`.

Frozen encoders and feature distances:

```bash
python frozen_nn.py dinov3_vits16 dinov3_vitb16 dinov3_vitl16 vit_base_patch16_clip_224.laion2b \
    vit_base_patch16_siglip_256.v2_webli vit_large_patch16_siglip_256.v2_webli
python realism.py thumb paste fflat fmesh fcr fcrm ccr photo
```

## Render

The released datasets already contain every render set. To render again, or for new thumbnails, use Blender 3.0
with `numpy`, `scipy`, `Pillow` and `opensimplex` importable from Blender's Python (`SYN_PYLIBS` may point at a
folder that holds them; with `numba` in it the noise is compiled and rendering is much faster). The input is a
matte: an RGBA image of the product on a transparent ground.

```bash
export DTD_DIR=/path/to/dtd/images SYN_TAA=8 SYN_TRIM=0 SYN_RES=384
# crumple, rasterised, 55 views (fcr); "flat" instead of "crumple" gives the flat sheet (fflat)
blender -b -P render_crumple.py -- matte.png out/fcr eevee crumple
# the matched pair: one seeded list of 14 views, rasterised (fcrm) and path-traced (ccr)
SYN_VIEWS=14 blender -b -P render_crumple.py -- matte.png out/fcrm eevee crumple
SYN_VIEWS=14 SYN_SPP=24 SYN_DENOISE=1 blender -b -P render_crumple.py -- matte.png out/ccr cycles crumple
# generic bag mesh (fmesh) and path-traced shelf scene (photo)
SYN_RES_MESH=768 blender -b -P render_mesh.py -- matte.png out/fmesh mesh
blender -b -P render_mesh.py -- matte.png out/photo photo 14
```

`render_mesh.py` uses two assets from `assets/`:

- `assets/bag.obj`, the pillow-bag mesh used for the paper (`BAG_OBJ` selects another). It was adapted from a
  freely usable model.
- `assets/hdri/`, the 24 indoor environment maps used for the path-traced scene (`HDRI_DIR` selects another
  folder). They come from Poly Haven and are in the public domain (CC0).

Render times measured on an idle Tesla T4 are in `results/chips/render_timings.txt`.

## Licence

The code is released under the PolyForm Noncommercial License 1.0.0 (`LICENSE.md`): free for non-commercial
use. The datasets carry their own licence.

Required Notice: Copyright (c) 2026 Snap2Insight Inc.

## Citation

```bibtex
@misc{nandagopal2026photorealism,
  title  = {Photorealism Is Overrated: Cheap 2.5D Synthesis Matches Path-Traced Rendering for SKU Recognition from Thumbnails},
  author = {Nandagopal, Balakumaran},
  year   = {2026},
  eprint = {2612.47361},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url    = {https://arxiv.org/abs/2612.47361}
}
```
