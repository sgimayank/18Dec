# 18Dec — H20 Fisher Dimension Analysis (WavLM-Large L18 / IEMOCAP)

Tests hypothesis **H20**: *variance ≠ relevance* — the dimensions of the
1024-dim WavLM embedding that carry emotion are the ones that are **stable
within an emotion but shift between emotions** (Fisher ratio), not
necessarily the high-variance ones.

Full method spec: see **METHODS.md**. Hypothesis registry:
`HYPOTHESES_WavLM_BoW_Dec18.txt` (H17–H20).

## Run on Google Colab — copy-paste cells

**Cell 1 — clone (or update) + setup data (~10 min first time, CPU runtime is fine):**

```python
import os
if not os.path.exists('/content/h20_repo'):
    !git clone https://github.com/sgimayank/18Dec.git /content/h20_repo
else:
    !git -C /content/h20_repo pull --ff-only
%cd /content/h20_repo
!python setup_data.py
```

**Cell 2 — build utterance index + duration groups (~2 min):**

```python
!python build_index.py
```

**Cell 3 — parallel Fisher analysis (~15-25 min on free CPU runtime):**

```python
!python fisher_analysis.py
```

**Cell 4 (optional) — inspect results interactively:**

```python
import pickle
import numpy as np

with open('/content/h20_outputs/fisher_results.pkl', 'rb') as f:
    R = pickle.load(f)

F = R['train']['global_F']
top = np.argsort(F)[::-1][:20]
print('top-20 emotion dimensions:', [(int(d), round(float(F[d]),1)) for d in top])
print('speaker consistency:', R.get('speaker_consistency'))
```

## Requirements

- The layer-18 zips must exist in *your* Google Drive at
  `My Drive/wavlmLarge_results/multi_layer_embeddings/layer18/`
  (they are **not** the gdown single-layer IDs — those are layer 24).
- Runtime: CPU-only is correct for this analysis. No GPU needed.
  (GPU becomes relevant only later, for the GMM re-clustering validation.)

## Files

| file | role |
|------|------|
| `setup_data.py` | Drive mount, layer-18 download/extract, ground truth, verification |
| `build_index.py` | utterance index pickle + 6–14-utterance duration groups |
| `fisher_analysis.py` | parallel Fisher: global / speakerwise / groupwise / chunkwise / bandwise |
| `METHODS.md` | exact method specification + interpretation decisions |

**Cell 5 (GPU runtime — L4) — the H21 reweight experiment (~30-60 min for 5 arms):**

```python
!git -C /content/h20_repo pull --ff-only
%cd /content/h20_repo
!python reweight_experiment.py
```

Requires cells 1-4 completed in the same runtime (embeddings + index +
utterance_stats). Results stream per arm, checkpoint after each arm,
back up to Drive/h21_reweight. Compares against the validated 57.36% WA
baseline at K=4096.

**Cell 6 (CPU instance) — journal-grade analysis bundle (~5-10 min, no downloads):**

```python
!git -C /content/h20_repo pull --ff-only
%cd /content/h20_repo
!python journal_analysis.py
```

Produces `/content/h20_outputs/journal/` (+ Drive backup): 8 publication
figures (PNG+PDF, 300dpi), CSV tables, and an auto-generated RESULTS.md
with every number. Includes the dimensional anatomy (which emotion pairs
each top dimension separates), the arousal/valence circumplex test, and
the cross-speaker geometry consistency matrix.

**Cell 7 (CPU instance) — cross-layer Fisher analysis (~45-60 min incl. downloads):**

```python
!python layerwise_fisher.py
```

THE why-does-L18-win experiment: downloads layers 6/12/24 (~24 GB),
computes Fisher spectra per layer, compares how much emotion signal each
layer exposes and how concentrated it is. Checkpoints per layer — safe to
interrupt and rerun.

**VALIDATED fresh-instance sequence (works — Drive mount MUST be in the
notebook cell, not inside !python):**

```python
import os
from google.colab import drive
drive.mount('/content/drive')

if not os.path.exists('/content/h20_repo'):
    !git clone https://github.com/sgimayank/18Dec.git /content/h20_repo
else:
    !git -C /content/h20_repo pull --ff-only

!mkdir -p /content/h20_outputs
%cd /content/h20_repo
!python setup_data.py        # only needed if embeddings missing on this instance
!python layerwise_fisher.py  # or journal_analysis.py / reweight experiment
```

**Cell 8 (GPU instance) — multi-seed decisive replication (~15-20 min):**

```python
!python reweight_seeds.py
```

Runs A0 (control) and A3 (utt alpha=2.0) across 3 independent GMM seeds,
paired by seed. Pre-registered verdict: if the hap/UA advantage of A3
replicates in >=2/3 seeds, the reweighting effect is real; if signs flip,
the single-seed sweep differences were noise. All histograms are saved to
Drive (`h21_reweight/hists/`) so downstream classifier analyses never
need to refit.

**Cell 9 (GPU instance) — H21 redux: metric-editing experiment (~12-15 min):**

```python
%cd /content/h20_repo
!git pull --ff-only
!python metric_edit_experiment.py
```

The mathematically correct test of the reweighting hypothesis: baseline
GMM fit once (frozen clusters), precision matrix edited at encoding time
as sigma_inv + lambda*diag(w) so the edit cannot be re-absorbed by
covariance estimation. Control arm lam=0 must reproduce A0 (~56.32 WA).
Dose-response in ANY direction is informative — unlike v1, this channel
is live. Requires embeddings present (run setup_data.py first on a fresh
instance) and restores stats/index from Drive automatically.

**Cell 10 (GPU) — H21 v3 train-time metric edit (~10 min):** `!python metric_train_experiment.py`
**Cell 11 (GPU) — speaker-centering causal test (~5 min):** `!python speaker_center_experiment.py`
