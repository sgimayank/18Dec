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
