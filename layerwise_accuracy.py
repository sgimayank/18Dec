"""
layerwise_accuracy.py — does Fisher emotion visibility predict accuracy?
========================================================================
The layerwise Fisher analysis produced a paradox: emotion visibility
DEcreases with depth (L6 eta2_total 7.98 vs L18 3.63), yet the July
ablation claims L18 wins downstream. Two explanations imply opposite
strategies:
  (a) speaker-mixture confound inflates low-layer Fisher — illusory signal
  (b) visibility is not what accuracy needs; cluster-migration mediation
This experiment settles it empirically: fit the EXACT frozen v11 pipeline
independently per layer (K=4096, seed 42, same everything) and compare
WA/UA. If L6/L12 beat L18, the layer assumption itself was wrong and the
whole program should shift layers. If L18 still wins despite lower
visibility, mediation is real — cluster structure, not raw visibility,
is the currency.

NOTE on method discipline: comparing layers on the Session5 test set is
exploratory characterization (the July ablation did the same). Final
layer-choice claims should be frozen with a validation split later.

Prereq: layers 6/12/24 extracted (layerwise_fisher.py already did this on
the instance) + layer18 from setup_data.py. If any layer is missing its
files, that layer is skipped gracefully. Runtime ~3-4 min per layer on L4.
"""

import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from reweight_experiment import (
    TorchGMMv3, tfidf_transform, load_weighted, DIMS, K, EM_ITER,
    VAR_FLOOR, CHUNK_SIZE, INIT_METHOD, TEMPERATURE, EMOTIONS6,
    OUT_DIR, DRIVE_BACKUP, SEED,
)
from layerwise_fisher import ensure_layer

RESULTS_DIR = Path('/content/h22_layerwise')
LAYERS = [6, 12, 18, 24]


def evaluate(soft_counts, df):
    from sklearn.linear_model import LogisticRegression
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    X = tfidf_transform(soft_counts, train_idx)
    y = df['emotion'].values
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                             random_state=SEED, n_jobs=-1)
    clf.fit(X[train_idx], y[train_idx])
    preds = clf.predict(X[test_idx])
    truth = y[test_idx]
    WA = float((preds == truth).mean() * 100)
    recalls = {}
    for e in EMOTIONS6:
        m = truth == e
        if m.sum() > 0:
            recalls[e] = float((preds[m] == e).mean() * 100)
    UA = float(np.mean(list(recalls.values())))
    return {'WA': WA, 'UA': UA, 'recalls': recalls}


def run_layer(layer, df, device, n_workers):
    base = Path(f'/content/extracted_features_layer{layer}/utterancewise')
    if not base.exists():
        print(f'  layer {layer}: files missing — skipped')
        return None

    # remap index paths to this layer's tree
    lookup = {f.stem: str(f) for f in base.rglob('*.npy')}
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    n = len(df)

    train_paths, missing = [], 0
    for i in train_idx:
        p = lookup.get(df.iloc[i]['utterance_id'])
        if p is None:
            missing += 1
        else:
            train_paths.append((len(train_paths), p, int(df.iloc[i]['num_frames'])))
    if missing:
        print(f'  layer {layer}: {missing} train utterances missing — skipped')
        return None

    # load train slab
    total_frames = sum(fr for _, _, fr in train_paths)
    slab = np.empty((total_frames, DIMS), dtype=np.float32)
    offsets = np.zeros(len(train_paths) + 1, dtype=np.int64)
    for k, (_, _, fr) in enumerate(train_paths):
        offsets[k + 1] = offsets[k] + fr
    ones = np.ones(DIMS, dtype=np.float32)
    arrs = load_weighted([p for _, p, _ in train_paths], ones, n_workers)
    ok = np.ones(len(train_paths), dtype=bool)
    for k, a in enumerate(arrs):
        if a is None or a.shape[0] != train_paths[k][2]:
            ok[k] = False
            continue
        slab[offsets[k]:offsets[k + 1]] = a
    del arrs

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tf_ = time.time()
    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                     init_method=INIT_METHOD, temperature=TEMPERATURE)
    gmm.fit(slab, verbose=False)
    fit_s = time.time() - tf_

    soft_counts = np.zeros((n, K), dtype=np.float32)
    for k, (pos, _, _) in enumerate(train_paths):
        if not ok[k]:
            continue
        i = train_idx[pos]
        soft_counts[i] = gmm.predict_proba(slab[offsets[k]:offsets[k + 1]]).sum(axis=0)
    del slab
    torch.cuda.empty_cache()

    test_paths = [lookup.get(df.iloc[i]['utterance_id']) for i in test_idx]
    arrs = load_weighted([p for p in test_paths if p is not None], ones, n_workers)
    j = 0
    for k, i in enumerate(test_idx):
        if test_paths[k] is None:
            continue
        a = arrs[j]; j += 1
        if a is None:
            continue
        soft_counts[i] = gmm.predict_proba(a).sum(axis=0)
    del gmm, arrs
    torch.cuda.empty_cache()

    res = evaluate(soft_counts, df)
    res['fit_s'] = fit_s
    np.save(RESULTS_DIR / f'hists_layer{layer}.npy', soft_counts)
    return res


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    n_workers = min(os.cpu_count() or 2, 8)

    results = {}
    for layer in LAYERS:
        cache = RESULTS_DIR / f'res_layer{layer}.pkl'
        if cache.exists():
            with open(cache, 'rb') as f:
                results[layer] = pickle.load(f)
            print(f'layer {layer}: cached WA {results[layer]["WA"]:.2f}')
            continue
        # self-sufficient on fresh instances: download+extract if missing
        try:
            from google.colab import drive
            if not Path('/content/drive/MyDrive').exists():
                drive.mount('/content/drive')
        except Exception:
            pass
        print(f'\nlayer {layer}: ensuring files, then fitting frozen v11 pipeline...')
        if ensure_layer(layer) is None:
            print(f'  layer {layer}: unavailable — skipped')
            continue
        tl = time.time()
        res = run_layer(layer, df, device, n_workers)
        if res is not None:
            results[layer] = res
            with open(cache, 'wb') as f:
                pickle.dump(res, f)
            print(f'  layer {layer}: WA {res["WA"]:.2f} | UA {res["UA"]:.2f} '
                  f'({(time.time()-tl)/60:.1f} min)')

    print(f"\n{'='*70}\nLAYER x ACCURACY vs LAYER x FISHER VISIBILITY\n{'='*70}")
    print(f"{'layer':>6} {'WA':>7} {'UA':>7}  per-class recall")
    for layer in sorted(results):
        r = results[layer]
        print(f"L{layer:>4} {r['WA']:>6.2f} {r['UA']:>6.2f}  "
              + ' '.join(f'{e}:{r["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
    print('\nreference — Fisher eta2_total per layer: L6 7.98 | L12 5.79 | L18 3.63 | L24 4.52')
    print('reference — July ablation claimed L18 best (config/noise differences possible)')
    print('\nreading:')
    print('  if WA order matches eta2 order (L6 best): Fisher visibility was real,')
    print('    layer assumption wrong — shift program to winning layer')
    print('  if L18/L24 win despite lower eta2: mediation confirmed — cluster')
    print('    structure matters more than raw visibility, program stays on L18')
    print('  noise floor ~ +/-1 WA: differences inside that band are inconclusive')

    with open(RESULTS_DIR / 'layerwise_accuracy.pkl', 'wb') as f:
        pickle.dump(results, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h22_layerwise')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(RESULTS_DIR, dst)
            print(f'\nbacked up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
