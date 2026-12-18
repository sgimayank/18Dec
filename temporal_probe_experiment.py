"""
temporal_probe_experiment.py — is emotion in the ORDER, not the bag?
====================================================================
Every representation in this program so far is permutation-invariant: a
histogram counts WHICH clusters fired, never WHEN. But emotion is
fundamentally temporal-prosodic — pitch arcs, speaking-rate dynamics,
rise/fall contours. If the ceiling we keep hitting (~56-57 WA, with every
readout-side intervention capped at +1) is structural, this is the
structural suspect.

MINIMAL order-sensitive probe: encode each utterance, then concatenate
positional-split histograms:
  control: 1 x 4096  (the bag — exact v11 reproduction check)
  halves:  2 x 4096  (first-half counts || second-half counts)
  thirds:  3 x 4096
Same GMM, same frames, same LR — the ONLY difference is whether position
within the utterance is represented. One encoding pass, all arms derived
from the same posteriors: exact zero-noise comparisons.

Also saves the fitted GMM checkpoint to Drive — future experiments never
need to refit the baseline again.

Runtime ~5 min on L4.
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

RESULTS_DIR = Path('/content/h25_temporal')
MODEL_PATH = RESULTS_DIR / 'gmm_control_k4096.pt'


def evaluate(X, y, train_idx, test_idx):
    from sklearn.linear_model import LogisticRegression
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


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass

    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    n_workers = min(os.cpu_count() or 2, 8)

    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    n = len(df)
    y = df['emotion'].values

    # ── fit or load the baseline GMM ───────────────────────────────────
    if MODEL_PATH.exists():
        print('loading cached baseline GMM checkpoint...')
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        state = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        gmm.load_state(state)
        need_fit = False
    else:
        need_fit = True

    # ── load data ──────────────────────────────────────────────────────
    ones = np.ones(DIMS, dtype=np.float32)
    print('loading train slab + test arrays...')
    tl = time.time()
    train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
    train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
    slab_tr = np.empty((sum(train_frames), DIMS), dtype=np.float32)
    offsets = np.zeros(len(train_idx) + 1, dtype=np.int64)
    for k in range(len(train_idx)):
        offsets[k + 1] = offsets[k] + train_frames[k]
    arrs = load_weighted(train_paths, ones, n_workers)
    for k, a in enumerate(arrs):
        if a is not None and a.shape[0] == train_frames[k]:
            slab_tr[offsets[k]:offsets[k + 1]] = a
    del arrs
    test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
    test_arrs = load_weighted(test_paths, ones, n_workers)
    print(f'  loaded in {(time.time()-tl)/60:.1f} min')

    if need_fit:
        print(f'fitting baseline GMM K={K} (seed {SEED})...')
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        tf_ = time.time()
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        gmm.fit(slab_tr, verbose=True)
        print(f'  GMM fit: {time.time()-tf_:.0f}s')
        torch.save(gmm.state(), MODEL_PATH)
        print(f'  checkpoint saved: {MODEL_PATH}')

    # ── ONE encoding pass — all positional arms from same posteriors ───
    print('encoding all utterances once, splitting positionally...')
    te = time.time()
    counts_full = np.zeros((n, K), dtype=np.float32)
    counts_half = np.zeros((n, 2 * K), dtype=np.float32)
    counts_third = np.zeros((n, 3 * K), dtype=np.float32)

    def fill(P, i):
        T = P.shape[0]
        counts_full[i] = P.sum(axis=0)
        h = T // 2
        counts_half[i, :K] = P[:h].sum(axis=0)
        counts_half[i, K:] = P[h:].sum(axis=0)
        t1, t2 = T // 3, 2 * T // 3
        counts_third[i, :K] = P[:t1].sum(axis=0)
        counts_third[i, K:2 * K] = P[t1:t2].sum(axis=0)
        counts_third[i, 2 * K:] = P[t2:].sum(axis=0)

    for k, i in enumerate(train_idx):
        P = gmm.predict_proba(slab_tr[offsets[k]:offsets[k + 1]])
        fill(P, i)
    del slab_tr
    torch.cuda.empty_cache()
    for k, i in enumerate(test_idx):
        if test_arrs[k] is not None:
            P = gmm.predict_proba(test_arrs[k])
            fill(P, i)
    print(f'  encoded in {(time.time()-te)/60:.1f} min')

    # ── evaluate arms ──────────────────────────────────────────────────
    arms = [('control_bag', counts_full), ('halves_2x4096', counts_half),
            ('thirds_3x4096', counts_third)]
    results = {}
    for name, counts in arms:
        X = tfidf_transform(counts, train_idx)
        res = evaluate(X, y, train_idx, test_idx)
        results[name] = res
        np.save(RESULTS_DIR / f'counts_{name}.npy', counts)
        print(f"  {name:>15}: WA {res['WA']:.2f} | UA {res['UA']:.2f} | "
              + ' '.join(f'{e}:{res["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))

    c = results['control_bag']
    print(f"\n{'='*70}\nTEMPORAL PROBE SUMMARY (zero-noise exact deltas)\n{'='*70}")
    print(f"control reproduction: WA {c['WA']:.2f} (expect ~56.32)")
    for name, _ in arms:
        r = results[name]
        print(f"{name:>15} WA {r['WA']:6.2f} ({r['WA']-c['WA']:+5.2f})  UA {r['UA']:6.2f} ({r['UA']-c['UA']:+5.2f})  "
              + ' '.join(f'{e}:{r["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
    print('\npre-registered reading:')
    print('  halves/thirds clearly ABOVE control (+1 or more, monotone in resolution)')
    print('    => temporal structure carries emotion the bag cannot see: the')
    print('       program pivots to order-sensitive representations (n-grams,')
    print('       trajectories, temporal pooling) — biggest lever found yet')
    print('  flat or negative => order adds nothing at this granularity: the')
    print('    ceiling is in the FEATURES, not the aggregation — frozen-BoW')
    print('    program has measured its own boundary, honestly and completely')

    with open(RESULTS_DIR / 'temporal_probe.pkl', 'wb') as f:
        pickle.dump(results, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h25_temporal')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(RESULTS_DIR, dst)
            print(f'\nbacked up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
