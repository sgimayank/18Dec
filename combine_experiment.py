"""
combine_experiment.py — are the program's two +1 levers ADDITIVE?
==================================================================
The two only positive zero-noise results in the program's history:

  lever A: metric-edited encoding (utt_m0.03): +0.86 WA over bag control
    — blend Fisher-weighted dimensions into the assignment precision
  lever B: temporal-dynamics stacking (bag+diff, meta-LR): +1.05 WA
    — first-half -> second-half occupancy change as a second view

Both cleared noise-free ground but neither crossed +1.5 alone. The decisive
question for the entire frozen-BoW framework: do they tap INDEPENDENT
information? If yes, they compose — and the composite (~58+) becomes the
strongest pipeline this program has ever produced, with further multiplicative
headroom. If no, both are shallow readings of the same geometry and the
ceiling is confirmed load-bearing.

Design (zero-noise throughout: one checkpoint GMM, exact same frames):
  1. Reuse saved control halves counts (counts_halves_2x4096.npy).
  2. ONE new encoding pass: halves under precision-edited assignment
     (utt-level Fisher weights, mult 0.03 — the best H21 v2 arm).
  3. Arms:
     control_bag        — v11 reproduction (~56.32)
     stack_control      — bag+diff stacking on control counts (~57.36 repro)
     bag_metric         — metric-edited bag alone (~57.3 repro of H21 v2)
     stack_metric       — bag+diff stacking on metric-edited counts  <== THE TEST
     stack_cross_bM_dC  — metric bag + control diff (which view carries A?)
     stack_cross_bC_dM  — control bag + metric diff
     stack_metric_bal   — stack_metric with balanced meta-LR (hap rescue?)

Pre-registered reading:
  stack_metric clearly above BOTH stack_control and bag_metric (+0.5 over
    the better of them) => levers at least partially independent: composite
    becomes new baseline pipeline; program continues inside BoW framework
  stack_metric ~= max(stack_control, bag_metric) => redundant levers, both
    shallow readings of the same geometry: ceiling is load-bearing
  stack_metric below both => harmful interaction: levers interfere

Runtime ~4-5 min on L4 (one encoding pass dominates).
"""

import os, sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import (
    TorchGMMv3, compute_eta2, make_weight_vector, tfidf_transform, load_weighted,
    DIMS, K, EM_ITER, VAR_FLOOR, CHUNK_SIZE, INIT_METHOD, TEMPERATURE,
    EMOTIONS6, OUT_DIR, DRIVE_BACKUP, SEED,
)

RESULTS_DIR = Path('/content/h27_combine')
TEMPORAL_DIR = Path('/content/h25_temporal')
MODEL_PATH = TEMPORAL_DIR / 'gmm_control_k4096.pt'
LAMBDA_MULT = 0.03     # best H21 v2 arm (utt_m0.03: +0.86)
ALPHA = 2.0


def load_halves():
    local = TEMPORAL_DIR / 'counts_halves_2x4096.npy'
    backup = Path('/content/drive/MyDrive/h25_temporal/counts_halves_2x4096.npy')
    if not local.exists() and backup.exists():
        TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(backup, local)
    if not local.exists():
        print('MISSING control halves — run temporal_probe_experiment.py first')
        sys.exit(1)
    return np.load(local).astype(np.float64)


def tfidf_signed(counts, train_idx):
    tf = np.log1p(np.abs(counts)) * np.sign(counts)
    dfc = (counts[train_idx] != 0).sum(0)
    idf = np.log((len(train_idx) + 1) / (dfc + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


def metrics(preds, truth):
    WA = float((preds == truth).mean() * 100)
    recs = {e: float((preds[truth == e] == e).mean() * 100) for e in EMOTIONS6}
    UA = float(np.mean(list(recs.values())))
    return WA, UA, ' '.join(f'{e}:{recs[e]:.0f}' for e in EMOTIONS6)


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

    # ---- checkpoint GMM (restore from Drive if needed) ----
    if not MODEL_PATH.exists():
        backup = Path('/content/drive/MyDrive/h25_temporal/gmm_control_k4096.pt')
        if backup.exists():
            TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy(backup, MODEL_PATH)
            print('restored GMM checkpoint from Drive')
    if not MODEL_PATH.exists():
        print('MISSING GMM checkpoint — run temporal_probe_experiment.py first')
        sys.exit(1)

    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                     init_method=INIT_METHOD, temperature=TEMPERATURE)
    gmm.load_state(torch.load(MODEL_PATH, map_location=device, weights_only=False))
    print('checkpoint GMM loaded')

    # ---- metric edit weights (utt-level Fisher, exact H21 v2 recipe) ----
    stats_path = OUT_DIR / 'utterance_stats_train.npz'
    if not stats_path.exists() and (DRIVE_BACKUP / stats_path.name).exists():
        shutil.copy(DRIVE_BACKUP / stats_path.name, stats_path)
    eta2 = compute_eta2(stats_path)
    w = torch.from_numpy(make_weight_vector(eta2['utt'], ALPHA)).float().to(device)
    base_trace = float(torch.diagonal(gmm.sigma_inv).mean().item())
    lam_abs = LAMBDA_MULT * base_trace / float(w.mean().item())
    print(f'metric edit: lambda_mult {LAMBDA_MULT} -> lambda_abs {lam_abs:.5f}')

    sigma_inv_control = gmm.sigma_inv.clone()
    sigma_inv_edited = gmm.sigma_inv + lam_abs * torch.diag(w)

    # ---- load data ----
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

    # ---- ONE encoding pass with edited precision: positional halves ----
    print('encoding halves under metric-edited precision...')
    te = time.time()
    gmm.sigma_inv = sigma_inv_edited
    counts_half_m = np.zeros((n, 2 * K), dtype=np.float32)

    def fill(P, i, target):
        T = P.shape[0]
        h = T // 2
        target[i, :K] = P[:h].sum(axis=0)
        target[i, K:] = P[h:].sum(axis=0)

    for k, i in enumerate(train_idx):
        P = gmm.predict_proba(slab_tr[offsets[k]:offsets[k + 1]])
        fill(P, i, counts_half_m)
    del slab_tr
    torch.cuda.empty_cache()
    for k, i in enumerate(test_idx):
        if test_arrs[k] is not None:
            P = gmm.predict_proba(test_arrs[k])
            fill(P, i, counts_half_m)
    gmm.sigma_inv = sigma_inv_control
    print(f'  encoded in {(time.time()-te)/60:.1f} min')
    np.save(RESULTS_DIR / 'counts_halves_metric_m0.03.npy', counts_half_m)

    # ---- control halves from cache ----
    counts_half_c = load_halves().astype(np.float32)

    # ---- build views ----
    def views(counts_half):
        h1 = counts_half[:, :K].astype(np.float64)
        h2 = counts_half[:, K:].astype(np.float64)
        bag = h1 + h2
        tot = np.maximum(bag.sum(1, keepdims=True), 1e-9)
        diff = (h2 - h1) / tot
        X_bag = tfidf_transform(bag.astype(np.float32), train_idx)
        X_diff = tfidf_signed(diff, train_idx)
        return X_bag, X_diff

    Xbag_c, Xdiff_c = views(counts_half_c)
    Xbag_m, Xdiff_m = views(counts_half_m)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    def fit_lr(X, C=1.0):
        clf = LogisticRegression(max_iter=1000, C=C, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(X[train_idx], y[train_idx])
        return clf

    results = []

    def report(tag, preds):
        WA, UA, pc = metrics(preds, y[test_idx])
        print(f'{tag:>18}: WA {WA:.2f} | UA {UA:.2f} | {pc}')
        results.append((tag, WA, UA, pc))

    def eval_bag(X, tag):
        clf = fit_lr(X)
        report(tag, clf.predict(X[test_idx]))

    def stack(Xa, Xb, tag, balanced_meta=False):
        train_feats, test_feats = [], []
        for X in (Xa, Xb):
            base = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                      random_state=SEED, n_jobs=-1)
            oof = cross_val_predict(base, X[train_idx], y[train_idx], cv=5,
                                    method='predict_proba', n_jobs=-1)
            train_feats.append(np.log(oof + 1e-12))
            full = fit_lr(X)
            test_feats.append(np.log(full.predict_proba(X[test_idx]) + 1e-12))
        Ztr, Zte = np.concatenate(train_feats, 1), np.concatenate(test_feats, 1)
        meta = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED,
                                  class_weight='balanced' if balanced_meta else None)
        meta.fit(Ztr, y[train_idx])
        report(tag, meta.predict(Zte))

    print()
    eval_bag(Xbag_c, 'control_bag')
    stack(Xbag_c, Xdiff_c, 'stack_control')
    eval_bag(Xbag_m, 'bag_metric')
    stack(Xbag_m, Xdiff_m, 'stack_metric')
    stack(Xbag_m, Xdiff_c, 'stack_cross_bM_dC')
    stack(Xbag_c, Xdiff_m, 'stack_cross_bC_dM')
    stack(Xbag_m, Xdiff_m, 'stack_metric_bal', balanced_meta=True)

    print()
    print('=' * 70)
    print('ADDITIVITY SUMMARY (zero-noise exact deltas vs control_bag)')
    print('=' * 70)
    base = results[0][1]
    print(f'control reproduction: WA {base:.2f} (expect ~56.32)')
    for name, WA, UA, pc in results:
        print(f'{name:>18} WA {WA:6.2f} ({WA-base:+.2f})  UA {UA:6.2f}  {pc}')

    print()
    print('pre-registered reading:')
    print('  stack_metric clearly above BOTH stack_control and bag_metric:')
    print('    => levers independent — composite is the new baseline, the')
    print('       frozen-BoW framework still has headroom (~58+)')
    print('  stack_metric ~= max of the two => redundant shallow readings:')
    print('    ceiling confirmed load-bearing; remaining levers are outside')
    print('    the static framework (learned features or sequence models)')
    print('  cross arms tell WHICH view carries the metric-edit benefit')

    pickle.dump({'rows': results}, open(RESULTS_DIR / 'combine_results.pkl', 'wb'))
    try:
        drive_out = '/content/drive/MyDrive/h27_combine'
        os.makedirs(drive_out, exist_ok=True)
        shutil.copy(RESULTS_DIR / 'combine_results.pkl', f'{drive_out}/combine_results.pkl')
        shutil.copy(RESULTS_DIR / 'counts_halves_metric_m0.03.npy',
                    f'{drive_out}/counts_halves_metric_m0.03.npy')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
