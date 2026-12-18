"""
layerwise_neighborhood.py — fine-grained layer scan around the winner
======================================================================
The {6,12,18,24} scan found L18 best by +3.1 WA — but the neighborhood
was never scanned. If the true optimum is L16/L17/L19/L20, the entire
program has been operating one or two layers off peak.

METHOD (forced by the program's own findings):
  1. Per layer: fit the exact v11-frozen GMM (K=4096, seed 42) — no metric
     edit: the layer question is upstream of readout tuning, and this
     keeps comparability with the coarse scan.
  2. Evaluate speaker-grouped 4-fold CV within TRAIN only, both idf
     variants (v11 presence>=0.5 AND nonzero) — layer selection is model
     selection; CV crowns, test is reported for the record only.
  3. L18 reference numbers are reused from validation_experiment (same
     GMM seed-42 histograms — no refit needed).
  4. NOISE HONESTY: each layer requires its own GMM fit — cross-layer
     comparisons carry the +-1 WA refit noise band. Margins <1 in CV
     are inconclusive; if top-2 are that close, rerun with seed 43 for
     those layers only (manually: change SEED list below).

Runtime: ~7 min per layer on L4 (copy+extract dominates). ~30 min total.
"""

import os, sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

from reweight_experiment import (
    TorchGMMv3, tfidf_transform, load_weighted, DIMS, K, EM_ITER,
    VAR_FLOOR, CHUNK_SIZE, INIT_METHOD, TEMPERATURE, EMOTIONS6,
    OUT_DIR, DRIVE_BACKUP, SEED,
)
from layerwise_fisher import ensure_layer

RESULTS_DIR = Path('/content/h30_layerhood')
LAYERS = [16, 17, 19, 20]


def tfidf_nz(counts, train_idx):
    tf = np.log1p(counts)
    dfc = (counts[train_idx] != 0).sum(0)
    idf = np.log((len(train_idx) + 1) / (dfc + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


def metric_rows(preds, truth):
    WA = float((preds == truth).mean() * 100)
    recs = {e: float((preds[truth == e] == e).mean() * 100) for e in EMOTIONS6}
    UA = float(np.mean(list(recs.values())))
    return WA, UA, recs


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
    spk = df['speaker_id'].values

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=4)
    folds = list(gkf.split(train_idx, y[train_idx], groups=spk[train_idx]))

    def fit_lr(X, idx):
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(X[idx], y[idx])
        return clf

    def full_eval(counts):
        """CV + test under both idf variants. Returns row dict."""
        row = {}
        for idf_name, tfidf_fn in [('v11', tfidf_transform), ('nz', tfidf_nz)]:
            X = tfidf_fn(counts, train_idx)
            cv_was = []
            for tr_sub, va_sub in folds:
                clf = fit_lr(X, train_idx[tr_sub])
                preds = clf.predict(X[train_idx[va_sub]])
                WA, _, _ = metric_rows(preds, y[train_idx[va_sub]])
                cv_was.append(WA)
            clf_full = fit_lr(X, train_idx)
            WA_te, UA_te, recs_te = metric_rows(clf_full.predict(X[test_idx]), y[test_idx])
            row[f'cv_WA_{idf_name}'] = float(np.mean(cv_was))
            row[f'test_WA_{idf_name}'] = WA_te
            row[f'test_UA_{idf_name}'] = UA_te
            row[f'recs_{idf_name}'] = recs_te
        return row

    results = {}
    # build scan jobs: prefer local extraction trees (one provenance).
    # candidates in order: fresh same-pass trees (extract_layers.py writes
    # the July-layout path /content/extracted_features_layer{L}) — those ARE
    # local after extraction on a fresh instance; then Drive zips.
    # if our own L18 exists, it joins as row '18x' — scan rows then share
    # extraction provenance; no pipeline-mixing confound.
    def local_tree_for(layer):
        p = Path(f'/content/extracted_features_layer{layer}/utterancewise')
        if p.exists() and any(p.rglob('*.npy')):
            return p
        p2 = Path(f'/content/extracted_new/layer{layer}/utterancewise')
        if p2.exists() and any(p2.rglob('*.npy')):
            return p2
        return None

    jobs = []
    for layer in LAYERS:
        lt = local_tree_for(layer)
        if lt is not None:
            jobs.append((str(layer), lt, 'local'))
        else:
            jobs.append((str(layer), None, 'drive'))
    lt18 = local_tree_for(18)
    if lt18 is not None:
        jobs.append(('18x', lt18, 'local'))

    for layer, base, provenance in jobs:
        if base is None:
            print(f'\nlayer {layer}: ensuring files from Drive zips...')
            emb = ensure_layer(int(layer))
            if emb is None:
                print(f'  layer {layer}: SKIPPED (no data)')
                continue
            base = Path(f'/content/extracted_features_layer{layer}/utterancewise')
        print(f'\nlayer {layer}: scanning {base} (provenance: {provenance})')
        lookup = {f.stem: str(f) for f in base.rglob('*.npy')}

        # load train slab
        ones = np.ones(DIMS, dtype=np.float32)
        train_paths, train_frames = [], []
        missing = 0
        for i in train_idx:
            p = lookup.get(df.iloc[i]['utterance_id'])
            if p is None:
                missing += 1
            else:
                train_paths.append(p)
                train_frames.append(int(df.iloc[i]['num_frames']))
        if missing:
            print(f'  layer {layer}: {missing} train utterances missing — skipped')
            continue

        tl = time.time()
        slab_tr = np.empty((sum(train_frames), DIMS), dtype=np.float32)
        offsets = np.zeros(len(train_idx) + 1, dtype=np.int64)
        for k in range(len(train_idx)):
            offsets[k + 1] = offsets[k] + train_frames[k]
        arrs = load_weighted(train_paths, ones, n_workers)
        for k, a in enumerate(arrs):
            if a is not None and a.shape[0] == train_frames[k]:
                slab_tr[offsets[k]:offsets[k + 1]] = a
        del arrs

        test_paths = []
        for i in test_idx:
            p = lookup.get(df.iloc[i]['utterance_id'])
            test_paths.append(p)
        test_arrs = [load_weighted([p], ones, 1)[0] if p else None for p in test_paths]

        # fit frozen GMM (exact v11 config, seed 42)
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        tf_ = time.time()
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        gmm.fit(slab_tr, verbose=False)
        print(f'  layer {layer}: GMM fit {time.time()-tf_:.0f}s — encoding...')
        te = time.time()

        counts = np.zeros((n, K), dtype=np.float32)
        for k, i in enumerate(train_idx):
            P = gmm.predict_proba(slab_tr[offsets[k]:offsets[k + 1]])
            counts[i] = P.sum(axis=0)
        del slab_tr
        torch.cuda.empty_cache()
        for k, i in enumerate(test_idx):
            if test_arrs[k] is not None:
                P = gmm.predict_proba(test_arrs[k])
                counts[i] = P.sum(axis=0)
        del test_arrs
        torch.cuda.empty_cache()
        print(f'  encoded in {(time.time()-te)/60:.1f} min — evaluating...')

        row = full_eval(counts)
        row['layer'] = layer
        results[layer] = row
        np.save(RESULTS_DIR / f'hists_layer{layer}.npy', counts)
        pickle.dump(row, open(RESULTS_DIR / f'res_layer{layer}.pkl', 'wb'))
        print(f"  L{layer}: CV-WA v11 {row['cv_WA_v11']:.2f} nz {row['cv_WA_nz']:.2f} | "
              f"TEST-WA v11 {row['test_WA_v11']:.2f} nz {row['test_WA_nz']:.2f}")

        # free the layer tree to keep disk in check
        shutil.rmtree(base.parent, ignore_errors=True)
        print(f'  layer {layer} tree freed (histograms cached)')

    # ---- summary with L18 reference ----
    print()
    print('=' * 74)
    print('LAYER NEIGHBORHOOD SUMMARY — CV crowns, test for the record')
    print('=' * 74)
    print('reference July L18 (validation experiment, different extraction pass):')
    print('  L18j: CV-WA v11 52.74 nz 53.33 | TEST-WA v11 56.44 nz 56.32')
    print('  (rows scanned this run share one extraction provenance among')
    print('   themselves; "18x" is our own same-pass layer 18)')
    print()
    print(f"{'layer':>6} {'CVv11':>7} {'CVnz':>7} | {'TSTv11':>7} {'TSTnz':>7} {'TSTuaNZ':>8}")
    order = {'16': 16, '17': 17, '18x': 18, '19': 19, '20': 20}
    allrows = sorted(results.values(), key=lambda r: order.get(str(r['layer']), 99))
    for r in allrows:
        print(f"L{str(r['layer']):>5} {r['cv_WA_v11']:7.2f} {r['cv_WA_nz']:7.2f} | "
              f"{r['test_WA_v11']:7.2f} {r['test_WA_nz']:7.2f} {r['test_UA_nz']:8.2f}")

    if results:
        best = max(allrows, key=lambda r: r['cv_WA_nz'])
        print(f"\nCV winner (nz-idf): layer {best['layer']}")
        print()
        print('pre-registered reading:')
        print('  CV margins >= +1 over L18 => layer shift justified: winner')
        print('    proceeds to metric-edit + crowned pipeline validation')
        print('  margins < 1 => inside refit noise: either rerun top-2 with')
        print('    seed 43, or accept L18 and close the layer question')
        print('  L18 wins CV outright => coarse scan confirmed at fine grain:')
        print('    layer question CLOSED, program proceeds on L18')

    pickle.dump(results, open(RESULTS_DIR / 'neighborhood_results.pkl', 'wb'))
    try:
        drive_out = '/content/drive/MyDrive/h30_layerhood'
        os.makedirs(drive_out, exist_ok=True)
        for f in RESULTS_DIR.iterdir():
            shutil.copy(f, f'{drive_out}/{f.name}')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
