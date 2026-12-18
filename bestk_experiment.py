"""
bestk_experiment.py — the crowned pipeline at the best K
=========================================================
July evidence (KT record, L18 row): K scaling NOT saturated —
K=4096: 57.36 | K=8192: 57.18 | K=16384: 58.16 | K=32768: 58.53 WA.
December evidence: crowned recipe (metric-edit encoding utt_m0.03 +
nonzero-idf) validated at K=4096 — but NEVER tested at large K.

THIS EXPERIMENT: does the crowned recipe transfer to K=32768?
One frozen GMM fit (seed 42, random init, EM 25 — exact v11 config,
only K changed), all arms encoded against it: zero-noise comparisons.
Arms: doses {0 (control), 0.03, 0.1} x idf {v11, nz}, each evaluated
by speaker-grouped 4-fold CV within train AND on the Session-5 test.

HARDWARE: K=32768 needs ~20.4 GB GPU (July measurement) — L4/A100 only,
NOT T4. RAM: histograms ~1 GB per arm.

Runtime ~60 min on L4 (fit ~17 min + 3 encode passes + 30 LR fits).
Checkpointed: the big GMM is saved to Drive — future experiments reuse it.

Prereq: layer18 embedding tree present (setup_data.py) + utterance index
+ utterance_stats_train.npz (self-restore from Drive backups).
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import (
    TorchGMMv3, compute_eta2, make_weight_vector, tfidf_transform, load_weighted,
    DIMS, EM_ITER, VAR_FLOOR, INIT_METHOD, TEMPERATURE, EMOTIONS6,
    OUT_DIR, DRIVE_BACKUP, SEED,
)

K_TARGET = 32768          # July best; use 16384 if GPU < 20 GB
RESULTS_DIR = Path(f'/content/h32_bestk{K_TARGET}')
MODEL_PATH = RESULTS_DIR / f'gmm_k{K_TARGET}.pt'
ALPHA = 2.0
DOSES = [0.0, 0.03, 0.1]


def chunk_for_k(k):
    """July's exact auto-rule."""
    c = min(200000, max(5000, 400_000_000 // k))
    return int(np.ceil(c / 2500) * 2500)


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


def encode_all(gmm, df, train_idx, test_idx, slab_tr, offsets, test_arrs):
    n = len(df)
    counts = np.zeros((n, gmm.n_components), dtype=np.float32)
    for k, i in enumerate(train_idx):
        P = gmm.predict_proba(slab_tr[offsets[k]:offsets[k + 1]])
        counts[i] = P.sum(axis=0)
    for k, i in enumerate(test_idx):
        if test_arrs[k] is not None:
            P = gmm.predict_proba(test_arrs[k])
            counts[i] = P.sum(axis=0)
    return counts


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass

    # ── inputs ─────────────────────────────────────────────────────────
    index_path = OUT_DIR / 'utterance_index.pkl'
    stats_path = OUT_DIR / 'utterance_stats_train.npz'
    for p in (index_path, stats_path):
        if not p.exists() and (DRIVE_BACKUP / p.name).exists():
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy(DRIVE_BACKUP / p.name, p)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    free_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'GPU: {torch.cuda.get_device_name(0)} ({free_gb:.1f} GB)')
    if K_TARGET >= 32768 and free_gb < 19:
        print(f'WARNING: K={K_TARGET} measured at ~20.4 GB peak in July — '
              f'this GPU may OOM. Consider K_TARGET=16384.')

    n_workers = min(os.cpu_count() or 2, 8)
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    y = df['emotion'].values
    spk = df['speaker_id'].values
    n = len(df)

    # sanity: embeddings present
    probe = df.iloc[train_idx[0]]['npy_path']
    if not os.path.exists(probe):
        print(f'FATAL: embedding tree missing (e.g. {probe}) — run setup_data.py first')
        sys.exit(1)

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
    print(f'  loaded in {(time.time()-tl)/60:.1f} min '
          f'({sum(train_frames):,} train frames)')

    # ── fit or load the big GMM ────────────────────────────────────────
    chunk = chunk_for_k(K_TARGET)
    print(f'K={K_TARGET} | chunk={chunk} | EM_ITER={EM_ITER} | init={INIT_METHOD}')
    if MODEL_PATH.exists():
        print('loading cached big-GMM checkpoint...')
        gmm = TorchGMMv3(n_components=K_TARGET, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=chunk,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        gmm.load_state(torch.load(MODEL_PATH, map_location=device, weights_only=False))
    else:
        print(f'fitting GMM K={K_TARGET} (seed {SEED}) — the long pole ~17 min...')
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        tf_ = time.time()
        gmm = TorchGMMv3(n_components=K_TARGET, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=chunk,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        gmm.fit(slab_tr, verbose=True)
        print(f'  GMM fit: {(time.time()-tf_)/60:.1f} min')
        torch.save(gmm.state(), MODEL_PATH)
        print('  checkpoint saved')

    # ── precision edits ────────────────────────────────────────────────
    eta2 = compute_eta2(stats_path)
    w = torch.from_numpy(make_weight_vector(eta2['utt'], ALPHA)).float().to(device)
    base_trace = float(torch.diagonal(gmm.sigma_inv).mean().item())
    print(f'precision trace anchor: {base_trace:.4g}')

    sigma_inv_control = gmm.sigma_inv.clone()

    # ── encode arms ────────────────────────────────────────────────────
    arm_counts = {}
    for dose in DOSES:
        tag = f'm{dose}' if dose > 0 else 'control'
        cache = RESULTS_DIR / f'hists_{tag}.npy'
        if cache.exists():
            print(f'{tag}: histograms cached — skipping encode')
            arm_counts[tag] = np.load(cache).astype(np.float64)
            continue
        if dose > 0:
            lam_abs = dose * base_trace / float(w.mean().item())
            gmm.sigma_inv = sigma_inv_control + lam_abs * torch.diag(w)
            print(f'{tag}: encoding with lambda_abs {lam_abs:.5f}...')
        else:
            gmm.sigma_inv = sigma_inv_control
            print(f'{tag}: encoding...')
        te = time.time()
        counts = encode_all(gmm, df, train_idx, test_idx, slab_tr, offsets, test_arrs)
        print(f'  encoded in {(time.time()-te)/60:.1f} min')
        np.save(cache, counts)
        arm_counts[tag] = counts.astype(np.float64)
    gmm.sigma_inv = sigma_inv_control
    del slab_tr, test_arrs
    torch.cuda.empty_cache()

    # ── evaluate: CV + test, both idf variants ─────────────────────────
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=4)
    folds = list(gkf.split(train_idx, y[train_idx], groups=spk[train_idx]))

    def fit_lr(X, idx):
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(X[idx], y[idx])
        return clf

    rows = []
    for tag in arm_counts:
        counts = arm_counts[tag]
        for idf_name, tfidf_fn in [('v11', tfidf_transform), ('nz', tfidf_nz)]:
            X = tfidf_fn(counts.astype(np.float32) if idf_name == 'v11' else counts, train_idx)
            cv_was = []
            for tr_sub, va_sub in folds:
                clf = fit_lr(X, train_idx[tr_sub])
                preds = clf.predict(X[train_idx[va_sub]])
                WA, _, _ = metric_rows(preds, y[train_idx[va_sub]])
                cv_was.append(WA)
            clf_full = fit_lr(X, train_idx)
            WA_te, UA_te, recs_te = metric_rows(clf_full.predict(X[test_idx]), y[test_idx])
            row = {'arm': tag, 'idf': idf_name, 'cv_WA': float(np.mean(cv_was)),
                   'cv_std': float(np.std(cv_was)), 'test_WA': WA_te, 'test_UA': UA_te,
                   'recs': recs_te}
            rows.append(row)
            print(f"{tag:>10}/{idf_name}: CV-WA {row['cv_WA']:.2f}±{row['cv_std']:.2f} | "
                  f"TEST-WA {WA_te:.2f} UA {UA_te:.2f} | "
                  + ' '.join(f'{e}:{recs_te[e]:.0f}' for e in EMOTIONS6))

    print()
    print('=' * 74)
    print(f'BEST-K SUMMARY (K={K_TARGET}, zero-noise within-experiment)')
    print('=' * 74)
    print('July reference at this K: 58.53 WA (single run, inside chaos band)')
    print('crowned K=4096 reference: metric m0.03/nz CV-WA 53.64 TEST 58.10')
    print()
    print(f"{'arm':>12} {'idf':>4} {'CV-WA':>8} | {'TEST-WA':>8} {'TEST-UA':>8}")
    for r in sorted(rows, key=lambda r: -r['cv_WA']):
        print(f"{r['arm']:>12} {r['idf']:>4} {r['cv_WA']:8.2f} | {r['test_WA']:8.2f} {r['test_UA']:8.2f}")
    winner = max(rows, key=lambda r: r['cv_WA'])
    print(f"\nCV winner: {winner['arm']}/{winner['idf']} — TEST WA {winner['test_WA']:.2f}")
    print()
    print('pre-registered reading:')
    print('  crowned recipe (metric+nz) wins CV at K=32k too => transfer')
    print('    confirmed: the December recipe is K-robust; adopt at new scale')
    print('  control/nz or v11 wins => crowned recipe was K=4096-specific:')
    print('    geometry effects interact with codebook resolution — report both')
    print('  compare absolute CV-WA vs K=4096 crowned (53.64): the K-scaling')
    print('    question and the recipe question are measured independently')

    pickle.dump({'rows': rows, 'winner': winner, 'K': K_TARGET},
                open(RESULTS_DIR / 'bestk_results.pkl', 'wb'))
    try:
        drive_out = f'/content/drive/MyDrive/h32_bestk{K_TARGET}'
        os.makedirs(drive_out, exist_ok=True)
        shutil.copy(RESULTS_DIR / 'bestk_results.pkl', f'{drive_out}/bestk_results.pkl')
        shutil.copy(MODEL_PATH, f'{drive_out}/gmm_k{K_TARGET}.pt')
        for tag in arm_counts:
            shutil.copy(RESULTS_DIR / f'hists_{tag}.npy', f'{drive_out}/hists_{tag}.npy')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
