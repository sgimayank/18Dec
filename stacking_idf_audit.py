"""
stacking_idf_audit.py — REPRODUCTION CRISIS RESOLUTION
======================================================
fusion_experiment.py measured stack_bag_diff at WA 57.36.
combine_experiment.py measured the nominally identical stack_control at 55.76.
Zero-noise framework — a 1.6 WA discrepancy means the computations differ.

FOUND CAUSE CANDIDATE: the scripts use different TF-IDF variants:
  fusion inline tfidf: document frequency counted as (count != 0).
    Soft posterior counts are never exactly zero => df == n_train for ALL
    clusters => idf uniform ~1 => effectively NO IDF (raw log1p counts).
  v11 tfidf_transform: presence threshold >= 0.5 — genuine inverse document
    frequency weighting (the actual pipeline since July).

This script evaluates, all zero-noise on identical counts:
  bag-alone under each idf variant      (both gave 56.32 — confirmed twice)
  diff-alone (signed, same in both scripts — control)
  stack(bag, diff) under each idf variant   <== THE RESOLUTION
  plus: no-idf bag-alone with L2 but no log1p? (not needed — keep focused)

Pre-registered reading:
  If 57.36 reproduces ONLY with no-idf bag: the stacking gain is an
    artifact of feature scaling interacting with the meta-learner —
    temporal channel shrinks to modest-or-null; combine_experiment's
    non-additivity verdict stands and metric-edit remains the one
    solid lever.
  If both variants give ~57+: the gain is robust to feature scaling —
    discrepancy lies elsewhere; further audit required.
  If NEITHER reproduces 57.36: deeper bug — full audit of fusion script.

Runtime ~2 min. Uses cached counts only.
"""

import os, sys, time, pickle, shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import tfidf_transform, EMOTIONS6, OUT_DIR, DRIVE_BACKUP, SEED

RESULTS_DIR = Path('/content/h28_idfaudit')
K = 4096


def tfidf_nonzero(counts, train_idx):
    """fusion_experiment's inline variant: df counted as (count != 0) —
    uniform idf for soft counts (effectively no idf)."""
    tf = np.log1p(counts)
    dfc = (counts[train_idx] != 0).sum(0)
    idf = np.log((len(train_idx) + 1) / (dfc + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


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

    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    counts_path = Path('/content/h25_temporal/counts_halves_2x4096.npy')
    backup = Path('/content/drive/MyDrive/h25_temporal/counts_halves_2x4096.npy')
    if not counts_path.exists() and backup.exists():
        shutil.copy(backup, counts_path)
    counts_half = np.load(counts_path).astype(np.float64)

    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    y = df['emotion'].values

    h1, h2 = counts_half[:, :K], counts_half[:, K:]
    bag = h1 + h2
    tot = np.maximum(bag.sum(1, keepdims=True), 1e-9)
    diff = (h2 - h1) / tot

    # ---- diagnostic: how many entries are exactly zero? ----
    frac_nonzero = (bag[train_idx] != 0).mean()
    print(f'fraction of nonzero entries in bag (train): {frac_nonzero:.4f}')
    print(f'  (1.0 => nonzero-idf is uniform => NO real idf in fusion script)')

    # ---- feature variants ----
    X_bag_v11 = tfidf_transform(bag.astype(np.float32), train_idx)   # presence >= 0.5
    X_bag_nz = tfidf_nonzero(bag, train_idx)                          # count != 0
    X_diff = tfidf_signed(diff, train_idx)

    # idf vector comparison
    dfc_v11 = (bag[train_idx].astype(np.float32) >= 0.5).sum(0)
    dfc_nz = (bag[train_idx] != 0).sum(0)
    print(f'df stats v11(>=0.5): median {np.median(dfc_v11):.0f} | nonzero: median {np.median(dfc_nz):.0f} (n_train={len(train_idx)})')

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    def fit_lr(X):
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(X[train_idx], y[train_idx])
        return clf

    def stack(Xa, Xb):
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
        meta = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
        meta.fit(Ztr, y[train_idx])
        return meta.predict(Zte)

    results = []

    def report(tag, preds):
        WA, UA, pc = metrics(preds, y[test_idx])
        print(f'{tag:>24}: WA {WA:.2f} | UA {UA:.2f} | {pc}')
        results.append((tag, WA, UA, pc))

    print()
    report('bag_v11idf_alone', fit_lr(X_bag_v11).predict(X_bag_v11[test_idx]))
    report('bag_nonzeroidf_alone', fit_lr(X_bag_nz).predict(X_bag_nz[test_idx]))
    report('diff_alone', fit_lr(X_diff).predict(X_diff[test_idx]))
    print()
    report('stack_v11idf (combine)', stack(X_bag_v11, X_diff))
    report('stack_nonzeroidf (fusion)', stack(X_bag_nz, X_diff))

    print()
    print('=' * 70)
    print('IDF AUDIT SUMMARY')
    print('=' * 70)
    print('reference values: fusion stack_bag_diff was 57.36 | combine stack_control 55.76')
    for name, WA, UA, pc in results:
        print(f'{name:>24} WA {WA:6.2f}  UA {UA:6.2f}  {pc}')
    print()
    print('pre-registered reading:')
    print('  nonzero-stack ~57.4 AND v11-stack ~55.8 => discrepancy explained:')
    print('    the stacking gain partly belongs to feature scaling, not purely')
    print('    to temporal information. The honest stacking effect under the')
    print('    canonical v11 pipeline is the v11 number.')
    print('  both ~57+ => gain robust; further audit needed elsewhere')
    print('  neither reproduces => deeper bug; full audit of both scripts')

    pickle.dump({'rows': results, 'frac_nonzero': frac_nonzero},
                open(RESULTS_DIR / 'idf_audit.pkl', 'wb'))
    try:
        drive_out = '/content/drive/MyDrive/h28_idfaudit'
        os.makedirs(drive_out, exist_ok=True)
        shutil.copy(RESULTS_DIR / 'idf_audit.pkl', f'{drive_out}/idf_audit.pkl')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
