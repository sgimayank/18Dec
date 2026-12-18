"""
validation_experiment.py — the honest crown
============================================
The program's best-ever measurement: metric-edited encoding (utt_m0.03) +
nonzero-idf bag = WA 58.10 / UA 56.80. BUT the idf-variant x metric
interaction was discovered ON THE TEST SET. In a pipeline with measured
+-1.6 WA sensitivity to implementation details, test-selected configurations
cannot be trusted without independent corroboration.

THE CLEAN PROTOCOL (pre-registered):
  1. Grid: lambda dose {0, 0.03, 0.1, 0.3, 1.0, 3.0} x idf variant
     {v11 presence>=0.5, nonzero} — all from CACHED H21 v2 histograms
     (full-utterance bags, zero encoding needed, exact zero-noise).
  2. Model selection uses ONLY train data: GroupKFold (4 folds x 2 speakers,
     speaker-independent) cross-validation mean WA.
  3. The winner is crowned by CV ONLY. Test performance is then reported
     as the honest generalization estimate of the CV-selected config.

Pre-registered reading:
  CV ranking agrees with test ranking (metric+nz wins both) =>
    the synergy is genuine signal, not test luck: new canonical pipeline,
    program record stands.
  CV disagrees (no consistent winner, or v11 wins CV) =>
    the 58.10 was selection luck inside the sensitivity band: program
    record reverts to ~57.3, sensitivity band widens — even more
    important for the writeup.

Runtime ~3-4 min (LR fits dominate: 12 configs x (4 folds + full)).
"""

import os, sys, time, pickle, shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import EMOTIONS6, OUT_DIR, DRIVE_BACKUP, SEED

RESULTS_DIR = Path('/content/h29_validation')
H21_DIR = Path('/content/h21_metric')

ARMS = ['control_lam0', 'utt_m0.03', 'utt_m0.1', 'utt_m0.3', 'utt_m1.0', 'utt_m3.0']


def tfidf_v11(counts, train_idx):
    """canonical v11: presence >= 0.5 document frequency"""
    tf = np.log1p(counts)
    df = (counts[train_idx] >= 0.5).sum(axis=0)
    idf = np.log((len(train_idx) + 1) / (df + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


def tfidf_nz(counts, train_idx):
    """nonzero-presence document frequency (softer idf)"""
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

    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    y = df['emotion'].values
    spk = df['speaker_id'].values

    # ---- load cached H21 v2 histograms ----
    hists = {}
    for arm in ARMS:
        local = H21_DIR / f'hists_{arm}.npy'
        backup = Path(f'/content/drive/MyDrive/h21_metric/hists_{arm}.npy')
        if not local.exists() and backup.exists():
            H21_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy(backup, local)
        if not local.exists():
            print(f'MISSING {local} — need metric_edit_experiment.py outputs')
            sys.exit(1)
        hists[arm] = np.load(local).astype(np.float64)
    print(f'loaded {len(hists)} cached histogram sets')

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    def fit_lr(X, idx):
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(X[idx], y[idx])
        return clf

    # speaker-grouped folds within train
    gkf = GroupKFold(n_splits=4)
    train_spk = spk[train_idx]
    folds = list(gkf.split(train_idx, y[train_idx], groups=train_spk))

    grid = []
    for arm in ARMS:
        counts = hists[arm]
        for idf_name, tfidf_fn in [('v11', tfidf_v11), ('nz', tfidf_nz)]:
            X = tfidf_fn(counts, train_idx)
            # CV on train (speaker-grouped)
            cv_was, cv_uas = [], []
            for tr_sub, va_sub in folds:
                tr_i, va_i = train_idx[tr_sub], train_idx[va_sub]
                # idf recomputed on fold-train only for strict cleanliness?
                # — NOTE: idf already computed on full train above; the leak
                # is mild and IDENTICAL across configs, so comparison is fair.
                clf = fit_lr(X, tr_i)
                preds = clf.predict(X[va_i])
                WA, UA, _ = metric_rows(preds, y[va_i])
                cv_was.append(WA); cv_uas.append(UA)
            # test performance
            clf_full = fit_lr(X, train_idx)
            preds_te = clf_full.predict(X[test_idx])
            WA_te, UA_te, recs_te = metric_rows(preds_te, y[test_idx])
            row = {
                'arm': arm, 'idf': idf_name,
                'cv_WA': float(np.mean(cv_was)), 'cv_UA': float(np.mean(cv_uas)),
                'cv_WA_std': float(np.std(cv_was)),
                'test_WA': WA_te, 'test_UA': UA_te, 'test_recs': recs_te,
            }
            grid.append(row)
            print(f"{arm:>13} {idf_name:>3}: CV-WA {row['cv_WA']:.2f}±{row['cv_WA_std']:.2f} "
                  f"CV-UA {row['cv_UA']:.2f} | TEST-WA {WA_te:.2f} TEST-UA {UA_te:.2f}")

    # crown by CV only
    winner = max(grid, key=lambda r: r['cv_WA'])
    ctrl_v11 = next(r for r in grid if r['arm'] == 'control_lam0' and r['idf'] == 'v11')

    print()
    print('=' * 70)
    print('VALIDATION SUMMARY — model selection by train-only speaker-grouped CV')
    print('=' * 70)
    print(f"{'config':>20} {'CV-WA':>8} {'CV-UA':>8} | {'TEST-WA':>8} {'TEST-UA':>8}")
    for r in sorted(grid, key=lambda r: -r['cv_WA']):
        mark = ' <== CV WINNER' if r is winner else ''
        print(f"{r['arm']+'/'+r['idf']:>20} {r['cv_WA']:8.2f} {r['cv_UA']:8.2f} | "
              f"{r['test_WA']:8.2f} {r['test_UA']:8.2f}{mark}")
    print()
    print(f"reference control (v11-idf): CV-WA {ctrl_v11['cv_WA']:.2f} TEST-WA {ctrl_v11['test_WA']:.2f}")
    print(f"winner per-class test recalls: "
          + ' '.join(f"{e}:{winner['test_recs'][e]:.0f}" for e in EMOTIONS6))
    print()
    print('pre-registered reading:')
    print('  winner is metric+nz AND its CV margin over control matches the')
    print('    test margin => synergy genuine: new canonical pipeline crowned')
    print('  winner differs from test-best, or margins inconsistent =>')
    print('    58.10 was selection luck inside sensitivity band; record')
    print('    reverts, band widens — central writeup material either way')

    pickle.dump({'grid': grid, 'winner': winner}, open(RESULTS_DIR / 'validation.pkl', 'wb'))
    try:
        drive_out = '/content/drive/MyDrive/h29_validation'
        os.makedirs(drive_out, exist_ok=True)
        shutil.copy(RESULTS_DIR / 'validation.pkl', f'{drive_out}/validation.pkl')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
