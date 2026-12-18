"""
theater_weighting_experiment.py — reweight the counting, not the geometry
=========================================================================
The theater census showed: emotion-specific seats exist but carry only
9.7% of frame mass, and hap/exc/fru own ZERO seats. The geometry level
is closed (absorbed/harmful/impenetrable/self-mutilating). This is the
first AGGREGATION-level experiment: amplify the occupancy counts of
emotion-informative clusters — downstream of everything, where no
covariance can absorb it because there is no covariance downstream.

Method:
  per-cluster emotion specificity F_emo[k] computed on TRAIN histograms
  only (train labels — leakage-clean). columns reweighted:
      counts'_ik = counts_ik * w_k,  w_k = normalized F_emo[k]^alpha
  then TF-IDF + LR exactly as v11. alpha=0 arm = exact control.

NOISE PROPERTIES (important): all arms share the same fixed histograms —
no refits anywhere. Deltas are EXACT deterministic effects, like the
encoding-time metric edit (v2), not like chaotic refits.

Why this can help even though LR already learns per-cluster weights:
LR weight learning is noisy with 4096 features — the Fisher prior is
supervision-informed regularization, not redundant information.

PRE-REGISTERED PREDICTIONS (see registry):
  gains concentrate in sad/ang discriminability — hap/exc will NOT
  improve much: you cannot amplify seats that don't exist. If hap/exc
  DO jump, the seat-shortage theory is wrong — equally informative.

Runtime: ~5-10 min, CPU-or-GPU (LR only), no refitting.
"""

import pickle
import shutil
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path('/content/h20_outputs')
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
RESULTS_DIR = Path('/content/h24_theater')

ALPHAS = [0.0, 0.5, 1.0, 2.0]


def anova_F_per_column(R, labels):
    groups = sorted(set(labels.tolist()))
    grand = R.mean(axis=0)
    ssb = np.zeros(R.shape[1]); ssw = np.zeros(R.shape[1])
    N = R.shape[0]; E = len(groups)
    for g in groups:
        sel = labels == g
        Rg = R[sel]
        ng = Rg.shape[0]
        mg = Rg.mean(axis=0)
        ssb += ng * (mg - grand) ** 2
        ssw += ((Rg - mg[None, :]) ** 2).sum(axis=0)
    return (ssb / (E - 1)) / np.maximum(ssw / max(N - E, 1), 1e-30)


def tfidf(counts, train_idx):
    tf = np.log1p(counts)
    n_train = len(train_idx)
    dfv = (counts[train_idx] >= 0.5).sum(axis=0)
    idf = np.log((n_train + 1) / (dfv + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


def evaluate(X, y, train_idx, test_idx):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                             random_state=42, n_jobs=-1)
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
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass

    index_path = OUT_DIR / 'utterance_index.pkl'
    backup = Path('/content/drive/MyDrive/h20_outputs')
    if not index_path.exists() and (backup / 'utterance_index.pkl').exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(backup / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    hpath = None
    for cand in (Path('/content/h21_train_metric/hists_control_v3.npy'),
                 Path('/content/drive/MyDrive/h21_train_metric/hists_control_v3.npy')):
        if cand.exists():
            hpath = cand
            break
    if hpath is None:
        print('control histograms not found — run metric_train_experiment.py first')
        return
    counts = np.load(hpath).astype(np.float64)
    print(f'histograms: {hpath} | shape {counts.shape}')

    train_mask = (df['split'] == 'train').values
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(~train_mask)[0]
    y = df['emotion'].values
    emo_tr = y[train_idx]

    # per-cluster specificity on TRAIN occupancy rates (utterance-level)
    C = counts[train_idx]
    rates = C / np.maximum(C.sum(axis=1, keepdims=True), 1e-9)
    F_emo = anova_F_per_column(rates, emo_tr)
    print(f'cluster F_emo: max {F_emo.max():.1f} | median {np.median(F_emo):.1f}')

    arms = [{'name': f'alpha{a}', 'alpha': a} for a in ALPHAS]
    arms.append({'name': 'top500_only', 'select': 500})
    arms.append({'name': 'top1000_only', 'select': 1000})

    results = {}
    for arm in arms:
        if 'select' in arm:
            w = np.zeros(counts.shape[1])
            topk = np.argsort(F_emo)[::-1][:arm['select']]
            w[topk] = 1.0
        else:
            a = arm['alpha']
            w = np.power(np.maximum(F_emo, 1e-30), a)
            w = w / w.mean()
            w = w * np.sqrt(len(w) / (w ** 2).sum())   # mean-square-1, same as dim weights
        cw = counts * w[None, :]
        X = tfidf(cw, train_idx)
        res = evaluate(X, y, train_idx, test_idx)
        results[arm['name']] = res
        print(f"  {arm['name']:>13}: WA {res['WA']:.2f} | UA {res['UA']:.2f} | "
              + ' '.join(f'{e}:{res["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))

    c = results['alpha0.0']
    print(f"\n{'='*70}\nTHEATER WEIGHTING SUMMARY (zero-noise exact deltas)\n{'='*70}")
    print(f"control alpha0 reproduction: WA {c['WA']:.2f} (expect ~56.32)")
    print(f"{'arm':>14} {'WA':>7} {'dWA':>6} {'UA':>7} {'dUA':>6}  per-class")
    for arm in arms:
        r = results[arm['name']]
        print(f"{arm['name']:>14} {r['WA']:>6.2f} {r['WA']-c['WA']:+5.2f} "
              f"{r['UA']:>6.2f} {r['UA']-c['UA']:+5.2f}  "
              + ' '.join(f'{e}:{r["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
    print('\npre-registered reading:')
    print('  improvement concentrated in sad/ang with hap/exc flat => seat-shortage')
    print('    theory CONFIRMED: weighting harvests existing seats; new seats must')
    print('    be CREATED at cluster-formation time (the true H8)')
    print('  hap/exc jumping => shortage theory wrong, dilution was the whole story:')
    print('    theater weighting becomes a permanent pipeline component')
    print('  nothing moves anywhere => emotion information is NOT in the occupancy')
    print('    amplitudes at all — deepest negative result, back to frame level')

    with open(RESULTS_DIR / 'theater_weighting.pkl', 'wb') as f:
        pickle.dump({'results': results, 'F_emo': F_emo}, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h24_theater')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(RESULTS_DIR, dst)
            print(f'\nbacked up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\nruntime: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
