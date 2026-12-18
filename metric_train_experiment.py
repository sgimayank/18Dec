"""
metric_train_experiment.py — H21 v3: metric editing DURING cluster formation
============================================================================
v2 (metric_edit_experiment) proved the channel is live but weak: editing
the precision at encoding time moves WA only ~+1 because the cluster means
were placed by the unweighted geometry. v3 is the full-strength test the
hypothesis deserves: the Fisher-weighted precision edit is active inside
the EM loop itself, so cluster FORMATION happens in the edited geometry.

Math note: the edit cannot be absorbed because the input is never rescaled.
The covariance is re-estimated from (unweighted) data each M-step, and the
edit sigma_inv += lambda*diag(w) is reapplied after every re-estimation.
The procedure is a penalized-metric EM — no longer exact MLE, but a
well-defined iterative scheme; watch the log-lik printout for stability.

Noise caveat (pre-registered): each arm is a SEPARATE chaotic refit, so
the +/-1 WA noise floor applies to cross-arm deltas again (unlike v2's
shared-fit exactness). Read effect sizes against that floor and look for
per-class coherence rather than single-digit movements.

Design: control (no edit) + lambda multipliers {0.1, 0.3, 1.0} of the
trace anchor, utt-source eta2^alpha2 weights (the v2 winner). Encoding
uses the same edited metric the model was trained with (consistent
geometry). ~4-5 min per arm on L4 => ~20 min total.
"""

import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from reweight_experiment import (
    TorchGMMv3, compute_eta2, make_weight_vector, tfidf_transform,
    load_weighted, DIMS, K, EM_ITER, VAR_FLOOR, CHUNK_SIZE, INIT_METHOD,
    TEMPERATURE, EMOTIONS6, OUT_DIR, DRIVE_BACKUP, SEED,
)

RESULTS_DIR = Path('/content/h21_train_metric')
ARMS = [
    {'name': 'control_v3', 'mult': 0.0},
    {'name': 'train_m0.1', 'mult': 0.1},
    {'name': 'train_m0.3', 'mult': 0.3},
    {'name': 'train_m1.0', 'mult': 1.0},
]
ALPHA = 2.0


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


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    stats_path = OUT_DIR / 'utterance_stats_train.npz'
    index_path = OUT_DIR / 'utterance_index.pkl'
    for p in (stats_path, index_path):
        if not p.exists() and (DRIVE_BACKUP / p.name).exists():
            print(f'copying {p.name} from Drive backup...')
            shutil.copy(DRIVE_BACKUP / p.name, p)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    n_workers = min(os.cpu_count() or 2, 8)

    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    n = len(df)

    # load everything ONCE (unweighted — input is never rescaled in v3)
    ones = np.ones(DIMS, dtype=np.float32)
    print('loading train slab + test arrays (once, shared across arms)...')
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

    # weight vector + trace anchor (anchor measured on the control fit's
    # covariance scale — computed once from the data's global covariance)
    eta2 = compute_eta2(stats_path)
    w_np = make_weight_vector(eta2['utt'], ALPHA)

    # lambda anchor: inverse-global-covariance mean diagonal of the train
    # slab — fixed across arms so multipliers are comparable. Computed once.
    inv_diag_path = RESULTS_DIR / 'inv_diag_scale.npy'
    if inv_diag_path.exists():
        scale = float(np.load(inv_diag_path))
    else:
        print('computing inverse-global-covariance diagonal scale (once)...')
        Xtr = torch.from_numpy(slab_tr).float().to(device)
        mean = Xtr.mean(dim=0, keepdim=True)
        Xc = Xtr - mean
        cov = (Xc.T @ Xc) / Xc.shape[0]
        inv = torch.linalg.inv(cov + 1e-4 * torch.eye(DIMS, device=device))
        scale = float(torch.diagonal(inv).mean().item())
        np.save(inv_diag_path, scale)
        del Xtr, Xc, cov, inv
        torch.cuda.empty_cache()
    print(f'precision scale anchor: {scale:.4g}')

    results = {}
    for arm in ARMS:
        print(f"\n{'='*70}\nARM {arm['name']} (mult {arm['mult']})\n{'='*70}")
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        lam_abs = arm['mult'] * scale / float(w_np.mean())
        precision_add = (torch.from_numpy(w_np).float() * lam_abs) if arm['mult'] > 0 else None
        if precision_add is not None:
            print(f'  lambda absolute: {lam_abs:.4g}')

        tf_ = time.time()
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                         init_method=INIT_METHOD, temperature=TEMPERATURE,
                         precision_add=precision_add)
        gmm.fit(slab_tr, verbose=True)
        print(f'  GMM fit: {time.time()-tf_:.0f}s')

        soft_counts = np.zeros((n, K), dtype=np.float32)
        for k, i in enumerate(train_idx):
            soft_counts[i] = gmm.predict_proba(slab_tr[offsets[k]:offsets[k + 1]]).sum(axis=0)
        for k, i in enumerate(test_idx):
            if test_arrs[k] is not None:
                soft_counts[i] = gmm.predict_proba(test_arrs[k]).sum(axis=0)
        del gmm
        torch.cuda.empty_cache()

        res = evaluate(soft_counts, df)
        res['arm'] = arm['name']
        results[arm['name']] = res
        np.save(RESULTS_DIR / f'hists_{arm["name"]}.npy', soft_counts)
        print(f"  ==> {arm['name']}: WA {res['WA']:.2f} | UA {res['UA']:.2f} | "
              + ' '.join(f'{e}:{res["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
        with open(RESULTS_DIR / 'metric_train_results.pkl', 'wb') as f:
            pickle.dump(results, f)

    # ── summary ────────────────────────────────────────────────────────
    c = results['control_v3']
    print(f"\n{'='*70}\nH21 v3 SUMMARY — train-time metric editing\n{'='*70}")
    print(f"{'arm':>14} {'WA':>7} {'dWA':>6} {'UA':>7} {'dUA':>6}  per-class")
    for arm in ARMS:
        r = results[arm['name']]
        print(f"{arm['name']:>14} {r['WA']:>6.2f} {r['WA']-c['WA']:+5.2f} "
              f"{r['UA']:>6.2f} {r['UA']-c['UA']:+5.2f}  "
              + ' '.join(f'{e}:{r["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
    print('\npre-registered reading (noise floor +/-1 WA across refits):')
    print('  deltas > +1 with coherent per-class pattern => cluster formation in')
    print('    Fisher geometry genuinely helps — hypothesis CONFIRMED at full strength')
    print('  deltas inside +/-1 => train-time intervention no stronger than')
    print('    encoding-time — geometry contribution is small either way; the')
    print('    bottleneck is confirmed elsewhere (aggregation/nuisance structure)')
    print('  negative deltas => emotion-weighted geometry hurts cluster formation:')
    print('    clusters must serve phonetic structure first — theater design implication')

    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h21_train_metric')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(RESULTS_DIR, dst)
            print(f'\nbacked up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
