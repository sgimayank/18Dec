"""
metric_edit_experiment.py — H21 redux: the mathematically correct test
======================================================================
WHY THIS EXISTS (read before reading results):
  H21 v1 scaled input dimensions x' = Wx before fitting. First-principles
  audit showed this is a NO-OP in a tied-full-covariance GMM: sigma is
  re-estimated every EM iteration, so sigma' = W sigma W exactly, and the
  Mahalanobis posterior (Wx)'(W sigma W)^-1 (Wx) = x' sigma^-1 x is
  invariant. The only effect channels were the eigenvalue floor and float
  noise — the hypothesis was never tested.

  THE CORRECT INJECTION: edit the precision matrix at ENCODING time, after
  fitting, so it cannot be re-absorbed:
      sigma_inv' = sigma_inv + lam * diag(w)
  This blends the data-driven Mahalanobis metric with a Fisher-weighted
  Euclidean metric. The clustering (means, priors) is frozen across all
  arms — the ONLY thing that changes is the distance measure used to
  assign frames. This is the cleanest possible causal test of whether
  emotion-relevant dimensions deserve more geometric weight.

EXPERIMENT:
  1. Fit the exact v11 baseline GMM once (seed 42, unweighted — frozen).
  2. Control arm lam=0 must reproduce the A0 baseline (~56.32 WA): validates.
  3. Sweep lam multipliers for two weight sources (utt-level eta2 primary,
     frame-level secondary). lam anchored so multiplier=1 gives the
     additive precision the same total trace as sigma_inv.
  4. Encode -> TF-IDF -> LR exactly as v11. Compare WA/UA/per-class.

Leakage: weights from train-only stats; GMM train-only; IDF train-only.
Runtime: ~12-15 min on L4 (one fit ~2 min + 9 encode-only arms ~1 min each).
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

RESULTS_DIR = Path('/content/h21_metric')

# lambda sweep: multipliers of the trace anchor
LAM_MULTS_UTT = [0.03, 0.1, 0.3, 1.0, 3.0]
LAM_MULTS_FRAME = [0.1, 0.3, 1.0]
ALPHA = 2.0   # eta2 exponent for the weight profile (relative shape only —
              # absolute scale is absorbed by the lambda anchor)


# ══════════════════════════════════════════════════════════════════════════
#  encoding with an edited precision matrix (chunked, mirrors predict_proba)
# ══════════════════════════════════════════════════════════════════════════

def encode_counts(model, emb_np, sigma_inv_t):
    """Posterior histogram for one utterance under precision matrix
    sigma_inv_t (torch tensor, device). log_det is constant across clusters
    (shared covariance) and cancels in the softmax — no need for it."""
    emb = torch.from_numpy(emb_np).float().to(model.device)
    T = emb.shape[0]
    counts = torch.zeros(model.n_components, device=model.device)
    with torch.no_grad():
        mu_sigma_inv = model.mu @ sigma_inv_t
        mu_sq_mahala = (mu_sigma_inv * model.mu).sum(dim=1)
        for start in range(0, T, model.chunk_size):
            end = min(start + model.chunk_size, T)
            chunk = emb[start:end]
            chunk_inv = chunk @ sigma_inv_t
            x_mahala = (chunk * chunk_inv).sum(dim=1)
            cross = chunk @ mu_sigma_inv.T
            mahalanobis = x_mahala.unsqueeze(1) - 2.0 * cross + mu_sq_mahala.unsqueeze(0)
            log_resp = -0.5 * mahalanobis / TEMPERATURE + model.log_pi.unsqueeze(0)
            lr_max = log_resp.max(dim=1, keepdim=True).values
            resp = (log_resp - lr_max).exp()
            resp = resp / resp.sum(dim=1, keepdim=True)
            counts += resp.sum(dim=0)
    return counts.cpu().numpy()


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
    return {'WA': WA, 'UA': UA, 'recalls': recalls, 'preds': preds, 'truth': truth}


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── inputs (self-restore from Drive backup) ────────────────────────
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

    # ── load ALL data unweighted once (ones vector = no-op weighting) ──
    ones = np.ones(DIMS, dtype=np.float32)
    print('loading train utterances into slab...')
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
    print(f'  train slab loaded in {(time.time()-tl)/60:.1f} min')

    print('loading test utterances...')
    test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
    test_arrs = load_weighted(test_paths, ones, n_workers)

    # ── fit the frozen baseline GMM once ───────────────────────────────
    print(f'fitting baseline GMM K={K} (exact v11 config, seed {SEED})...')
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tf_ = time.time()
    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                     init_method=INIT_METHOD, temperature=TEMPERATURE)
    gmm.fit(slab_tr, verbose=True)
    print(f'  GMM fit: {time.time()-tf_:.0f}s')

    # ── weight vectors ─────────────────────────────────────────────────
    eta2 = compute_eta2(stats_path)
    weights = {src: make_weight_vector(eta2[src], ALPHA) for src in ('utt', 'frame')}

    # ── arms ───────────────────────────────────────────────────────────
    arms = [{'name': 'control_lam0', 'source': None, 'mult': 0.0}]
    for m in LAM_MULTS_UTT:
        arms.append({'name': f'utt_m{m}', 'source': 'utt', 'mult': m})
    for m in LAM_MULTS_FRAME:
        arms.append({'name': f'frame_m{m}', 'source': 'frame', 'mult': m})

    base_precision_trace = float(torch.diagonal(gmm.sigma_inv).mean().item())
    print(f'  sigma_inv mean diagonal (trace/D): {base_precision_trace:.4g}')

    results = {}
    for arm in arms:
        ta = time.time()
        if arm['source'] is None:
            sigma_inv_edit = gmm.sigma_inv.clone()
            lam_abs = 0.0
        else:
            w = torch.from_numpy(weights[arm['source']]).float().to(device)
            # anchor: multiplier=1 -> additive precision has same total trace
            lam_abs = arm['mult'] * base_precision_trace / float(w.mean().item())
            sigma_inv_edit = gmm.sigma_inv + lam_abs * torch.diag(w)

        soft_counts = np.zeros((n, K), dtype=np.float32)
        for k, i in enumerate(train_idx):
            seg = slab_tr[offsets[k]:offsets[k + 1]]
            soft_counts[i] = encode_counts(gmm, seg, sigma_inv_edit)
        for k, i in enumerate(test_idx):
            if test_arrs[k] is not None:
                soft_counts[i] = encode_counts(gmm, test_arrs[k], sigma_inv_edit)

        res = evaluate(soft_counts, df)
        res['arm'] = arm['name']
        res['lam_abs'] = lam_abs
        results[arm['name']] = res
        np.save(RESULTS_DIR / f'hists_{arm["name"]}.npy', soft_counts)
        print(f"  {arm['name']:>14}: WA {res['WA']:.2f} | UA {res['UA']:.2f} | "
              + ' '.join(f'{e}:{res["recalls"].get(e, 0):.0f}' for e in EMOTIONS6)
              + f'  ({(time.time()-ta)/60:.1f} min)')

    # ── summary ────────────────────────────────────────────────────────
    c = results['control_lam0']
    print(f"\n{'='*70}\nSUMMARY — metric-edited encoding (frozen baseline clusters)\n{'='*70}")
    print(f"control reproduction check: WA {c['WA']:.2f} (A0 was 56.32 — should be close)")
    print(f"{'arm':>16} {'WA':>7} {'dWA':>6} {'UA':>7} {'dUA':>6}  per-class")
    for arm in arms:
        r = results[arm['name']]
        print(f"{arm['name']:>16} {r['WA']:>6.2f} {r['WA']-c['WA']:+5.2f} "
              f"{r['UA']:>6.2f} {r['UA']-c['UA']:+5.2f}  "
              + ' '.join(f'{e}:{r["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
    print("\nreading: dose-response in EITHER direction is informative — the metric")
    print("channel is LIVE (unlike v1). Monotone improvement => Fisher geometry helps;")
    print("monotone degradation => Mahalanobis whitening already extracts what matters;")
    print("flat => geometry truly saturated; inverted-U => an optimum exists at mid-lambda.")

    with open(RESULTS_DIR / 'metric_edit_results.pkl', 'wb') as f:
        pickle.dump({'arms': arms, 'results': {k: {kk: vv for kk, vv in v.items()
                     if kk != 'preds'} for k, v in results.items()},
                     'lam_mults_utt': LAM_MULTS_UTT, 'alpha': ALPHA,
                     'base_precision_trace': base_precision_trace}, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h21_metric')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(RESULTS_DIR, dst)
            print(f'backed up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')

    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
