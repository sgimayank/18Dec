"""
loso_experiment.py — full 5-fold leave-one-session-out evaluation
==================================================================
The literature-standard IEMOCAP protocol: rotate the held-out session,
train on 4/5, test on 1/5, report mean WA/UA across all five folds.
Everything this program has measured rests on the single Session-5 split;
LOSO is the independent robustness check — does the crowned recipe
(metric-edit encoding + nonzero-idf) hold across ALL session rotations?

STRICT leakage discipline — everything is re-derived per fold:
  - GMM refit per fold on fold-train frames only (tied full covariance,
    seed 42, random init, EM 25 — exact v11 config, K=4096)
  - Fisher weights recomputed per fold from fold-train utterances only
    (frame stats computed once up-front by streaming all files)
  - IDF computed on fold-train only
  - nothing touches the held-out session until evaluation

CPU-FIRST design (works on GPU too, auto-detected):
  - small E-step chunk (25000 frames) — memory-flat, speed cost minor
  - per-fold slab loading, immediate frees — peak RAM ~7-8 GB, so a
    12 GB instance survives; high-RAM is comfortable, not required
  - per-fold GMM checkpoints + result pickles backed up to Drive:
    RESUMABLE — rerunning skips completed folds entirely

Arms per fold (zero-noise within fold: one GMM, shared everything):
  control/v11-idf   — the July reference configuration
  control/nz-idf
  metric m0.03/nz-idf  — the crowned recipe
  metric m0.03/v11-idf

Runtime estimate, 8-vCPU high-RAM: ~20-45 min per fold GMM fit —
several hours total, unattended/resumable. On GPU: ~5x faster.

Prereq: layer18 embedding tree + utterance_index.pkl (self-restore from
Drive backups; run setup_data.py first on a fresh instance).
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import (
    TorchGMMv3, tfidf_transform, load_weighted, DIMS, K, EM_ITER,
    VAR_FLOOR, INIT_METHOD, TEMPERATURE, EMOTIONS6, OUT_DIR, DRIVE_BACKUP, SEED,
)

RESULTS_DIR = Path('/content/h33_loso')
CPU_CHUNK = 25000
ALPHA = 2.0
DOSE = 0.03
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']


def tfidf_nz(counts, train_idx):
    tf = np.log1p(counts)
    dfc = (counts[train_idx] != 0).sum(0)
    idf = np.log((len(train_idx) + 1) / (dfc + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


def metric_rows(preds, truth):
    WA = float((preds == truth).mean() * 100)
    recs = {e: float((preds[truth == e] == e).mean() * 100) for e in EMOTIONS6 if (truth == e).sum() > 0}
    UA = float(np.mean(list(recs.values())))
    return WA, UA, recs


def compute_frame_stats(df, n_workers):
    """Stream every utterance once: per-utterance S1, S2, nfr (float64).
    Needed because LOSO folds include Session-5 utterances in train, and
    the cached stats file covers only the original Sessions 1-4 train."""
    cache = RESULTS_DIR / 'frame_stats_all.npz'
    if cache.exists():
        z = np.load(cache)
        print('frame stats: loaded cache')
        return z['S1'], z['S2'], z['nfr']
    print('frame stats: streaming all utterances once (few minutes IO)...')
    t0 = time.time()
    n = len(df)
    S1 = np.zeros((n, DIMS), dtype=np.float64)
    S2 = np.zeros((n, DIMS), dtype=np.float64)
    nfr = np.zeros(n, dtype=np.float64)
    ones = np.ones(DIMS, dtype=np.float32)
    paths = list(df['npy_path'])
    BATCH = 400   # memory protection: never hold more than ~400 utterances
    for bstart in range(0, n, BATCH):
        bend = min(bstart + BATCH, n)
        arrs = load_weighted(paths[bstart:bend], ones, n_workers)
        for kb, a in enumerate(arrs):
            k = bstart + kb
            if a is not None:
                af = a.astype(np.float64)
                S1[k] = af.sum(0)
                S2[k] = (af ** 2).sum(0)
                nfr[k] = af.shape[0]
        del arrs
    np.savez(cache, S1=S1, S2=S2, nfr=nfr)
    print(f'  stats ready in {(time.time()-t0)/60:.1f} min')
    return S1, S2, nfr


def fisher_utt_eta2(S1, S2, nfr, emo, sel):
    """utterance-weighted eta2 per dim, restricted to selection sel.
    Same math as compute_eta2's 'utt' variant: frames weighted by utterance."""
    emos = sorted(set(emo[sel].tolist()))
    E = len(emos)
    cells = {}
    for e in emos:
        m = sel & (emo == e)
        cells[e] = [nfr[m].sum(), S1[m].sum(0), S2[m].sum(0)]
    N = sum(cells[e][0] for e in emos)
    means = np.array([cells[e][1] / cells[e][0] for e in emos])
    ns = np.array([cells[e][0] for e in emos])
    ssw = sum(cells[e][2] - cells[e][1] ** 2 / cells[e][0] for e in emos)
    grand = (means * ns[:, None]).sum(0) / ns.sum()
    ssb = (ns[:, None] * (means - grand[None, :]) ** 2).sum(0)
    msb = ssb / (E - 1)
    msw = np.maximum(ssw / (N - E), 1e-12)
    return msb / msw


def make_weights(eta2, alpha):
    w = np.power(np.maximum(eta2, 1e-30), alpha)
    w = w / w.mean()
    w = w * np.sqrt(len(w) / (w ** 2).sum())
    return w.astype(np.float32)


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
    if device == 'cpu':
        print(f'CPU mode — torch threads: {torch.get_num_threads()}')
        print('NOTE: GMM fits will take tens of minutes per fold. Resumable.')
    else:
        print(f'GPU mode: {torch.cuda.get_device_name(0)}')

    n_workers = min(os.cpu_count() or 2, 8)
    y = df['emotion'].values
    sessions = df['session'].values
    n = len(df)

    probe = df.iloc[0]['npy_path']
    if not os.path.exists(probe):
        print(f'FATAL: embedding tree missing ({probe}) — run setup_data.py first')
        sys.exit(1)

    S1, S2, nfr = compute_frame_stats(df, n_workers)
    emo = y

    from sklearn.linear_model import LogisticRegression

    all_rows = []
    for fold_session in SESSIONS:
        fold_tag = fold_session
        fold_pkl = RESULTS_DIR / f'fold_{fold_tag}.pkl'
        if fold_pkl.exists():
            print(f'\n=== {fold_tag}: results cached — skipping')
            all_rows.extend(pickle.load(open(fold_pkl, 'rb')))
            continue

        print(f'\n{"=" * 64}\nFOLD: held-out {fold_session}\n{"=" * 64}')
        test_sel = sessions == fold_session
        train_sel = ~test_sel
        train_idx = np.where(train_sel)[0]
        test_idx = np.where(test_sel)[0]
        print(f'train {len(train_idx)} utts | test {len(test_idx)} utts')

        # ---- load fold-train slab ----
        tl = time.time()
        ones = np.ones(DIMS, dtype=np.float32)
        train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
        train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
        slab = np.empty((sum(train_frames), DIMS), dtype=np.float32)
        offsets = np.zeros(len(train_idx) + 1, dtype=np.int64)
        for k in range(len(train_idx)):
            offsets[k + 1] = offsets[k] + train_frames[k]
        BATCH = 400   # memory protection: bounded parallel-load buffer
        for bstart in range(0, len(train_idx), BATCH):
            bend = min(bstart + BATCH, len(train_idx))
            arrs = load_weighted(train_paths[bstart:bend], ones, n_workers)
            for kb, a in enumerate(arrs):
                k = bstart + kb
                if a is not None and a.shape[0] == train_frames[k]:
                    slab[offsets[k]:offsets[k + 1]] = a
            del arrs
        print(f'  slab loaded ({sum(train_frames):,} frames, {(time.time()-tl)/60:.1f} min)')

        # ---- fit or load fold GMM ----
        ckpt = RESULTS_DIR / f'gmm_{fold_tag}.pt'
        drive_ckpt = Path(f'/content/drive/MyDrive/h33_loso/gmm_{fold_tag}.pt')
        if not ckpt.exists() and drive_ckpt.exists():
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            print('  fold GMM: restoring checkpoint from Drive (skipping refit!)')
            shutil.copy(drive_ckpt, ckpt)
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=CPU_CHUNK,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        if ckpt.exists():
            gmm.load_state(torch.load(ckpt, map_location=device, weights_only=False))
            print('  fold GMM: checkpoint loaded')
        else:
            print(f'  fitting fold GMM (seed {SEED})...')
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            tf_ = time.time()
            gmm.fit(slab, verbose=True)
            print(f'  fit: {(time.time()-tf_)/60:.1f} min')
            torch.save(gmm.state(), ckpt)

        # ---- fold-specific Fisher weights ----
        eta2 = fisher_utt_eta2(S1, S2, nfr, emo, train_sel)
        w = torch.from_numpy(make_weights(eta2, ALPHA)).float().to(device)
        base_trace = float(torch.diagonal(gmm.sigma_inv).mean().item())
        lam_abs = DOSE * base_trace / float(w.mean().item())
        sigma_inv_control = gmm.sigma_inv.clone()

        # ---- test arrays ----
        test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
        test_arrs = load_weighted(test_paths, ones, n_workers)

        # ---- encode arms ----
        def encode_pass():
            counts = np.zeros((len(train_idx) + len(test_idx), K), dtype=np.float32)
            pos = {}
            for k, i in enumerate(train_idx):
                P = gmm.predict_proba(slab[offsets[k]:offsets[k + 1]])
                counts[k] = P.sum(axis=0)
                pos[i] = k
            off = len(train_idx)
            for k, i in enumerate(test_idx):
                if test_arrs[k] is not None:
                    P = gmm.predict_proba(test_arrs[k])
                    counts[off + k] = P.sum(axis=0)
                pos[i] = off + k
            return counts, pos

        te = time.time()
        gmm.sigma_inv = sigma_inv_control
        counts_ctrl, pos = encode_pass()
        gmm.sigma_inv = sigma_inv_control + lam_abs * torch.diag(w)
        counts_met, _ = encode_pass()
        gmm.sigma_inv = sigma_inv_control
        print(f'  encoded both arms in {(time.time()-te)/60:.1f} min')

        del slab, test_arrs
        if device == 'cuda':
            torch.cuda.empty_cache()

        # row indices within the fold-local counts array
        loc_train = np.arange(len(train_idx))
        loc_test = len(train_idx) + np.arange(len(test_idx))
        ytr, yte = y[train_idx], y[test_idx]

        # ---- evaluate arms ----
        fold_rows = []
        for arm_name, counts in [('control', counts_ctrl), ('metric', counts_met)]:
            for idf_name, tfidf_fn in [('v11', tfidf_transform), ('nz', tfidf_nz)]:
                X = tfidf_fn(counts, loc_train)
                clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                         random_state=SEED, n_jobs=-1)
                clf.fit(X[loc_train], ytr)
                WA, UA, recs = metric_rows(clf.predict(X[loc_test]), yte)
                row = {'fold': fold_tag, 'arm': arm_name, 'idf': idf_name,
                       'WA': WA, 'UA': UA, 'recs': recs}
                fold_rows.append(row)
                print(f"  {arm_name}/{idf_name}: WA {WA:.2f} UA {UA:.2f} | "
                      + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))
        pickle.dump(fold_rows, open(fold_pkl, 'wb'))
        all_rows.extend(fold_rows)

        # incremental Drive backup per fold — results always (tiny),
        # the ~25-30 MB GMM state only if the user opted in at launch
        save_gmm = os.environ.get('LOSO_SAVE_GMM', '0') == '1'
        try:
            drive_out = '/content/drive/MyDrive/h33_loso'
            os.makedirs(drive_out, exist_ok=True)
            shutil.copy(fold_pkl, f'{drive_out}/fold_{fold_tag}.pkl')
            if save_gmm:
                shutil.copy(ckpt, f'{drive_out}/gmm_{fold_tag}.pt')
                print(f'  fold GMM state backed up ({ckpt.stat().st_size/1e6:.0f} MB)')
        except Exception as e:
            print(f'  (drive backup failed: {e})')

    # ---- aggregate ----
    print()
    print('=' * 74)
    print('LOSO SUMMARY — 5-fold leave-one-session-out, K=4096 L18')
    print('=' * 74)
    combos = sorted(set((r['arm'], r['idf']) for r in all_rows))
    print(f"{'arm':>10} {'idf':>4} | " + ' '.join(f'{s[-1]:>7}' for s in SESSIONS)
          + f" {'MEAN-WA':>8} {'MEAN-UA':>8}")
    agg = {}
    for arm, idf in combos:
        rows = [r for r in all_rows if r['arm'] == arm and r['idf'] == idf]
        rows.sort(key=lambda r: r['fold'])
        was = [r['WA'] for r in rows]
        uas = [r['UA'] for r in rows]
        agg[(arm, idf)] = (float(np.mean(was)), float(np.mean(uas)), rows)
        print(f"{arm:>10} {idf:>4} | " + ' '.join(f'{w:7.2f}' for w in was)
              + f" {np.mean(was):8.2f} {np.mean(uas):8.2f}")

    print()
    print('pre-registered reading:')
    print('  metric/nz mean-WA above control/v11 mean-WA consistently across')
    print('    folds (not just mean) => crowned recipe is SESSION-ROBUST:')
    print('    the December validation generalizes beyond the Session-5 split')
    print('  inconsistent sign across folds => recipe is split-specific luck:')
    print('    magnitude estimates everywhere must deflate toward zero')
    print('  control/v11 LOSO mean is the honest literature-comparable baseline')

    pickle.dump({'rows': all_rows, 'agg': {str(k): v[:2] for k, v in agg.items()}},
                open(RESULTS_DIR / 'loso_results.pkl', 'wb'))
    try:
        drive_out = '/content/drive/MyDrive/h33_loso'
        os.makedirs(drive_out, exist_ok=True)
        shutil.copy(RESULTS_DIR / 'loso_results.pkl', f'{drive_out}/loso_results.pkl')
        shutil.copy(RESULTS_DIR / 'frame_stats_all.npz', f'{drive_out}/frame_stats_all.npz')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
