"""
fusion_loso.py — is the kNN+BoW complementarity session-robust? (5-fold LOSO)
==============================================================================
The session-5 fusion showed a smooth inverted-U peaking at alpha~0.5
(+1.24 WA over canonical). Everything in that magnitude range must survive
leave-one-session-out before it is believed — the metric edit did not.

Per fold, strict rotation hygiene:
  BoW channel : fold GMM = h33_loso checkpoint (fit on fold-train sessions
                only; refit fallback if missing). nz-tfidf, balanced LR.
  kNN channel : neighbor base = fold-train frames ONLY; cosine/classcorr
                k=100 exactly as the probe. test votes: no exclusion issue.
                train votes: same-utterance exclusion (exact span masking) —
                needed for the knn6+MLP channel validated in the same pass.
  fusion      : p = alpha*p_knn + (1-alpha)*p_bow, FIXED grid
                alpha in {0, 0.35, 0.5, 0.65, 1.0} — user-specified interior
                values; endpoints are the pure-channel references.
                Per-session alpha variation is itself a measurement:
                if the best alpha fluctuates wildly by fold, fusion is
                fragile; if interior alphas dominate consistently, robust.

Pre-registered reading:
  a fixed interior alpha beats BOTH endpoints in most folds (not just on
    mean) => complementarity SESSION-ROBUST: composite becomes canonical
  interior wins on mean but inconsistently per fold => fragile ensemble;
    report mean honestly as upper bound, not validated improvement
  endpoints dominate => fusion was session-5 luck; channels redundant

Per-fold caches (votes + rows) backed up to Drive h39_fusionloso — resumable.
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import (
    TorchGMMv3, load_weighted, DIMS, K, EM_ITER, VAR_FLOOR, INIT_METHOD,
    TEMPERATURE, EMOTIONS6, OUT_DIR, SEED,
)
from loso_experiment import tfidf_nz, metric_rows, CPU_CHUNK
from knn_fusion_experiment import topk_excluding, votes_from_neighbors

RESULTS_DIR = Path('/content/h39_fusionloso')
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
ALPHAS = [0.0, 0.35, 0.5, 0.65, 1.0]
KUSE = 100
KMAX = 1000
TRAIN_CHUNK = 50000

import knn_fusion_experiment as kf
kf.TRAIN_CHUNK = TRAIN_CHUNK   # topk_excluding reads module constant


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass

    import embed_setup
    if not embed_setup.ensure_all():
        print('FATAL: setup incomplete')
        sys.exit(1)

    with open(OUT_DIR / 'utterance_index.pkl', 'rb') as f:
        df = pickle.load(f)
    if not torch.cuda.is_available():
        print('FATAL: needs GPU')
        sys.exit(1)
    device = 'cuda'
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    torch.backends.cuda.matmul.allow_tf32 = True
    QCHUNK = 8000 if vram_gb > 30 else 2000
    print(f'device: {torch.cuda.get_device_name(0)}')

    n_workers = min(os.cpu_count() or 2, 24)
    y = df['emotion'].values
    sessions = df['session'].values
    emo_list = sorted(set(y.tolist()))
    emo2i = {e: i for i, e in enumerate(emo_list)}

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    ones = np.ones(DIMS, dtype=np.float32)
    all_rows = []

    for fold_session in SESSIONS:
        fold_pkl = RESULTS_DIR / f'rows_{fold_session}.pkl'
        if fold_pkl.exists():
            print(f'\n=== {fold_session}: cached — skipping')
            all_rows.extend(pickle.load(open(fold_pkl, 'rb')))
            continue

        print(f'\n{"=" * 64}\nFOLD: held-out {fold_session}\n{"=" * 64}')
        test_sel = sessions == fold_session
        train_sel = ~test_sel
        train_idx = np.where(train_sel)[0]
        test_idx = np.where(test_sel)[0]

        # ---- fold-train slab ----
        tl = time.time()
        train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
        train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
        train_emo = [emo2i[df.iloc[i]['emotion']] for i in train_idx]
        n_frames = sum(train_frames)
        slab = np.empty((n_frames, DIMS), dtype=np.float32)
        frame_emo = np.zeros(n_frames, dtype=np.int8)
        span_lo = np.full(n_frames, -1, dtype=np.int64)
        span_hi = np.full(n_frames, -1, dtype=np.int64)
        offsets = np.zeros(len(train_idx) + 1, dtype=np.int64)
        for k in range(len(train_idx)):
            offsets[k + 1] = offsets[k] + train_frames[k]
        BATCH = 400
        for bstart in range(0, len(train_idx), BATCH):
            bend = min(bstart + BATCH, len(train_idx))
            arrs = load_weighted(train_paths[bstart:bend], ones, n_workers)
            for kb, a in enumerate(arrs):
                k = bstart + kb
                if a is not None and a.shape[0] == train_frames[k]:
                    slab[offsets[k]:offsets[k + 1]] = a
            del arrs
        for k in range(len(train_idx)):
            frame_emo[offsets[k]:offsets[k + 1]] = train_emo[k]
            span_lo[offsets[k]:offsets[k + 1]] = offsets[k]
            span_hi[offsets[k]:offsets[k + 1]] = offsets[k + 1]
        print(f'  slab {n_frames:,} frames ({(time.time()-tl)/60:.1f} min)')

        class_counts = np.array([(frame_emo == c).sum() for c in range(6)], dtype=np.float64)
        inv_class = (1.0 / class_counts)
        inv_class = (inv_class / inv_class.mean()).astype(np.float32)

        base = torch.from_numpy(slab / (np.linalg.norm(slab, axis=1, keepdims=True) + 1e-8)).float().to(device)

        # ---- test arrays ----
        test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
        test_arrs = load_weighted(test_paths, ones, n_workers)
        big = np.concatenate([a for a in test_arrs if a is not None], axis=0)
        utt_slices = []
        pos = 0
        for a in test_arrs:
            T = a.shape[0] if a is not None else 0
            utt_slices.append((pos, pos + T))
            pos += T

        # ================= kNN channel =================
        vcache = RESULTS_DIR / f'votes_{fold_session}.npz'
        if vcache.exists():
            z = np.load(vcache)
            knn6_test, knn6_train = z['knn6_test'], z['knn6_train']
            print('  vote cache loaded')
        else:
            tm = time.time()
            print('  train-side votes (excluded)...')
            qtrain = torch.from_numpy(slab / (np.linalg.norm(slab, axis=1, keepdims=True) + 1e-8)).float().to(device)
            vtr = np.zeros((n_frames, 6), dtype=np.float32)
            for qs in range(0, n_frames, QCHUNK):
                qe = min(qs + QCHUNK, n_frames)
                idx = topk_excluding(qtrain[qs:qe], base, KMAX, span_lo[qs:qe], span_hi[qs:qe])
                vtr[qs:qe] = votes_from_neighbors(idx.cpu().numpy(), frame_emo, KUSE)
                del idx
                torch.cuda.empty_cache()
            del qtrain
            torch.cuda.empty_cache()
            print('  test-side votes...')
            qtest = torch.from_numpy(big / (np.linalg.norm(big, axis=1, keepdims=True) + 1e-8)).float().to(device)
            nf = big.shape[0]
            vte = np.zeros((nf, 6), dtype=np.float32)
            negs = np.full(nf, -1, dtype=np.int64)
            for qs in range(0, nf, QCHUNK):
                qe = min(qs + QCHUNK, nf)
                idx = topk_excluding(qtest[qs:qe], base, KMAX, negs[qs:qe], negs[qs:qe])
                vte[qs:qe] = votes_from_neighbors(idx.cpu().numpy(), frame_emo, KUSE)
                del idx
                torch.cuda.empty_cache()
            del qtest
            torch.cuda.empty_cache()

            vtr_c = vtr * inv_class[None, :]
            vte_c = vte * inv_class[None, :]
            knn6_train = np.zeros((len(train_idx), 6), dtype=np.float32)
            for i in range(len(train_idx)):
                s, e = offsets[i], offsets[i + 1]
                knn6_train[i] = vtr_c[s:e].mean(axis=0)
            knn6_test = np.zeros((len(test_idx), 6), dtype=np.float32)
            for i, (s, e) in enumerate(utt_slices):
                if e > s:
                    knn6_test[i] = vte_c[s:e].mean(axis=0)
            knn6_train = knn6_train / (knn6_train.sum(1, keepdims=True) + 1e-10)
            knn6_test = knn6_test / (knn6_test.sum(1, keepdims=True) + 1e-10)
            np.savez(vcache, knn6_train=knn6_train, knn6_test=knn6_test)
            print(f'  votes done in {(time.time()-tm)/60:.1f} min')

        # ================= BoW channel =================
        ckpt = RESULTS_DIR / f'gmm_{fold_session}.pt'
        for cand in [Path(f'/content/drive/MyDrive/h33_loso/gmm_{fold_session}.pt')]:
            if not ckpt.exists() and cand.exists():
                shutil.copy(cand, ckpt)
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=CPU_CHUNK,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        if ckpt.exists():
            gmm.load_state(torch.load(ckpt, map_location=device, weights_only=False))
            print('  fold GMM loaded (h33 checkpoint)')
        else:
            print('  WARNING: h33 checkpoint missing — refitting fold GMM (~4 min)')
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            gmm.fit(slab, verbose=False)
            torch.save(gmm.state(), ckpt)

        counts = np.zeros((len(train_idx) + len(test_idx), K), dtype=np.float32)
        for k in range(len(train_idx)):
            P = gmm.predict_proba(slab[offsets[k]:offsets[k + 1]])
            counts[k] = P.sum(axis=0)
        off = len(train_idx)
        for k in range(len(test_idx)):
            if test_arrs[k] is not None:
                P = gmm.predict_proba(test_arrs[k])
                counts[off + k] = P.sum(axis=0)

        loc_train = np.arange(len(train_idx))
        loc_test = len(train_idx) + np.arange(len(test_idx))
        ytr, yte = y[train_idx], y[test_idx]

        Xbow = tfidf_nz(counts, loc_train)
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(Xbow[loc_train], ytr)
        classes = list(clf.classes_)
        pbow = clf.predict_proba(Xbow[loc_test])
        reorder = [emo_list.index(c) for c in classes]
        pknn = knn6_test[:, reorder]
        pknn = pknn / (pknn.sum(1, keepdims=True) + 1e-10)

        # ================= evaluate =================
        rows = []
        for alpha in ALPHAS:
            pf = alpha * pknn + (1 - alpha) * pbow
            preds = np.array([classes[i] for i in pf.argmax(axis=1)])
            WA, UA, recs = metric_rows(preds, yte)
            row = {'fold': fold_session, 'arm': f'fusion_a{alpha}', 'WA': WA, 'UA': UA, 'recs': recs}
            rows.append(row)
            print(f"  fusion a={alpha:.2f}: WA {WA:.2f} UA {UA:.2f} | "
                  + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))

        # knn6+MLP channel (validated in passing)
        ytr_int = np.array([emo2i[e] for e in ytr])
        sc = StandardScaler().fit(knn6_train)
        mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=SEED,
                            early_stopping=True, validation_fraction=0.15)
        mlp.fit(sc.transform(knn6_train), ytr_int)
        preds = np.array([emo_list[i] for i in mlp.predict(sc.transform(knn6_test))])
        WA, UA, recs = metric_rows(preds, yte)
        rows.append({'fold': fold_session, 'arm': 'knn6_mlp', 'WA': WA, 'UA': UA, 'recs': recs})
        print(f"  knn6+MLP     : WA {WA:.2f} UA {UA:.2f} | "
              + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))

        pickle.dump(rows, open(fold_pkl, 'wb'))
        all_rows.extend(rows)
        try:
            drive_out = '/content/drive/MyDrive/h39_fusionloso'
            os.makedirs(drive_out, exist_ok=True)
            shutil.copy(fold_pkl, f'{drive_out}/rows_{fold_session}.pkl')
            shutil.copy(vcache, f'{drive_out}/votes_{fold_session}.npz')
        except Exception as e:
            print(f'  (drive backup failed: {e})')

        del slab, base, test_arrs, counts
        torch.cuda.empty_cache()

    # ---- aggregate ----
    print()
    print('=' * 78)
    print('FUSION LOSO SUMMARY — kNN votes + canonical BoW, K=4096 L18')
    print('=' * 78)
    arms = [f'fusion_a{a}' for a in ALPHAS] + ['knn6_mlp']
    print(f"{'arm':>14} | " + ' '.join(f'{s[-1]:>7}' for s in SESSIONS)
          + f" {'MEAN-WA':>8} {'MEAN-UA':>8}")
    agg = {}
    for arm in arms:
        rows = sorted([r for r in all_rows if r['arm'] == arm], key=lambda r: r['fold'])
        if not rows:
            continue
        was = [r['WA'] for r in rows]
        uas = [r['UA'] for r in rows]
        agg[arm] = (float(np.mean(was)), float(np.mean(uas)))
        print(f"{arm:>14} | " + ' '.join(f'{w:7.2f}' for w in was)
              + f" {np.mean(was):8.2f} {np.mean(uas):8.2f}")
    print()
    print('per-fold best-alpha variation (fragility check):')
    for i, s in enumerate(SESSIONS):
        best = max(((a, sorted([r for r in all_rows if r['arm'] == f'fusion_a{a}'],
                               key=lambda r: r['fold'])[i]['WA']) for a in ALPHAS),
                   key=lambda t: t[1])
        print(f'  {s}: best alpha {best[0]} (WA {best[1]:.2f})')
    print()
    print('pre-registered reading:')
    print('  fixed interior alpha beats BOTH endpoints in most folds =>')
    print('    complementarity session-robust — composite becomes canonical')
    print('  mean-positive but fold-inconsistent => fragile ensemble, upper bound only')
    print('  endpoints dominate => session-5 luck; channels redundant')

    pickle.dump(all_rows, open(RESULTS_DIR / 'fusion_loso_results.pkl', 'wb'))
    try:
        shutil.copy(RESULTS_DIR / 'fusion_loso_results.pkl',
                    '/content/drive/MyDrive/h39_fusionloso/fusion_loso_results.pkl')
        print('\nbacked up to Drive: /content/drive/MyDrive/h39_fusionloso')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
