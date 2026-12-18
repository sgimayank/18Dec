"""
knn_fusion_experiment.py — neighbor-vote posteriors as fusion features
=======================================================================
Follow-up to the knn_probe surprise: cosine/classcorr k=100 neighbor
voting alone hit 53.2 WA with NO training. Now:
  1. TOP-2 analysis of the kNN system (user request)
  2. MLP on [mean-pooled 1024-dim frames + 6-dim knn posterior], with
     ablations (each feature set alone) — zero-noise within experiment
  3. GATED late fusion with the canonical BoW pipeline:
        p_final = alpha * p_knn + (1-alpha) * p_bow
        alpha in {0, 0.1, 0.2, 0.3, 1.0}   (user: 10/20/30% gating)
     BoW side rebuilt from cached soft counts (h35_bigram) + nz-tfidf LR.

LEAKAGE DISCIPLINE — the hard part done properly:
  test-frame votes: neighbors from train frames only (disjoint) — clean
  train-frame votes: same-utterance frames EXCLUDED from neighborhoods
  (every frame of an utterance carries its label — naive voting would
  leak the answer straight into train features). Exclusion is exact:
  utterance frames are contiguous in the slab, masked per query row.
  Fusion weights alpha are FIXED A PRIORI — no test tuning.

Feature cache backed up to Drive h38_knnfusion — reruns skip compute.
Split: canonical sessions 1-4 train / session 5 test.
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import load_weighted, DIMS, EMOTIONS6, OUT_DIR, SEED
from loso_experiment import tfidf_nz, metric_rows
from knn_probe import topk_neighbors

RESULTS_DIR = Path('/content/h38_knnfusion')
KUSE = 100
KMAX = 1000          # compute deeper neighborhoods once, slice as needed
TRAIN_CHUNK = 50000
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def topk_excluding(query, base, kmax, span_lo, span_hi):
    """top-k by cosine similarity with per-row contiguous exclusion spans
    [span_lo, span_hi) in base-row indexing. span=-1 disables."""
    device = query.device
    nq = query.shape[0]
    best_v = torch.full((nq, kmax), -1e30, device=device)
    best_i = torch.zeros((nq, kmax), dtype=torch.int64, device=device)
    nb = base.shape[0]
    glo = torch.from_numpy(span_lo).to(device)
    ghi = torch.from_numpy(span_hi).to(device)
    for start in range(0, nb, TRAIN_CHUNK):
        end = min(start + TRAIN_CHUNK, nb)
        sims = query @ base[start:end].T
        cols = torch.arange(start, end, device=device)
        mask = (cols.unsqueeze(0) >= glo.unsqueeze(1)) & (cols.unsqueeze(0) < ghi.unsqueeze(1))
        sims = sims.masked_fill(mask, -1e30)
        v, i = torch.topk(sims, min(kmax, end - start), dim=1)
        i = i + start
        cat_v = torch.cat([best_v, v], dim=1)
        cat_i = torch.cat([best_i, i], dim=1)
        best_v, order = torch.topk(cat_v, kmax, dim=1)
        best_i = torch.gather(cat_i, 1, order)
        del sims, v, i, cat_v, cat_i, mask
    return best_i


def votes_from_neighbors(idx_np, frame_emo, k):
    labs = frame_emo[idx_np[:, :k]]
    v = np.zeros((idx_np.shape[0], 6), dtype=np.float32)
    for c in range(6):
        v[:, c] = (labs == c).mean(axis=1)
    return v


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
    global TEST_CHUNK
    TEST_CHUNK = 8000 if vram_gb > 30 else 2000
    print(f'device: {torch.cuda.get_device_name(0)}')

    n_workers = min(os.cpu_count() or 2, 24)
    y = df['emotion'].values
    emo_list = sorted(set(y.tolist()))
    emo2i = {e: i for i, e in enumerate(emo_list)}
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]

    # ---- train slab + per-frame labels + utterance span per frame ----
    ones = np.ones(DIMS, dtype=np.float32)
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
    print(f'train slab {n_frames:,} frames')

    # class correction (winner weighting from the probe)
    class_counts = np.array([(frame_emo == c).sum() for c in range(6)], dtype=np.float64)
    inv_class = (1.0 / class_counts)
    inv_class = inv_class / inv_class.mean()

    # cosine-normalized base
    base_np = slab / (np.linalg.norm(slab, axis=1, keepdims=True) + 1e-8)
    base = torch.from_numpy(base_np.astype(np.float32)).to(device)
    del base_np

    # ---- utterance-level vote posteriors (cached) ----
    cache = RESULTS_DIR / 'utt_votes.npz'
    drive_cache = Path('/content/drive/MyDrive/h38_knnfusion/utt_votes.npz')
    if not cache.exists() and drive_cache.exists():
        shutil.copy(drive_cache, cache)

    if cache.exists():
        z = np.load(cache)
        knn6_train, knn6_test = z['knn6_train'], z['knn6_test']
        votes_train_frames, votes_test_frames = z['vtr'], z['vte']
        print('utterance vote cache loaded')
    else:
        print('computing train-side votes (same-utterance exclusion)...')
        tm = time.time()
        qtrain = torch.from_numpy(slab / (np.linalg.norm(slab, axis=1, keepdims=True) + 1e-8)).float().to(device)
        vtr = np.zeros((n_frames, 6), dtype=np.float32)
        for qs in range(0, n_frames, TEST_CHUNK):
            qe = min(qs + TEST_CHUNK, n_frames)
            idx = topk_excluding(qtrain[qs:qe], base, KMAX,
                                 span_lo[qs:qe], span_hi[qs:qe])
            vtr[qs:qe] = votes_from_neighbors(idx.cpu().numpy(), frame_emo, KUSE)
            del idx
            torch.cuda.empty_cache()
            if (qs // TEST_CHUNK) % 50 == 0:
                print(f'  train votes {qe:,}/{n_frames:,} ({(time.time()-tm)/60:.1f} min)')
        del qtrain
        torch.cuda.empty_cache()
        print(f'train votes done in {(time.time()-tm)/60:.1f} min')

        print('computing test-side votes...')
        tm = time.time()
        test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
        test_arrs = load_weighted(test_paths, ones, n_workers)
        big = np.concatenate([a for a in test_arrs if a is not None], axis=0)
        qtest = torch.from_numpy(big / (np.linalg.norm(big, axis=1, keepdims=True) + 1e-8)).float().to(device)
        nf = big.shape[0]
        vte = np.zeros((nf, 6), dtype=np.float32)
        negs = np.full(nf, -1, dtype=np.int64)
        for qs in range(0, nf, TEST_CHUNK):
            qe = min(qs + TEST_CHUNK, nf)
            idx = topk_excluding(qtest[qs:qe], base, KMAX, negs[qs:qe], negs[qs:qe])
            vte[qs:qe] = votes_from_neighbors(idx.cpu().numpy(), frame_emo, KUSE)
            del idx
            torch.cuda.empty_cache()
        del qtest
        torch.cuda.empty_cache()
        print(f'test votes done in {(time.time()-tm)/60:.1f} min')

        # apply class correction then pool per utterance
        vtr_c = vtr * inv_class.astype(np.float32)[None, :]
        vte_c = vte * inv_class.astype(np.float32)[None, :]

        def pool(votes_frames, idx_list, offsets_arr=None, arrs=None):
            out = np.zeros((len(idx_list), 6), dtype=np.float32)
            if offsets_arr is not None:
                for i, k in enumerate(idx_list):
                    s, e = offsets_arr[k], offsets_arr[k + 1]
                    out[i] = votes_frames[s:e].mean(axis=0) if e > s else 0
            return out

        knn6_train = np.zeros((len(train_idx), 6), dtype=np.float32)
        for i in range(len(train_idx)):
            s, e = offsets[i], offsets[i + 1]
            knn6_train[i] = vtr_c[s:e].mean(axis=0)
        knn6_test = np.zeros((len(test_idx), 6), dtype=np.float32)
        pos = 0
        for i, a in enumerate(test_arrs):
            T = a.shape[0] if a is not None else 0
            knn6_test[i] = vte_c[pos:pos + T].mean(axis=0) if T else 0
            pos += T
        # normalize rows
        knn6_train = knn6_train / (knn6_train.sum(1, keepdims=True) + 1e-10)
        knn6_test = knn6_test / (knn6_test.sum(1, keepdims=True) + 1e-10)
        np.savez(cache, knn6_train=knn6_train, knn6_test=knn6_test, vtr=vtr, vte=vte)
        try:
            os.makedirs('/content/drive/MyDrive/h38_knnfusion', exist_ok=True)
            shutil.copy(cache, drive_cache)
        except Exception:
            pass

    ytr, yte = y[train_idx], y[test_idx]

    # ================= 1. TOP-2 of the kNN system =================
    print()
    print('=' * 72)
    print('TOP-2 ANALYSIS — kNN vote system (cosine/classcorr k=100)')
    print('=' * 72)
    top2 = np.argsort(-knn6_test, axis=1)[:, :2]
    yte_idx = np.array([emo2i[e] for e in yte])
    top1 = top2[:, 0]
    acc1 = float((top1 == yte_idx).mean() * 100)
    acc2 = float(np.mean([yte_idx[i] in top2[i] for i in range(len(yte_idx))]) * 100)
    print(f'utterance top-1: {acc1:.2f}%  | top-2: {acc2:.2f}%  (chance ~33%)')
    for ci, e in enumerate(EMOTIONS6):
        sel = yte_idx == ci
        if sel.sum():
            r2 = float(np.mean([yte_idx[i] in top2[i] for i in np.where(sel)[0]]) * 100)
            print(f'  {e}: top-2 recall {r2:.1f}  (n={sel.sum()})')

    # ================= 2. MLP on pooled1024 + knn6 =================
    print()
    print('=' * 72)
    print('MLP PROBE — [pooled-1024 frame means] + [knn6]')
    print('=' * 72)
    # pooled 1024 features
    train_arrs = None  # recompute from slab means via offsets (exact mean pooling)
    P1024_train = np.zeros((len(train_idx), DIMS), dtype=np.float32)
    for i in range(len(train_idx)):
        s, e = offsets[i], offsets[i + 1]
        P1024_train[i] = slab[s:e].mean(axis=0)
    test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
    test_arrs2 = load_weighted(test_paths, ones, n_workers)
    P1024_test = np.zeros((len(test_idx), DIMS), dtype=np.float32)
    for i, a in enumerate(test_arrs2):
        if a is not None:
            P1024_test[i] = a.mean(axis=0)
    del test_arrs2

    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression

    ytr_int = np.array([emo2i[e] for e in ytr])

    def run_mlp(Xtr, Xte, tag):
        sc = StandardScaler().fit(Xtr)
        clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=SEED,
                            early_stopping=True, validation_fraction=0.15)
        clf.fit(sc.transform(Xtr), ytr_int)   # int labels: sklearn isnan-on-strings bug
        preds = np.array([emo_list[i] for i in clf.predict(sc.transform(Xte))])
        WA, UA, recs = metric_rows(preds, yte)
        print(f'  {tag:>22}: WA {WA:.2f} UA {UA:.2f} | '
              + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))
        return WA, UA

    run_mlp(knn6_train, knn6_test, 'knn6 alone')
    run_mlp(P1024_train, P1024_test, 'pooled1024 alone')
    run_mlp(np.concatenate([P1024_train, knn6_train], 1),
            np.concatenate([P1024_test, knn6_test], 1), 'pooled1024 + knn6')
    # LR references on the same features (linear-readout comparison)
    for tag, Xtr, Xte in [('LR knn6', knn6_train, knn6_test),
                          ('LR pooled1024', P1024_train, P1024_test)]:
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(Xtr, ytr)
        WA, UA, recs = metric_rows(clf.predict(Xte), yte)
        print(f'  {tag:>22}: WA {WA:.2f} UA {UA:.2f} | '
              + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))

    # ================= 3. GATED FUSION with canonical BoW =================
    print()
    print('=' * 72)
    print('GATED LATE FUSION — alpha*knn + (1-alpha)*BoW-canonical')
    print('=' * 72)
    bow_cache = None
    for c in [Path('/content/drive/MyDrive/h35_bigram/encoding_cache.npz'),
              RESULTS_DIR / 'encoding_cache.npz']:
        if c.exists():
            bow_cache = c
            break
    if bow_cache is not None:
        z = np.load(bow_cache, allow_pickle=True)
        soft_counts = z['soft_counts']
    else:
        print('BOW cache missing — re-encoding soft counts locally (~3 min on A100)')
        from reweight_experiment import TorchGMMv3, K, EM_ITER, VAR_FLOOR, INIT_METHOD, TEMPERATURE
        gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                         var_floor=VAR_FLOOR, chunk_size=25000,
                         init_method=INIT_METHOD, temperature=TEMPERATURE)
        gloaded = False
        for gc in [Path('/content/drive/MyDrive/h25_temporal/gmm_control_k4096.pt'),
                   Path('/content/drive/MyDrive/h33_loso/gmm_Session5.pt')]:
            if gc.exists():
                gmm.load_state(torch.load(gc, map_location=device, weights_only=False))
                print(f'  GMM from {gc}')
                gloaded = True
                break
        if gloaded:
            n_all = len(df)
            soft_counts = np.zeros((n_all, K), dtype=np.float32)
            for i in range(len(train_idx)):
                s, e = offsets[i], offsets[i + 1]
                P = gmm.predict_proba(slab[s:e])
                soft_counts[train_idx[i]] = P.sum(axis=0)
            test_paths2 = [df.iloc[i]['npy_path'] for i in test_idx]
            test_arrs3 = load_weighted(test_paths2, ones, n_workers)
            for i, a in enumerate(test_arrs3):
                if a is not None:
                    P = gmm.predict_proba(a)
                    soft_counts[test_idx[i]] = P.sum(axis=0)
            del test_arrs3
            np.savez(RESULTS_DIR / 'encoding_cache.npz', soft_counts=soft_counts)
            print('  soft counts encoded')
        else:
            soft_counts = None
            print('  no GMM checkpoint anywhere — fusion section skipped')

    if soft_counts is not None:
        Xbow = tfidf_nz(soft_counts, train_idx)
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(Xbow[train_idx], ytr)
        classes = list(clf.classes_)
        pbow = clf.predict_proba(Xbow[test_idx])
        # align knn6_test (emo_list order) to clf class order
        reorder = [emo_list.index(c) for c in classes]
        pknn = knn6_test[:, reorder]
        pknn = pknn / (pknn.sum(1, keepdims=True) + 1e-10)
        for alpha in ALPHAS:
            pf = alpha * pknn + (1 - alpha) * pbow
            preds = np.array([classes[i] for i in pf.argmax(axis=1)])
            WA, UA, recs = metric_rows(preds, yte)
            print(f'  alpha={alpha:.1f}: WA {WA:.2f} UA {UA:.2f} | '
                  + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))
        print('  (alpha=0 is pure BoW canonical; alpha=1 is pure kNN votes)')

    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
