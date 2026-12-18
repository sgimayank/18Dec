"""
balance32k_loso.py — class-balanced GMM fitting at K=32768, 5-fold LOSO
========================================================================
Follow-up to the h34 null: is codebook insensitivity to class mass a
small-K artifact? At K=4096 each cluster spans a wide acoustic region,
diluting emotion mass inside clusters; at K=32768 clusters are fine
enough for class-mass reweighting to reallocate them — IF the mechanism
the user suspects exists.

Design:
  - per fold, TWO fits: control (unweighted) + rep (exact random
    repetition as integer EM weights, target = largest class frame count)
  - no synthetic arm (geometrically impure — variance-contracting)
  - no metric edit anywhere (deflated by LOSO audit)
  - control rows double as the program's K=32k LOSO reference — needed
    regardless of the balancing verdict
  - strict per-fold hygiene identical to h33/h34

Memory/time budget: weighted slab stays ~5.4 GB (weights, not duplicated
rows); EM temporaries at chunk 8000 x K=32768 peak ~2.5-3 GB on top —
fits T4/L4. Fit ~20-40 min each, 10 fits total + encoding. RESUMABLE
per fold-arm; early stopping loses nothing — completed checkpoints
remain valid standalone assets. Backups: Drive h36_balance32k.

Pre-registered reading:
  rep consistently above control across most folds => class-mass
    insensitivity at K=4096 WAS a granularity artifact — balancing
    becomes program practice at large K; user intuition vindicated
  flat/inconsistent again => invariance is scale-independent: the
    acoustic-not-emotion clustering interpretation hardens into fact
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import (
    tfidf_transform, load_weighted, DIMS, EM_ITER,
    VAR_FLOOR, INIT_METHOD, TEMPERATURE, EMOTIONS6, OUT_DIR, SEED,
)
from loso_experiment import tfidf_nz, metric_rows
from balance_loso_experiment import WeightedTorchGMMv3

RESULTS_DIR = Path('/content/h36_balance32k')
K32 = 32768
CHUNK = 8000
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
ARMS = ['control', 'rep']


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

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}' + (' — WARNING: 10 CPU fits at K=32k, extremely long' if device == 'cpu' else ''))

    n_workers = min(os.cpu_count() or 2, 8)
    y = df['emotion'].values
    sessions = df['session'].values
    emo_list = sorted(set(y.tolist()))
    emo2i = {e: i for i, e in enumerate(emo_list)}

    from sklearn.linear_model import LogisticRegression
    ones = np.ones(DIMS, dtype=np.float32)
    all_rows = []

    for fold_session in SESSIONS:
        print(f'\n{"=" * 64}\nFOLD: held-out {fold_session}\n{"=" * 64}')
        test_sel = sessions == fold_session
        train_sel = ~test_sel
        train_idx = np.where(train_sel)[0]
        test_idx = np.where(test_sel)[0]

        # ---- fold-train slab + per-frame class labels ----
        tl = time.time()
        train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
        train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
        train_emo = [emo2i[df.iloc[i]['emotion']] for i in train_idx]
        n_frames = sum(train_frames)
        slab = np.empty((n_frames, DIMS), dtype=np.float32)
        frame_cls = np.zeros(n_frames, dtype=np.int8)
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
            frame_cls[offsets[k]:offsets[k + 1]] = train_emo[k]
        print(f'  slab loaded ({n_frames:,} frames, {(time.time()-tl)/60:.1f} min)')

        n_classes = len(emo_list)
        class_frames = np.array([int((frame_cls == c).sum()) for c in range(n_classes)])
        target = int(class_frames.max())
        print('  frame counts: ' + ' '.join(f'{emo_list[c]}:{class_frames[c]:,}' for c in range(n_classes)))

        test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
        test_arrs = load_weighted(test_paths, ones, n_workers)

        for arm in ARMS:
            fold_tag = f'{fold_session}_{arm}'
            row_cache = RESULTS_DIR / f'rows_{fold_tag}.pkl'
            if row_cache.exists():
                print(f'  {arm}: cached — skipping')
                all_rows.extend(pickle.load(open(row_cache, 'rb')))
                continue

            if arm == 'rep':
                rng = np.random.RandomState(SEED + 1000 * SESSIONS.index(fold_session))
                weights = np.ones(n_frames, dtype=np.int32)
                for c in range(n_classes):
                    deficit = target - class_frames[c]
                    if deficit <= 0:
                        continue
                    pool = np.where(frame_cls == c)[0]
                    hits = rng.choice(pool, size=deficit, replace=True)
                    weights += np.bincount(hits, minlength=n_frames).astype(np.int32)
                fit_weights = weights.astype(np.float32)
                print(f'  [rep] effective frames: {int(weights.sum()):,} (max weight {weights.max()})')
            else:
                fit_weights = np.ones(n_frames, dtype=np.float32)

            ckpt = RESULTS_DIR / f'gmm_{fold_tag}.pt'
            drive_ckpt = Path(f'/content/drive/MyDrive/h36_balance32k/gmm_{fold_tag}.pt')
            if not ckpt.exists() and drive_ckpt.exists():
                print(f'  [{arm}] restoring GMM from Drive (skipping refit)')
                shutil.copy(drive_ckpt, ckpt)
            gmm = WeightedTorchGMMv3(n_components=K32, dim=DIMS, n_iter=EM_ITER, device=device,
                                     var_floor=VAR_FLOOR, chunk_size=CHUNK,
                                     init_method=INIT_METHOD, temperature=TEMPERATURE)
            if ckpt.exists():
                gmm.load_state(torch.load(ckpt, map_location=device, weights_only=False))
                print(f'  [{arm}] GMM checkpoint loaded')
            else:
                print(f'  [{arm}] fitting K=32768 GMM...')
                torch.manual_seed(SEED)
                np.random.seed(SEED)
                tf_ = time.time()
                gmm.fit_weighted(slab, fit_weights, verbose=True)
                print(f'  [{arm}] fit: {(time.time()-tf_)/60:.1f} min')
                torch.save(gmm.state(), ckpt)
                try:
                    drive_out = '/content/drive/MyDrive/h36_balance32k'
                    os.makedirs(drive_out, exist_ok=True)
                    shutil.copy(ckpt, f'{drive_out}/gmm_{fold_tag}.pt')
                except Exception as e:
                    print(f'  (drive backup failed: {e})')
            del fit_weights
            if device == 'cuda':
                torch.cuda.empty_cache()

            # ---- encode ----
            counts = np.zeros((len(train_idx) + len(test_idx), K32), dtype=np.float32)
            te = time.time()
            for k in range(len(train_idx)):
                P = gmm.predict_proba(slab[offsets[k]:offsets[k + 1]])
                counts[k] = P.sum(axis=0)
            off = len(train_idx)
            for k in range(len(test_idx)):
                if test_arrs[k] is not None:
                    P = gmm.predict_proba(test_arrs[k])
                    counts[off + k] = P.sum(axis=0)
            print(f'  [{arm}] encoded in {(time.time()-te)/60:.1f} min')

            loc_train = np.arange(len(train_idx))
            loc_test = len(train_idx) + np.arange(len(test_idx))
            ytr, yte = y[train_idx], y[test_idx]

            rows = []
            for idf_name, tfidf_fn in [('nz', tfidf_nz), ('v11', tfidf_transform)]:
                X = tfidf_fn(counts, loc_train)
                clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                         random_state=SEED, n_jobs=-1)
                clf.fit(X[loc_train], ytr)
                WA, UA, recs = metric_rows(clf.predict(X[loc_test]), yte)
                row = {'fold': fold_session, 'arm': arm, 'idf': idf_name,
                       'WA': WA, 'UA': UA, 'recs': recs}
                rows.append(row)
                print(f"  {arm}/{idf_name}: WA {WA:.2f} UA {UA:.2f} | "
                      + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))
            pickle.dump(rows, open(row_cache, 'wb'))
            all_rows.extend(rows)
            try:
                shutil.copy(row_cache, f'/content/drive/MyDrive/h36_balance32k/rows_{fold_tag}.pkl')
            except Exception:
                pass

        del slab, frame_cls, test_arrs
        if device == 'cuda':
            torch.cuda.empty_cache()

    # ---- aggregate ----
    print()
    print('=' * 78)
    print('K=32768 BALANCED-FIT LOSO SUMMARY — L18, control recipe')
    print('=' * 78)
    combos = sorted(set((r['arm'], r['idf']) for r in all_rows))
    print(f"{'arm':>10} {'idf':>4} | " + ' '.join(f'{s[-1]:>7}' for s in SESSIONS)
          + f" {'MEAN-WA':>8} {'MEAN-UA':>8}")
    for arm, idf in combos:
        rows = sorted([r for r in all_rows if r['arm'] == arm and r['idf'] == idf],
                      key=lambda r: r['fold'])
        was = [r['WA'] for r in rows]
        print(f"{arm:>10} {idf:>4} | " + ' '.join(f'{w:7.2f}' for w in was)
              + f" {np.mean(was):8.2f} {np.mean([r['UA'] for r in rows]):8.2f}")
    print()
    print('pre-registered reading:')
    print('  rep consistently above control across most folds => K=4096 null was')
    print('    a granularity artifact — balancing works at fine resolution')
    print('  flat/inconsistent => scale-independent invariance: clustering is')
    print('    acoustic, not emotional — interpretation hardens into fact')
    print()
    print('NOTE: control/nz rows here are also the program K=32k LOSO reference —')
    print('compare against h33 control/nz 55.02/56.05 for the scale question.')

    pickle.dump(all_rows, open(RESULTS_DIR / 'balance32k_results.pkl', 'wb'))
    try:
        shutil.copy(RESULTS_DIR / 'balance32k_results.pkl',
                    '/content/drive/MyDrive/h36_balance32k/balance32k_results.pkl')
        print('backed up to Drive: /content/drive/MyDrive/h36_balance32k')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
