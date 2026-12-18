"""
balance_loso_experiment.py — class-balanced GMM fitting, 5-fold LOSO
=====================================================================
User hypothesis: the GMM codebook is dominated by majority-class acoustics.
Equalize the FRAME MASS of every emotion class (to the largest class's
frame count) during fitting — per fold, since train composition rotates.

Two balancing methods, both leakage-safe (fold-train labels only):
  method A 'rep': exact random repetition — frames of smaller classes
                  re-sampled with replacement; implemented as integer
                  per-frame weights in EM (mathematically identical to
                  literal duplication, zero memory blowup)
  method B 'syn': synthetic frames — average of two random same-class
                  frames, appended until parity; genuine new data points

ONLY the GMM fit is balanced. Encoding, tfidf, classifier unchanged —
clean single-intervention test. Reference: h33_loso control rows
(unbalanced fits, same protocol), printed alongside.

NO metric edit anywhere — the LOSO audit deflated it to zero; the
canonical recipe is control + nz-idf.

Per fold x method: GMM checkpoint + counts backed up to Drive h34_balance —
resumable. 10 fits total; on T4 ~4-7 min each, budget ~1.5-2 h.

Pre-registered reading:
  balancing helps consistently across folds (most fold pairs positive)
    => class-imbalanced codebooks were part of the ceiling — user
       intuition confirmed, becomes standard practice in the program
  flat or inconsistent => the holography finding extends: emotion
    information is too diffuse for codebook-mass reweighting to bite
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, math, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import (
    TorchGMMv3, tfidf_transform, load_weighted, DIMS, K, EM_ITER,
    VAR_FLOOR, INIT_METHOD, TEMPERATURE, EMOTIONS6, OUT_DIR, SEED,
)
from loso_experiment import tfidf_nz, metric_rows

# smaller chunks than loso: synthetic-arm slabs reach ~9 GB and EM
# temporaries scale with chunk x K - 12000 keeps T4 (15 GB) safe.
# mathematically exact: chunking does not change EM results.

RESULTS_DIR = Path('/content/h34_balance')
CPU_CHUNK = 25000
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
METHODS = ['rep', 'syn']


class WeightedTorchGMMv3(TorchGMMv3):
    """TorchGMMv3 with integer per-frame sample weights — exact repetition."""

    def _update_sigma(self, data, Nk):
        N, D = data.shape
        eff_N = getattr(self, '_eff_N', float(N))
        XtX = self._XtX_cache
        weighted_means = Nk.unsqueeze(1) * self.mu
        mean_scatter = weighted_means.T @ self.mu
        sigma = (XtX - mean_scatter) / eff_N
        sigma = 0.5 * (sigma + sigma.T)
        eigvals, eigvecs = torch.linalg.eigh(sigma)
        eigvals_clipped = torch.clamp(eigvals, min=self.var_floor)
        self.sigma = eigvecs * eigvals_clipped.unsqueeze(0) @ eigvecs.T
        self.sigma_inv = eigvecs * (1.0 / eigvals_clipped).unsqueeze(0) @ eigvecs.T
        self.log_det_sigma = eigvals_clipped.log().sum().item()
        self.chol = None
        self._apply_precision_edit()

    def fit_weighted(self, data_np, weights_np, verbose=True):
        """fit() with per-frame weights. weights are positive integers
        (1 = normal frame); mathematically identical to literal duplication."""
        N, D = data_np.shape
        Kk = self.n_components
        data = torch.from_numpy(data_np).float().to(self.device)
        wfull = torch.from_numpy(weights_np.astype(np.float32)).to(self.device)
        eff_N = float(weights_np.sum())
        self._eff_N = eff_N

        if self.init_method == 'kmeans':
            self._kmeans_init(data_np)
        else:
            self._random_init(data)
        self.log_pi = torch.zeros(Kk, device=self.device) - math.log(Kk)

        data_mean = torch.zeros(1, D, device=self.device)
        XtX = torch.zeros(D, D, device=self.device)
        for start in range(0, N, self.chunk_size):
            end = min(start + self.chunk_size, N)
            chunk = data[start:end]
            wc = wfull[start:end].unsqueeze(1)
            XtX += (chunk * wc).T @ chunk
            data_mean += (chunk * wc).sum(dim=0, keepdim=True)
        data_mean /= eff_N
        self._XtX_cache = XtX
        global_cov = XtX / eff_N - data_mean.T @ data_mean
        global_cov = 0.5 * (global_cov + global_cov.T)

        eigvals, eigvecs = torch.linalg.eigh(global_cov)
        eigvals_clipped = torch.clamp(eigvals, min=self.var_floor)
        self.sigma = eigvecs * eigvals_clipped.unsqueeze(0) @ eigvecs.T
        self.sigma_inv = eigvecs * (1.0 / eigvals_clipped).unsqueeze(0) @ eigvecs.T
        self.log_det_sigma = eigvals_clipped.log().sum().item()
        self.chol = None
        self._apply_precision_edit()
        if verbose:
            print(f"    [DIAG] eigval range: [{eigvals.min().item():.6g}, {eigvals.max().item():.6g}]")

        prev_log_lik = -float('inf')
        for it in range(self.n_iter):
            mu_sigma_inv = self.mu @ self.sigma_inv
            mu_sq_mahala = (mu_sigma_inv * self.mu).sum(dim=1)
            resp_sum = torch.zeros(Kk, device=self.device)
            resp_x_sum = torch.zeros(Kk, D, device=self.device)
            total_log_lik = 0.0
            for start in range(0, N, self.chunk_size):
                end = min(start + self.chunk_size, N)
                chunk = data[start:end]
                wc = wfull[start:end].unsqueeze(1)
                chunk_inv = chunk @ self.sigma_inv
                x_mahala = (chunk * chunk_inv).sum(dim=1)
                cross = chunk @ mu_sigma_inv.T
                mahalanobis = x_mahala.unsqueeze(1) - 2.0 * cross + mu_sq_mahala.unsqueeze(0)
                log_prob = -0.5 * (D * math.log(2 * math.pi) + self.log_det_sigma + mahalanobis)
                log_resp = log_prob + self.log_pi.unsqueeze(0)
                lr_max = log_resp.max(dim=1, keepdim=True).values
                chunk_log_lik = lr_max.squeeze() + (log_resp - lr_max).exp().sum(dim=1).log()
                total_log_lik += (chunk_log_lik * wc.squeeze()).sum().item()
                log_resp = log_resp - (lr_max + (log_resp - lr_max).exp().sum(dim=1, keepdim=True).log())
                wresp = log_resp.exp() * wc
                resp_sum += wresp.sum(dim=0)
                resp_x_sum += wresp.T @ chunk

            log_lik = total_log_lik / eff_N
            Nk = resp_sum + 1e-10
            self.mu = resp_x_sum / Nk.unsqueeze(1)
            self._update_sigma(data, Nk)
            self.log_pi = Nk.log() - math.log(eff_N)

            if verbose and it % 5 == 0:
                print(f"    EM iter {it:3d}: log-lik = {log_lik:.2f}")
            if abs(log_lik - prev_log_lik) < self.tol:
                if verbose:
                    print(f"    EM converged at iter {it}")
                break
            prev_log_lik = log_lik
        return self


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
    print(f'device: {device}' + (' — WARNING: 10 CPU fits, many hours' if device == 'cpu' else ''))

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

        # ---- load fold-train slab + per-frame class labels ----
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

        # ---- class frame counts + balancing plan ----
        n_classes = len(emo_list)
        class_frames = np.array([int((frame_cls == c).sum()) for c in range(n_classes)])
        target = int(class_frames.max())
        print('  frame counts per class: ' +
              ' '.join(f'{emo_list[c]}:{class_frames[c]:,}' for c in range(n_classes)))
        print(f'  balancing target: {target:,} frames per class')

        # ---- test arrays (shared across methods) ----
        test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
        test_arrs = load_weighted(test_paths, ones, n_workers)

        for method in METHODS:
            fold_tag = f'{fold_session}_{method}'
            row_cache = RESULTS_DIR / f'rows_{fold_tag}.pkl'
            if row_cache.exists():
                print(f'  {method}: cached — skipping')
                all_rows.extend(pickle.load(open(row_cache, 'rb')))
                continue
            rng = np.random.RandomState(SEED + 1000 * SESSIONS.index(fold_session)
                                        + (0 if method == 'rep' else 500))

            if method == 'rep':
                # exact random repetition as integer weights
                weights = np.ones(n_frames, dtype=np.int32)
                for c in range(n_classes):
                    deficit = target - class_frames[c]
                    if deficit <= 0:
                        continue
                    pool = np.where(frame_cls == c)[0]
                    hits = rng.choice(pool, size=deficit, replace=True)
                    weights += np.bincount(hits, minlength=n_frames).astype(np.int32)
                fit_slab, fit_weights = slab, weights.astype(np.float32)
                print(f'  [rep] effective frames: {int(weights.sum()):,} '
                      f'(max weight {weights.max()})')
            else:
                # synthetic average-of-two frames appended
                synth = []
                for c in range(n_classes):
                    deficit = target - class_frames[c]
                    if deficit <= 0:
                        continue
                    pool = np.where(frame_cls == c)[0]
                    i1 = rng.choice(pool, size=deficit, replace=True)
                    i2 = rng.choice(pool, size=deficit, replace=True)
                    synth.append((slab[i1].astype(np.float32) + slab[i2].astype(np.float32)) * 0.5)
                synth = np.concatenate(synth, axis=0) if synth else np.empty((0, DIMS), np.float32)
                fit_slab = np.concatenate([slab, synth], axis=0)
                fit_weights = np.ones(fit_slab.shape[0], dtype=np.float32)
                print(f'  [syn] frames: {n_frames:,} + {synth.shape[0]:,} synthetic '
                      f'= {fit_slab.shape[0]:,} ({fit_slab.nbytes/1e9:.1f} GB)')

            # ---- fit or load ----
            ckpt = RESULTS_DIR / f'gmm_{fold_tag}.pt'
            drive_ckpt = Path(f'/content/drive/MyDrive/h34_balance/gmm_{fold_tag}.pt')
            if not ckpt.exists() and drive_ckpt.exists():
                shutil.copy(drive_ckpt, ckpt)
            gmm = WeightedTorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                                     var_floor=VAR_FLOOR, chunk_size=12000,
                                     init_method=INIT_METHOD, temperature=TEMPERATURE)
            if ckpt.exists():
                gmm.load_state(torch.load(ckpt, map_location=device, weights_only=False))
                print(f'  [{method}] GMM checkpoint loaded')
            else:
                print(f'  [{method}] fitting balanced GMM...')
                torch.manual_seed(SEED)
                np.random.seed(SEED)
                tf_ = time.time()
                gmm.fit_weighted(fit_slab, fit_weights, verbose=True)
                print(f'  [{method}] fit: {(time.time()-tf_)/60:.1f} min')
                torch.save(gmm.state(), ckpt)
            del fit_slab, fit_weights
            if device == 'cuda':
                torch.cuda.empty_cache()

            # ---- encode (unweighted, natural) ----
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

            rows = []
            for idf_name, tfidf_fn in [('nz', tfidf_nz), ('v11', tfidf_transform)]:
                X = tfidf_fn(counts, loc_train)
                clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                         random_state=SEED, n_jobs=-1)
                clf.fit(X[loc_train], ytr)
                WA, UA, recs = metric_rows(clf.predict(X[loc_test]), yte)
                row = {'fold': fold_session, 'arm': method, 'idf': idf_name,
                       'WA': WA, 'UA': UA, 'recs': recs}
                rows.append(row)
                print(f"  {method}/{idf_name}: WA {WA:.2f} UA {UA:.2f} | "
                      + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))
            pickle.dump(rows, open(row_cache, 'wb'))
            all_rows.extend(rows)
            np.savez(RESULTS_DIR / f'counts_{fold_tag}.npz', counts=counts)
            try:
                drive_out = '/content/drive/MyDrive/h34_balance'
                os.makedirs(drive_out, exist_ok=True)
                shutil.copy(row_cache, f'{drive_out}/rows_{fold_tag}.pkl')
                shutil.copy(ckpt, f'{drive_out}/gmm_{fold_tag}.pt')
            except Exception as e:
                print(f'  (drive backup failed: {e})')

        del slab, frame_cls, test_arrs
        if device == 'cuda':
            torch.cuda.empty_cache()

    # ---- aggregate + reference comparison ----
    print()
    print('=' * 78)
    print('BALANCED-FIT LOSO SUMMARY — K=4096 L18 (control recipe, no metric edit)')
    print('=' * 78)
    REF = {   # h33_loso unbalanced control rows, same protocol
        ('control', 'nz'):  {'WA': [51.27, 56.34, 54.56, 55.03, 57.92], 'UA': 56.05},
        ('control', 'v11'): {'WA': [50.91, 55.60, 53.22, 54.17, 57.12], 'UA': 54.61},
    }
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
    print('reference (h33 unbalanced control, same folds):')
    for (arm, idf), ref in REF.items():
        print(f"{arm:>10} {idf:>4} | " + ' '.join(f'{w:7.2f}' for w in ref['WA'])
              + f" {np.mean(ref['WA']):8.2f} {ref['UA']:8.2f}")
    print()
    print('pre-registered reading:')
    print('  rep or syn consistently above control across folds => class-balanced')
    print('    codebooks were part of the ceiling — intuition confirmed')
    print('  flat/inconsistent => holography extends to fit-mass: emotion too')
    print('    diffuse for codebook balancing to bite — negative but decisive')

    pickle.dump(all_rows, open(RESULTS_DIR / 'balance_results.pkl', 'wb'))
    try:
        shutil.copy(RESULTS_DIR / 'balance_results.pkl',
                    '/content/drive/MyDrive/h34_balance/balance_results.pkl')
        print('\nbacked up to Drive: /content/drive/MyDrive/h34_balance')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
