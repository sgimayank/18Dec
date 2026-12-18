"""
reweight_experiment.py — Fisher-weighted geometry test (H21)
============================================================
Tests whether Fisher-reweighting the embedding geometry BEFORE clustering
improves the GMM-BoW pipeline. Requires GPU runtime (L4 is enough).

Baseline to beat: 57.36% WA / 55.85% UA (K=4096, L18, tied-covariance GMM,
TF-IDF + LR — the validated July number).

Design (see METHODS.md §10):
  5 arms: alpha in {0, 0.5, 1, 2} on utterance-level eta2 weights
          + frame-level alpha=1 comparison arm.
  alpha=0 = uniform weights = exact baseline replication (control).
  Weights are computed from TRAIN-only Fisher statistics — never test.

Pipeline math (TorchGMMv3 tied-covariance EM, tfidf_transform) is copied
VERBATIM from experiment2c_soft_gmm_v11.py (July pipeline, incl. the
famous xᵀΣ⁻¹μ bug fix) so results are directly comparable to the baseline.

Prereqs on the Colab runtime:
  * /content/extracted_features_layer18/utterancewise/...  (setup_data.py)
  * /content/h20_outputs/utterance_index.pkl               (build_index.py)
  * /content/h20_outputs/utterance_stats_train.npz         (fisher_analysis.py)
    (fallback: copied from Drive backup My Drive/h20_outputs/)
"""

import os
import pickle
import shutil
import time
import math
from pathlib import Path
from multiprocessing import Pool

import numpy as np

# ── Config ─────────────────────────────────────────────────────────────────
LAYER       = 18
EMB_BASE    = Path(f'/content/extracted_features_layer{LAYER}/utterancewise')
OUT_DIR     = Path('/content/h20_outputs')
DRIVE_BACKUP = Path('/content/drive/MyDrive/h20_outputs')
RESULTS_DIR = Path('/content/h21_reweight')

K           = 4096
EM_ITER     = 25
VAR_FLOOR   = 1e-4
TEMPERATURE = 1.0
INIT_METHOD = 'random'
SEED        = 42
CHUNK_SIZE  = max(1000, 400_000_000 // (K * 1024))   # same auto-rule as July runner
DIMS        = 1024
EMOTIONS6   = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']

BASELINE_WA = 57.36     # validated July numbers at this exact config
BASELINE_UA = 55.85

ARMS = [
    {'name': 'A0_utt_a0.0_control', 'source': 'utt',   'alpha': 0.0},
    {'name': 'A1_utt_a0.5',         'source': 'utt',   'alpha': 0.5},
    {'name': 'A2_utt_a1.0',         'source': 'utt',   'alpha': 1.0},
    {'name': 'A3_utt_a2.0',         'source': 'utt',   'alpha': 2.0},
    {'name': 'A4_frame_a1.0',       'source': 'frame', 'alpha': 1.0},
]


# ══════════════════════════════════════════════════════════════════════════
#  FISHER WEIGHTS — recomputed from saved per-utterance sufficient statistics
# ══════════════════════════════════════════════════════════════════════════

def compute_eta2(stats_npz_path):
    """Returns dict with 'frame' and 'utt' eta2 vectors [1024], computed from
    utterance_stats_train.npz (train-only — leakage-safe)."""
    z = np.load(stats_npz_path, allow_pickle=True)
    S1, S2, nfr, emo = z['S1'].astype(np.float64), z['S2'].astype(np.float64), \
                       z['nfr'].astype(np.float64), z['emo']

    def eta2_from_cells(cells):
        emos = sorted(cells.keys())
        E = len(emos)
        N = sum(cells[e][0] for e in emos)
        means, ns = [], []
        ssw = np.zeros(DIMS)
        for e in emos:
            n, s1, s2 = cells[e]
            means.append(s1 / n)
            ns.append(n)
            ssw += s2 - (s1 * s1) / n
        means = np.array(means); ns = np.array(ns)
        grand = (means * ns[:, None]).sum(axis=0) / ns.sum()
        ssb = (ns[:, None] * (means - grand[None, :]) ** 2).sum(axis=0)
        return ssb / np.maximum(ssb + ssw, 1e-30)

    # frame-level cells (each frame weighted equally)
    cells_f = {}
    for e in EMOTIONS6:
        sel = emo == e
        if sel.sum() == 0:
            continue
        cells_f[e] = [nfr[sel].sum(), S1[sel].sum(axis=0), S2[sel].sum(axis=0)]
    eta2_frame = eta2_from_cells(cells_f)

    # utterance-level cells (each utterance = one observation, duration-neutral)
    M = S1 / nfr[:, None]
    cells_u = {}
    for e in EMOTIONS6:
        sel = emo == e
        if sel.sum() < 2:
            continue
        Mu = M[sel]
        cells_u[e] = [Mu.shape[0], Mu.sum(axis=0), (Mu * Mu).sum(axis=0)]
    eta2_utt = eta2_from_cells(cells_u)

    return {'frame': eta2_frame, 'utt': eta2_utt}


def make_weight_vector(eta2, alpha):
    """w_d = eta2^alpha, normalized to mean-square 1 (sum w^2 = D) so overall
    vector scale is preserved and hyperparameters keep their meaning.
    alpha=0 returns exactly ones — the unweighted baseline."""
    if alpha == 0.0:
        return np.ones(DIMS, dtype=np.float32)
    w = np.power(np.maximum(eta2, 1e-30), alpha)
    w = w / w.mean()                      # relative scale is what matters
    w = w * np.sqrt(DIMS / (w ** 2).sum())
    return w.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════
#  TorchGMMv3 — VERBATIM from experiment2c_soft_gmm_v11.py (July pipeline)
#  Tied full covariance, chunked EM, eigenvalue-clipped M-step.
# ══════════════════════════════════════════════════════════════════════════

import torch


class TorchGMMv3:
    """Tied-full-covariance GMM with chunked EM — verbatim July pipeline math."""
    def __init__(self, n_components, dim=1024, n_iter=100, tol=1e-4, device='cuda',
                 var_floor=1e-4, prune_threshold=0.0, chunk_size=200000,
                 init_method='kmeans', temperature=1.0, seed=None, precision_add=None):
        self.n_components = n_components
        self.dim = dim
        self.n_iter = n_iter
        self.tol = tol
        self.device = device
        self.var_floor = var_floor
        self.prune_threshold = prune_threshold
        self.chunk_size = chunk_size
        self.init_method = init_method
        self.temperature = temperature
        self.seed = SEED if seed is None else seed
        # optional [D] diagonal added to sigma_inv after every covariance
        # (re)estimation — cannot be absorbed because input is never rescaled
        self.precision_add = precision_add
        self.mu = None
        self.log_pi = None
        self.sigma = None
        self.sigma_inv = None
        self.chol = None
        self.log_det_sigma = None

    def _apply_precision_edit(self):
        if self.precision_add is not None:
            pa = self.precision_add.to(self.device).float()
            self.sigma_inv = self.sigma_inv + torch.diag(pa)

    def state(self):
        return {'mu': self.mu, 'log_pi': self.log_pi, 'sigma_inv': self.sigma_inv,
                'log_det_sigma': self.log_det_sigma, 'n_components': self.n_components,
                'dim': self.dim, 'temperature': self.temperature}

    def load_state(self, state):
        self.mu = state['mu'].to(self.device)
        self.log_pi = state['log_pi'].to(self.device)
        self.sigma_inv = state['sigma_inv'].to(self.device)
        self.log_det_sigma = state['log_det_sigma']

    def _kmeans_init(self, data_np):
        from sklearn.cluster import MiniBatchKMeans
        K = self.n_components
        km = MiniBatchKMeans(n_clusters=K, batch_size=min(8192, data_np.shape[0]),
                             n_init=1, max_iter=20, random_state=self.seed)
        km.fit(data_np)
        self.mu = torch.from_numpy(km.cluster_centers_).float().to(self.device)

    def _random_init(self, data):
        torch.manual_seed(self.seed)
        N = data.shape[0]
        idx = torch.randperm(N, device=self.device)[:self.n_components]
        self.mu = data[idx].clone()

    def _update_sigma(self, data, Nk):
        N, D = data.shape
        if getattr(self, '_XtX_cache', None) is not None:
            XtX = self._XtX_cache
        else:
            XtX = torch.zeros(D, D, device=self.device)
            for start in range(0, N, self.chunk_size):
                end = min(start + self.chunk_size, N)
                chunk = data[start:end]
                XtX += chunk.T @ chunk
            self._XtX_cache = XtX
        weighted_means = Nk.unsqueeze(1) * self.mu
        mean_scatter = weighted_means.T @ self.mu
        sigma = (XtX - mean_scatter) / N
        sigma = 0.5 * (sigma + sigma.T)
        eigvals, eigvecs = torch.linalg.eigh(sigma)
        eigvals_clipped = torch.clamp(eigvals, min=self.var_floor)
        self.sigma = eigvecs * eigvals_clipped.unsqueeze(0) @ eigvecs.T
        self.sigma_inv = eigvecs * (1.0 / eigvals_clipped).unsqueeze(0) @ eigvecs.T
        self.log_det_sigma = eigvals_clipped.log().sum().item()
        self.chol = None
        self._apply_precision_edit()

    def fit(self, data_np, verbose=True):
        N, D = data_np.shape
        K = self.n_components
        data = torch.from_numpy(data_np).float().to(self.device)

        if self.init_method == 'kmeans':
            self._kmeans_init(data_np)
        else:
            self._random_init(data)

        self.log_pi = torch.zeros(K, device=self.device) - math.log(K)

        data_mean = torch.zeros(1, D, device=self.device)
        XtX = torch.zeros(D, D, device=self.device)
        for start in range(0, N, self.chunk_size):
            end = min(start + self.chunk_size, N)
            chunk = data[start:end]
            XtX += chunk.T @ chunk
            data_mean += chunk.sum(dim=0, keepdim=True)
        data_mean /= N
        self._XtX_cache = XtX
        global_cov = XtX / N - data_mean.T @ data_mean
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
            resp_sum = torch.zeros(K, device=self.device)
            resp_x_sum = torch.zeros(K, D, device=self.device)
            total_log_lik = 0.0

            for start in range(0, N, self.chunk_size):
                end = min(start + self.chunk_size, N)
                chunk = data[start:end]
                chunk_inv = chunk @ self.sigma_inv
                x_mahala = (chunk * chunk_inv).sum(dim=1)
                cross = chunk @ mu_sigma_inv.T          # the xᵀΣ⁻¹μ bug fix — keep verbatim
                mahalanobis = x_mahala.unsqueeze(1) - 2.0 * cross + mu_sq_mahala.unsqueeze(0)
                log_prob = -0.5 * (D * math.log(2 * math.pi) + self.log_det_sigma + mahalanobis)
                log_resp = log_prob + self.log_pi.unsqueeze(0)
                lr_max = log_resp.max(dim=1, keepdim=True).values
                chunk_log_lik = lr_max.squeeze() + (log_resp - lr_max).exp().sum(dim=1).log()
                total_log_lik += chunk_log_lik.sum().item()
                log_resp = log_resp - (lr_max + (log_resp - lr_max).exp().sum(dim=1, keepdim=True).log())
                resp = log_resp.exp()
                resp_sum += resp.sum(dim=0)
                resp_x_sum += resp.T @ chunk

            log_lik = total_log_lik / N
            Nk = resp_sum + 1e-10
            self.mu = resp_x_sum / Nk.unsqueeze(1)
            self._update_sigma(data, Nk)
            self.log_pi = Nk.log() - math.log(N)

            if verbose and it % 5 == 0:
                print(f"    EM iter {it:3d}: log-lik = {log_lik:.2f}")
            if abs(log_lik - prev_log_lik) < self.tol:
                if verbose:
                    print(f"    EM converged at iter {it}")
                break
            prev_log_lik = log_lik
        return self

    def predict_proba(self, emb_np):
        emb = torch.from_numpy(emb_np).float().to(self.device)
        T = emb.shape[0]
        K = self.n_components
        D = self.dim
        posteriors = torch.empty(T, K, device=self.device)
        with torch.no_grad():
            mu_sigma_inv = self.mu @ self.sigma_inv
            mu_sq_mahala = (mu_sigma_inv * self.mu).sum(dim=1)
            for start in range(0, T, self.chunk_size):
                end = min(start + self.chunk_size, T)
                chunk = emb[start:end]
                chunk_inv = chunk @ self.sigma_inv
                x_mahala = (chunk * chunk_inv).sum(dim=1)
                cross = chunk @ mu_sigma_inv.T
                mahalanobis = x_mahala.unsqueeze(1) - 2.0 * cross + mu_sq_mahala.unsqueeze(0)
                log_prob = -0.5 * (D * math.log(2 * math.pi) + self.log_det_sigma + mahalanobis)
                log_resp = log_prob / self.temperature + self.log_pi.unsqueeze(0)
                lr_max = log_resp.max(dim=1, keepdim=True).values
                resp = (log_resp - lr_max).exp()
                resp = resp / resp.sum(dim=1, keepdim=True)
                posteriors[start:end] = resp
        return posteriors.cpu().numpy().astype(np.float32)


def tfidf_transform(counts, train_idx, presence_threshold=0.5):
    """VERBATIM from v11: log1p TF, presence>=0.5 DF, train-only smoothed IDF,
    L2-normalized rows."""
    tf = np.log1p(counts)
    n_train = len(train_idx)
    df = (counts[train_idx] >= presence_threshold).sum(axis=0)
    idf = np.log((n_train + 1) / (df + 1)) + 1.0
    X = tf * idf[None, :]
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    return X


# ══════════════════════════════════════════════════════════════════════════
#  PARALLEL WEIGHTED LOADER
# ══════════════════════════════════════════════════════════════════════════

_W = None   # worker-global weight vector (set once per arm via initializer)


def _loader_init(w):
    global _W
    _W = w


def _load_one(path):
    try:
        x = np.load(path)
        if x.ndim != 2 or x.shape[1] != DIMS:
            return None
        return (x.astype(np.float32) * _W[None, :])
    except Exception:
        return None


def load_weighted(paths, weight_vec, n_workers):
    """Load npy files in parallel, applying Fisher weights inside the workers.
    Returns list of arrays (None for failures) in input order."""
    with Pool(processes=n_workers, initializer=_loader_init, initargs=(weight_vec,)) as pool:
        return pool.map(_load_one, paths, chunksize=16)


# ══════════════════════════════════════════════════════════════════════════
#  ARM DRIVER
# ══════════════════════════════════════════════════════════════════════════

def run_arm(arm, df, stats_path, n_workers, device):
    """One experiment arm: weight geometry -> fit GMM -> encode -> TF-IDF -> LR.
    Returns metrics dict."""
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f"ARM {arm['name']}: source={arm['source']} alpha={arm['alpha']}")
    print(f"{'='*70}")

    eta2 = compute_eta2(stats_path)[arm['source']]
    w = make_weight_vector(eta2, arm['alpha'])
    nz = int((w > 1e-8).sum())
    print(f"  weights: nonzero dims {nz}/1024 | max {w.max():.3f} | "
          f"median {np.median(w):.4f} | top5 dims {np.argsort(w)[::-1][:5].tolist()}")

    train_mask = (df['split'] == 'train').values
    test_mask = (df['split'] == 'test').values
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    # ── PASS 1 (memory-bounded): load TRAIN utterances only, fill a
    # preallocated slab in place — avoids the 14+ GB peak of load-everything-
    # then-concatenate. Peak ≈ 5.4 GB slab + small temporaries.
    n_fail = 0
    tl = time.time()
    train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
    train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
    total_train_frames = sum(train_frames)
    print(f"  PASS 1: loading {len(train_paths)} train utterances into slab "
          f"({total_train_frames:,} frames ≈ {total_train_frames*DIMS*4/1e9:.1f} GB)...")
    slab = np.empty((total_train_frames, DIMS), dtype=np.float32)
    offsets = np.zeros(len(train_idx) + 1, dtype=np.int64)
    for k in range(len(train_idx)):
        offsets[k + 1] = offsets[k] + train_frames[k]

    arrs = load_weighted(train_paths, w, n_workers)
    n_fail += sum(1 for a in arrs if a is None)
    # fill slab in place; remember which utterances failed
    train_ok = np.ones(len(train_idx), dtype=bool)
    for k, a in enumerate(arrs):
        if a is None or a.shape[0] != train_frames[k]:
            train_ok[k] = False
            continue
        slab[offsets[k]:offsets[k + 1]] = a
    del arrs
    print(f"  PASS 1 loaded in {(time.time()-tl)/60:.1f} min | failures: {n_fail}")

    print(f"  fitting GMM K={K} on {slab.shape[0]:,} weighted frames...")
    tf_ = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                     init_method=INIT_METHOD, temperature=TEMPERATURE)
    gmm.fit(slab, verbose=True)
    fit_s = time.time() - tf_
    print(f"  GMM fit: {fit_s:.0f}s")

    # ── encode TRAIN utterances directly from slab slices (no extra memory),
    # then free the slab before touching test data.
    print("  encoding train from slab...")
    te = time.time()
    n = len(df)
    soft_counts = np.zeros((n, K), dtype=np.float32)
    for k, i in enumerate(train_idx):
        if not train_ok[k]:
            continue
        seg = slab[offsets[k]:offsets[k + 1]]
        posteriors = gmm.predict_proba(seg)
        soft_counts[i] = posteriors.sum(axis=0)
    print(f"  train encode: {time.time()-te:.0f}s")
    del slab
    torch.cuda.empty_cache()

    # ── PASS 2: load TEST utterances, encode, release
    tl2 = time.time()
    test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
    print(f"  PASS 2: loading {len(test_paths)} test utterances...")
    arrs = load_weighted(test_paths, w, n_workers)
    n_fail += sum(1 for a in arrs if a is None)
    for k, i in enumerate(test_idx):
        if arrs[k] is None:
            continue
        posteriors = gmm.predict_proba(arrs[k])
        soft_counts[i] = posteriors.sum(axis=0)
    print(f"  test load+encode: {(time.time()-tl2)/60:.1f} min | total failures: {n_fail}")
    del gmm, arrs
    torch.cuda.empty_cache()

    # ── TF-IDF + LR (verbatim v11 evaluation path)
    X = tfidf_transform(soft_counts, train_idx)
    y = df['emotion'].values

    from sklearn.linear_model import LogisticRegression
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
    gap = WA - BASELINE_WA

    res = {
        'arm': arm['name'], 'alpha': arm['alpha'], 'source': arm['source'],
        'WA': WA, 'UA': UA, 'delta_WA_vs_baseline': gap,
        'per_class_recall': recalls, 'fit_time_s': fit_s,
        'n_load_failures': n_fail, 'nonzero_weight_dims': nz,
        'runtime_min': (time.time() - t0) / 60,
        'preds': preds, 'truth': truth,
    }
    print(f"\n  ==> ARM {arm['name']}: WA {WA:.2f}% (baseline {BASELINE_WA}, "
          f"delta {gap:+.2f}) | UA {UA:.2f}% (baseline {BASELINE_UA})")
    print(f"      per-class recall: "
          + ' '.join(f'{e}:{recalls.get(e, 0):.0f}' for e in EMOTIONS6))
    return res


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    stats_path = OUT_DIR / 'utterance_stats_train.npz'
    if not stats_path.exists() and (DRIVE_BACKUP / 'utterance_stats_train.npz').exists():
        print('copying utterance_stats_train.npz from Drive backup...')
        shutil.copy(DRIVE_BACKUP / 'utterance_stats_train.npz', stats_path)
    if not stats_path.exists():
        raise RuntimeError('utterance_stats_train.npz missing — run fisher_analysis.py first')
    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        print('copying utterance_index.pkl from Drive backup...')
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    if not index_path.exists():
        raise RuntimeError('utterance_index.pkl missing — run build_index.py first')
    with open(index_path, 'rb') as f:
        df = pickle.load(f)
    print(f'utterance index: {len(df)} rows '
          f'({(df.split == "train").sum()} train / {(df.split == "test").sum()} test)')

    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for GMM fitting — switch Colab to an L4 runtime')
    device = 'cuda'
    free, total = torch.cuda.mem_get_info()
    print(f'GPU: {free/1e9:.1f} GB free / {total/1e9:.1f} GB total | '
          f'CHUNK_SIZE={CHUNK_SIZE} | vCPUs={os.cpu_count()}')

    n_workers = min(os.cpu_count() or 2, 8)
    results = []
    for arm in ARMS:
        try:
            res = run_arm(arm, df, stats_path, n_workers, device)
            results.append(res)
            # checkpoint after every arm — a crash never loses finished arms
            with open(RESULTS_DIR / 'reweight_results.pkl', 'wb') as f:
                pickle.dump(results, f)
        except Exception as e:
            print(f'ARM {arm["name"]} FAILED: {e}')
            results.append({'arm': arm['name'], 'error': str(e)})

    # ── summary table ──────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print('SUMMARY — Fisher-weighted geometry vs baseline')
    print(f"{'='*70}")
    print(f'baseline (July, unweighted): WA {BASELINE_WA}% | UA {BASELINE_UA}%')
    print(f"{'arm':<22} {'WA':>7} {'dWA':>6} {'UA':>7}  per-class recall")
    for r in results:
        if 'error' in r:
            print(f"{r['arm']:<22} ERROR: {r['error'][:50]}")
            continue
        pc = ' '.join(f'{e}:{r["per_class_recall"].get(e, 0):.0f}' for e in EMOTIONS6)
        print(f"{r['arm']:<22} {r['WA']:>6.2f}% {r['delta_WA_vs_baseline']:>+5.2f} "
              f"{r['UA']:>6.2f}%  {pc}")

    print('\nPREDICTION CHECKS (registered in advance):')
    a0 = next((r for r in results if r.get('arm') == 'A0_utt_a0.0_control' and 'WA' in r), None)
    if a0:
        dev = a0['WA'] - BASELINE_WA
        print(f"  control replication: WA {a0['WA']:.2f}% vs baseline {BASELINE_WA}% "
              f"(deviation {dev:+.2f} — small deviation validates the replication)")
    for r in results:
        if 'WA' not in r or r['arm'].startswith('A0'):
            continue
        hap = r['per_class_recall'].get('hap', 0)
        exc = r['per_class_recall'].get('exc', 0)
        print(f"  {r['arm']}: P1 canary hap+exc recall = {hap:.0f}/{exc:.0f} "
              f"(improvement here = reweighting reaches the starved classes)")

    # ── backup ─────────────────────────────────────────────────────────────
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h21_reweight')
            dst.mkdir(parents=True, exist_ok=True)
            for fp in RESULTS_DIR.iterdir():
                shutil.copy(fp, dst / fp.name)
            print(f'\nbacked up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')

    print(f'\ntotal experiment runtime: {(time.time()-t00)/60:.1f} min')
    return results


if __name__ == '__main__':
    main()
