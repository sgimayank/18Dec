"""
knn_probe.py — how much raw LOCAL per-frame emotion information exists?
========================================================================
User-designed experiment: no GMM encoding, no trained readout — pure
neighborhood evidence. Each test frame finds its k nearest TRAIN frames;
neighbors vote with their source utterance's emotion label (NOT their
cluster posterior — circular logic, correctly rejected by the user);
votes form a 6-dim distribution; mean-pool over the utterance.

MEASUREMENT, not competitor: quantifies local per-frame emotion signal
without any trained machinery. Pre-registered prediction: well below the
pipeline's 55-58 WA (holography — emotion is a weak diffuse perturbation,
neighborhoods are acoustically dominated). A high score would FALSIFY
holography and reopen everything.

Arms:
  3 distance metrics — cosine / euclid / mahalanobis(tied-cov whitening)
  5 k values         — 100/320/1000/3200/10000 (320 ~= mean cluster pop.)
  2 vote weightings  — raw / classcorr (inverse class-mass corrected)

NOTE on the 'statistical processing' variant (tiny trained readout on
train-side votes): deliberately deferred. Train-frame neighbor voting
needs same-utterance exclusion (frames of one utterance all carry its
label — naive voting leaks it), which complicates the chunked top-k
machinery substantially. The pure measurement below is decisive on its
own; if it fires, v2 with proper exclusion is warranted.

Memory design: base tensor rebuilt per metric on GPU and freed after;
norm-correction trick avoids augmented-matrix copies. Peak ~8-9 GB GPU.

Split: canonical sessions 1-4 train / session 5 test.
Leakage: neighbors from train frames only; votes use train labels only;
mahalanobis whitens with the train-only fold-5 GMM tied covariance.
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys, time, pickle, shutil
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweight_experiment import load_weighted, DIMS, EMOTIONS6, OUT_DIR

RESULTS_DIR = Path('/content/h37_knn')
K_GRID = [100, 320, 1000, 3200, 10000]
KMAX = max(K_GRID)
METRICS = ['cosine', 'euclid', 'mahalanobis']
TEST_CHUNK = 2000
TRAIN_CHUNK = 50000
# scaled up automatically on big-memory GPUs (A100+) in main()


def metric_rows(preds, truth):
    WA = float((preds == truth).mean() * 100)
    recs = {e: float((preds[truth == e] == e).mean() * 100) for e in EMOTIONS6 if (truth == e).sum() > 0}
    return WA, float(np.mean(list(recs.values()))), recs


def topk_neighbors(query, base, kmax, base_corr=None):
    """running-merge top-k by score = query.base^T (+ base_corr per base row).
    Handles the exact euclidean-family ordering without augmented copies:
    distance^2 minimized <=> maximize x.y - 0.5||y||^2  => base_corr = -0.5||y||^2."""
    device = query.device
    nq = query.shape[0]
    best_v = torch.full((nq, kmax), -1e30, device=device)
    best_i = torch.zeros((nq, kmax), dtype=torch.int64, device=device)
    nb = base.shape[0]
    for start in range(0, nb, TRAIN_CHUNK):
        end = min(start + TRAIN_CHUNK, nb)
        sims = query @ base[start:end].T                       # [nq, cb]
        if base_corr is not None:
            sims += base_corr[start:end].unsqueeze(0)
        v, i = torch.topk(sims, min(kmax, end - start), dim=1)
        i = i + start
        cat_v = torch.cat([best_v, v], dim=1)
        cat_i = torch.cat([best_i, i], dim=1)
        best_v, order = torch.topk(cat_v, kmax, dim=1)
        best_i = torch.gather(cat_i, 1, order)
        del sims, v, i, cat_v, cat_i
    return best_i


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
        print('FATAL: needs GPU (dense kNN over 1.3M x 1024)')
        sys.exit(1)
    device = 'cuda'
    global TEST_CHUNK, TRAIN_CHUNK
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    torch.backends.cuda.matmul.allow_tf32 = True   # A100 tensor cores: ~8x matmul
    torch.backends.cudnn.allow_tf32 = True
    if vram_gb > 30:
        TEST_CHUNK, TRAIN_CHUNK = 8000, 150000
    print(f'device: {torch.cuda.get_device_name(0)} ({vram_gb:.0f} GB) '
          f'chunks {TEST_CHUNK}x{TRAIN_CHUNK} tf32=on')

    n_workers = min(os.cpu_count() or 2, 24)
    y = df['emotion'].values
    emo_list = sorted(set(y.tolist()))
    emo2i = {e: i for i, e in enumerate(emo_list)}
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]

    # ---- train slab + per-frame emotion label ----
    print('loading train slab...')
    ones = np.ones(DIMS, dtype=np.float32)
    train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
    train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
    train_emo = [emo2i[df.iloc[i]['emotion']] for i in train_idx]
    n_frames = sum(train_frames)
    slab = np.empty((n_frames, DIMS), dtype=np.float32)
    frame_emo = np.zeros(n_frames, dtype=np.int8)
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
        frame_cls = train_emo[k]
        frame_emo[offsets[k]:offsets[k + 1]] = frame_cls
    print(f'  {n_frames:,} train frames')

    class_counts = np.array([(frame_emo == c).sum() for c in range(6)], dtype=np.float64)
    inv_class = (1.0 / class_counts)
    inv_class = inv_class / inv_class.mean()
    print('  train frame class counts:', {emo_list[c]: int(class_counts[c]) for c in range(6)})

    # ---- test arrays, concatenated with utterance boundaries ----
    test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
    test_arrs = load_weighted(test_paths, ones, n_workers)
    utt_slices = []
    big_parts = []
    pos = 0
    for a in test_arrs:
        if a is not None:
            big_parts.append(a)
            utt_slices.append((pos, pos + a.shape[0]))
            pos += a.shape[0]
        else:
            utt_slices.append((pos, pos))
    big = np.concatenate(big_parts, axis=0)
    nf = big.shape[0]
    print(f'  {nf:,} test frames in {len(test_arrs)} utterances')

    frame_truth = np.zeros(nf, dtype=np.int8)
    for ui, (s, e) in enumerate(utt_slices):
        if e > s:
            frame_truth[s:e] = emo2i[df.iloc[test_idx[ui]]['emotion']]
    yte = y[test_idx]

    # ---- mahalanobis whitener from train-only fold-5 GMM ----
    whitener = None
    for c in [Path('/content/drive/MyDrive/h33_loso/gmm_Session5.pt'),
              Path('/content/drive/MyDrive/h25_temporal/gmm_control_k4096.pt')]:
        if c.exists():
            st = torch.load(c, map_location='cpu', weights_only=False)
            si = st['sigma_inv'].float()
            eigvals, eigvecs = torch.linalg.eigh(si)
            whitener = (eigvecs * eigvals.clamp(min=1e-8).sqrt().unsqueeze(0)).numpy().astype(np.float32)
            print(f'mahalanobis whitener from {c.name}')
            break
    if whitener is None:
        print('WARNING: no GMM checkpoint found — mahalanobis arm skipped')

    results = {}
    for metric in METRICS:
        if metric == 'mahalanobis' and whitener is None:
            continue
        tm = time.time()
        print(f'\n[{metric}] building metric-transformed bases...')
        base_np = slab.astype(np.float32)
        q_np = big.astype(np.float32)
        base_corr = None
        if metric == 'cosine':
            base_np /= np.linalg.norm(base_np, axis=1, keepdims=True) + 1e-8
            q_np /= np.linalg.norm(q_np, axis=1, keepdims=True) + 1e-8
        elif metric == 'mahalanobis':
            base_np = base_np @ whitener
            q_np = q_np @ whitener
        if metric in ('euclid', 'mahalanobis'):
            base = torch.from_numpy(base_np).float().to(device)
            base_corr = -0.5 * (base * base).sum(dim=1)          # exact ordering trick
        else:
            base = torch.from_numpy(base_np).float().to(device)
        q_all = torch.from_numpy(q_np).float().to(device)
        del base_np, q_np

        print(f'[{metric}] neighbor voting over {nf:,} test frames...')
        votes = np.zeros((nf, 6, len(K_GRID)), dtype=np.float32)
        for qs in range(0, nf, TEST_CHUNK):
            qe = min(qs + TEST_CHUNK, nf)
            idx = topk_neighbors(q_all[qs:qe], base, KMAX, base_corr)
            labs = frame_emo[idx.cpu().numpy()]                  # [cq, KMAX]
            for j, kk in enumerate(K_GRID):
                sub = labs[:, :kk]
                for c in range(6):
                    votes[qs:qe, c, j] = (sub == c).mean(axis=1)
            del idx, labs
            torch.cuda.empty_cache()
        print(f'[{metric}] votes in {(time.time()-tm)/60:.1f} min')
        del base, q_all
        torch.cuda.empty_cache()

        res_m = {}
        for weighting, mult in [('raw', np.ones(6, np.float32)),
                                ('classcorr', inv_class.astype(np.float32))]:
            rows = []
            for j, kk in enumerate(K_GRID):
                v = votes[:, :, j] * mult[None, :]
                frame_acc = float((v.argmax(axis=1) == frame_truth).mean() * 100)
                preds = []
                for ui, (s, e) in enumerate(utt_slices):
                    if e > s:
                        preds.append(emo_list[v[s:e].mean(axis=0).argmax()])
                    else:
                        preds.append(emo_list[0])
                WA, UA, recs = metric_rows(np.array(preds), yte)
                rows.append({'k': kk, 'WA': WA, 'UA': UA, 'frame_acc': frame_acc, 'recs': recs})
                print(f'  [{metric}/{weighting}] k={kk:>5}: WA {WA:.2f} UA {UA:.2f} '
                      f'frame-acc {frame_acc:.1f} | '
                      + ' '.join(f'{e2}:{recs.get(e2, 0):.0f}' for e2 in EMOTIONS6))
            res_m[weighting] = rows
        results[metric] = res_m
        pickle.dump(results, open(RESULTS_DIR / 'knn_results.pkl', 'wb'))
        try:
            os.makedirs('/content/drive/MyDrive/h37_knn', exist_ok=True)
            shutil.copy(RESULTS_DIR / 'knn_results.pkl', '/content/drive/MyDrive/h37_knn/knn_results.pkl')
        except Exception:
            pass

    print()
    print('=' * 72)
    print('KNN PROBE SUMMARY — raw local per-frame emotion information')
    print('=' * 72)
    print('pre-registered reading:')
    print('  all cells well below 55 WA => holography confirmed locally: the')
    print('    trained readout is LOAD-BEARING; the gap measures what the')
    print('    pipeline machinery adds over naive neighborhood evidence')
    print('  any cell near/above 50 WA => holography FALSIFIED — reopen all')
    print('  k-curve shape: rise-and-plateau = diffuse-global signal;')
    print('    peak at small k = genuine local structure exists')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
