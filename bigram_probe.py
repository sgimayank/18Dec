"""
bigram_probe.py — does sequential ORDER carry exploitable emotion signal?
==========================================================================
The one structural hypothesis never tested in this program: fine-grained
sequential motifs. BoW is permutation-invariant by construction; the
temporal probe proved occupancy-level dynamics redundant — but micro-order
('cluster i tends to be followed by cluster j') is untouched.

Method (classical NLP answer to motifs — n-grams before transformers):
  1. hard cluster IDs per frame (argmax posterior, canonical K=4096 GMM)
  2. run-length collapse consecutive duplicates (frames mostly repeat —
     raw self-transitions would dominate and encode only duration)
  3. count transition bigrams (i->j) over collapsed sequences
  4. train-only bigram vocabulary (total train count >= MIN_COUNT)
  5. log1p TF x nonzero-IDF, L2 rows — identical readout as canonical

Arms (zero-noise: same GMM, same split, same LR):
  uni        — soft-posterior unigram bag alone (canonical control/nz reference)
  bi         — bigram counts alone
  uni+bi     — concatenation of separately-tfidf-normalized views

Split: simple sessions 1-4 train / session 5 test (canonical protocol).
Leakage discipline: GMM fit on train-only (canonical checkpoint chain),
bigram vocabulary from train only, IDF from train only.

Pre-registered reading:
  (uni+bi) - uni >= +0.5 WA  => sequential order carries exploitable
      signal beyond occupancy — the transformer/sequence-modeling road
      is JUSTIFIED and becomes the program's next major direction
  flat or negative => motif hypothesis dead at fine grain; combined with
      the closed temporal arc, sequence order in this representation is
      certified redundant — the strongest possible case that only
      feature-level change (fine-tuning) can help

GMM checkpoint chain (first hit wins):
  Drive h25_temporal/gmm_control_k4096.pt  (canonical December fit)
  Drive h33_loso/gmm_Session5.pt           (fold-5 fit, same train sessions)
  refit fresh                              (slow fallback)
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

RESULTS_DIR = Path('/content/h35_bigram')
MIN_COUNT = 5


def rle_collapse(ids):
    if len(ids) == 0:
        return ids
    keep = np.concatenate(([True], ids[1:] != ids[:-1]))
    return ids[keep]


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
    print(f'device: {device}')
    n_workers = min(os.cpu_count() or 2, 8)
    y = df['emotion'].values
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    n = len(df)

    # ---- GMM checkpoint chain ----
    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CPU_CHUNK,
                     init_method=INIT_METHOD, temperature=TEMPERATURE)
    ckpt_local = RESULTS_DIR / 'gmm_control_k4096.pt'
    candidates = [
        Path('/content/drive/MyDrive/h25_temporal/gmm_control_k4096.pt'),
        Path('/content/drive/MyDrive/h33_loso/gmm_Session5.pt'),
    ]
    for c in candidates:
        if c.exists() and not ckpt_local.exists():
            print(f'GMM checkpoint from {c}')
            shutil.copy(c, ckpt_local)
            break
    if ckpt_local.exists():
        gmm.load_state(torch.load(ckpt_local, map_location=device, weights_only=False))
        print('canonical K=4096 GMM loaded')
    else:
        print('no checkpoint found — refitting on sessions 1-4 train (slow fallback)')
        ones_tmp = np.ones(DIMS, dtype=np.float32)
        train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
        train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
        slab = np.empty((sum(train_frames), DIMS), dtype=np.float32)
        pos = 0
        BATCH = 400
        for bstart in range(0, len(train_idx), BATCH):
            bend = min(bstart + BATCH, len(train_idx))
            arrs = load_weighted(train_paths[bstart:bend], ones_tmp, n_workers)
            for a in arrs:
                if a is not None:
                    slab[pos:pos + a.shape[0]] = a
                    pos += a.shape[0]
            del arrs
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        gmm.fit(slab[:pos], verbose=True)
        torch.save(gmm.state(), ckpt_local)
        del slab

    # ---- encode: hard IDs + soft counts per utterance (cached) ----
    cache = RESULTS_DIR / 'encoding_cache.npz'
    ones = np.ones(DIMS, dtype=np.float32)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        soft_counts, id_seqs = z['soft_counts'], z['id_seqs']
        print('encoding cache loaded')
    else:
        print('encoding all utterances (hard IDs + soft counts)...')
        te = time.time()
        soft_counts = np.zeros((n, K), dtype=np.float32)
        id_seqs = np.empty(n, dtype=object)
        paths = list(df['npy_path'])
        BATCH = 400
        for bstart in range(0, n, BATCH):
            bend = min(bstart + BATCH, n)
            arrs = load_weighted(paths[bstart:bend], ones, n_workers)
            for kb, a in enumerate(arrs):
                k = bstart + kb
                if a is None:
                    id_seqs[k] = np.zeros(0, dtype=np.int32)
                    continue
                P = gmm.predict_proba(a)
                soft_counts[k] = P.sum(axis=0)
                id_seqs[k] = P.argmax(axis=1).astype(np.int32)
            del arrs
            if (bstart // BATCH) % 5 == 0:
                print(f'  {bend}/{n} utterances...')
        np.savez(cache, soft_counts=soft_counts, id_seqs=id_seqs)
        print(f'  encoded in {(time.time()-te)/60:.1f} min')

    # ---- bigram construction ----
    print('building bigram counts (RLE-collapsed sequences)...')
    pair_seqs = []
    coll_lens = []
    for k in range(n):
        ids = rle_collapse(id_seqs[k])
        coll_lens.append(len(ids))
        pairs = ids[:-1].astype(np.int64) * K + ids[1:].astype(np.int64) if len(ids) > 1 \
            else np.zeros(0, dtype=np.int64)
        pair_seqs.append(pairs)
    print(f'  collapsed length: raw median frames/utt vs collapsed — '
          f'median collapsed len {int(np.median(coll_lens))}')

    # train-only vocabulary — one pooled count pass
    train_pool = np.concatenate([pair_seqs[i] for i in train_idx if len(pair_seqs[i])]) \
        if any(len(pair_seqs[i]) for i in train_idx) else np.zeros(0, dtype=np.int64)
    uniq_pairs, uniq_cnts = np.unique(train_pool, return_counts=True)
    n_observed = len(uniq_pairs)
    vocab_pairs = sorted(uniq_pairs[uniq_cnts >= MIN_COUNT].tolist())
    vocab = {p: j for j, p in enumerate(vocab_pairs)}
    V = len(vocab)
    n_observed = len(train_pair_counts)
    print(f'  bigram vocabulary: {V:,} (of {n_observed:,} observed in train, min count {MIN_COUNT})')

    # sparse bigram count matrix
    from scipy import sparse
    rows, cols, vals = [], [], []
    for k in range(n):
        if len(pair_seqs[k]) == 0:
            continue
        uniq, cnts = np.unique(pair_seqs[k], return_counts=True)
        for p, c in zip(uniq, cnts):
            j = vocab.get(int(p))
            if j is not None:
                rows.append(k); cols.append(j); vals.append(float(c))
    B = sparse.csr_matrix((vals, (rows, cols)), shape=(n, V), dtype=np.float32)
    print(f'  bigram matrix: {B.shape}, nnz {B.nnz:,}')

    # ---- tfidf-nz for both views ----
    def tfidf_nz_sparse(counts_csr):
        tf = counts_csr.copy()
        tf.data = np.log1p(tf.data)
        dfc = np.diff(tf[train_idx].tocsc().indptr)  # nonzero count per column
        idf = np.log((len(train_idx) + 1) / (dfc + 1)) + 1.0
        X = (tf @ sparse.diags(idf)).tocsr()                       # column scaling
        norms = np.asarray(np.sqrt(X.multiply(X).sum(axis=1))).ravel() + 1e-10
        return (sparse.diags(1.0 / norms) @ X).tocsr()             # row scaling

    Xu_dense = tfidf_nz(soft_counts, train_idx)          # canonical unigram view
    Xb = tfidf_nz_sparse(B)                              # bigram view
    Xu = sparse.csr_matrix(Xu_dense)
    Xcat = sparse.hstack([Xu, Xb]).tocsr()

    # ---- evaluate arms ----
    from sklearn.linear_model import LogisticRegression
    ytr, yte = y[train_idx], y[test_idx]
    print()
    print('=' * 72)
    print('BIGRAM PROBE — session5 test, nz-idf everywhere, LR balanced C=1.0')
    print('=' * 72)
    results = {}
    for name, X in [('uni', Xu), ('bi', Xb), ('uni+bi', Xcat)]:
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                 random_state=SEED, n_jobs=-1)
        clf.fit(X[train_idx], ytr)
        WA, UA, recs = metric_rows(clf.predict(X[test_idx]), yte)
        results[name] = (WA, UA, recs)
        print(f'{name:>8}: WA {WA:.2f} UA {UA:.2f} | '
              + ' '.join(f'{e}:{recs.get(e, 0):.0f}' for e in EMOTIONS6))

    d = results['uni+bi'][0] - results['uni'][0]
    print()
    print(f'additivity delta (uni+bi) - uni = {d:+.2f} WA')
    print('pre-registered reading:')
    print('  >= +0.5 => sequential order carries exploitable signal —')
    print('    sequence-modeling road JUSTIFIED (small transformer next)')
    print('  <  +0.5 => motif hypothesis dead at fine grain; order certified')
    print('    redundant — strongest case that only feature-level change helps')

    pickle.dump({'results': {k: v[:2] for k, v in results.items()},
                 'vocab_size': V, 'delta': d},
                open(RESULTS_DIR / 'bigram_results.pkl', 'wb'))
    try:
        drive_out = '/content/drive/MyDrive/h35_bigram'
        os.makedirs(drive_out, exist_ok=True)
        shutil.copy(RESULTS_DIR / 'bigram_results.pkl', f'{drive_out}/bigram_results.pkl')
        shutil.copy(cache, f'{drive_out}/encoding_cache.npz')
        print(f'\nbacked up to Drive: {drive_out}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
