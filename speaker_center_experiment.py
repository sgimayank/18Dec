"""
speaker_center_experiment.py — the nuisance-causality test
==========================================================
The cluster probe showed occupancy is heavily speaker-organized (75.5%
speaker-probe accuracy even at L18; 93.7% at L6), and H22/H21 together
say geometry is a small lever while nuisance structure dominates. This
experiment makes the causal test: remove each speaker's mean frame from
ALL their frames before clustering and encoding. If speaker-capture is
what limits accuracy, performance should RISE — plus speaker-probe
accuracy on the resulting histograms should collapse. If performance
FALLS, speaker means carry emotion-relevant information (speakers have
emotional personalities) — equally informative, opposite direction.

Method:
  train speakers: mean computed over all their TRAIN frames (train-only)
  test speakers:  mean over their own TEST frames — no labels involved,
                  i.e. pure unsupervised speaker adaptation. (Noted as a
                  task-property change: real deployment would estimate
                  the mean online. Accepted for a mechanism probe.)
  control:        EXACTLY the control_v3 result already measured
                  (WA 56.32 — same seed/data/pipeline, no refit needed)

Runtime ~5 min on L4. Outputs: WA/UA/per-class + speaker/emotion probe
comparison vs cached control histograms.
"""

import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from reweight_experiment import (
    TorchGMMv3, tfidf_transform, load_weighted, DIMS, K, EM_ITER,
    VAR_FLOOR, CHUNK_SIZE, INIT_METHOD, TEMPERATURE, EMOTIONS6,
    OUT_DIR, DRIVE_BACKUP, SEED,
)

RESULTS_DIR = Path('/content/h23_spkcenter')
CONTROL_WA = 56.32   # control_v3 — identical seed/data/pipeline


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


def probe(X, labels, train_idx, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    y = labels[train_idx]
    tr, va = train_test_split(np.arange(len(y)), test_size=0.2,
                              random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
    clf.fit(X[train_idx][tr], y[tr])
    return float((clf.predict(X[train_idx][va]) == y[va]).mean() * 100)


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    n_workers = min(os.cpu_count() or 2, 8)

    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    n = len(df)

    # ── load unweighted ────────────────────────────────────────────────
    ones = np.ones(DIMS, dtype=np.float32)
    print('loading train slab + test arrays...')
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

    # ── per-speaker mean centering ─────────────────────────────────────
    print('computing per-speaker means and centering...')
    spk_ids = df['speaker_id'].values
    # train: speaker means over all train frames of that speaker
    spk_mean = {}
    spk_sum, spk_cnt = {}, {}
    for k, i in enumerate(train_idx):
        sp = spk_ids[i]
        seg = slab_tr[offsets[k]:offsets[k + 1]]
        s = seg.sum(axis=0)
        if sp not in spk_sum:
            spk_sum[sp] = np.zeros(DIMS, dtype=np.float64)
            spk_cnt[sp] = 0
        spk_sum[sp] += s
        spk_cnt[sp] += seg.shape[0]
    for sp in spk_sum:
        spk_mean[sp] = (spk_sum[sp] / spk_cnt[sp]).astype(np.float32)
    print(f'  train speakers: {sorted(spk_mean.keys())}')

    for k, i in enumerate(train_idx):
        slab_tr[offsets[k]:offsets[k + 1]] -= spk_mean[spk_ids[i]][None, :]

    # test: means from own (unlabeled) frames
    test_arrs_c = []
    tspk_sum, tspk_cnt = {}, {}
    for k, i in enumerate(test_idx):
        a = test_arrs[k]
        if a is None:
            test_arrs_c.append(None)
            continue
        sp = spk_ids[i]
        if sp not in tspk_sum:
            tspk_sum[sp] = np.zeros(DIMS, dtype=np.float64)
            tspk_cnt[sp] = 0
        tspk_sum[sp] += a.sum(axis=0)
        tspk_cnt[sp] += a.shape[0]
        test_arrs_c.append(a)
    for sp in tspk_sum:
        spk_mean[sp] = (tspk_sum[sp] / tspk_cnt[sp]).astype(np.float32)
    print(f'  all speakers after test pass: {sorted(spk_mean.keys())}')
    for k, i in enumerate(test_idx):
        if test_arrs_c[k] is not None:
            test_arrs_c[k] = test_arrs_c[k] - spk_mean[spk_ids[i]][None, :]

    # ── fit frozen pipeline on centered data ───────────────────────────
    print(f'fitting GMM K={K} on speaker-centered frames...')
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tf_ = time.time()
    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                     init_method=INIT_METHOD, temperature=TEMPERATURE)
    gmm.fit(slab_tr, verbose=True)
    print(f'  GMM fit: {time.time()-tf_:.0f}s')

    soft_counts = np.zeros((n, K), dtype=np.float32)
    for k, i in enumerate(train_idx):
        soft_counts[i] = gmm.predict_proba(slab_tr[offsets[k]:offsets[k + 1]]).sum(axis=0)
    for k, i in enumerate(test_idx):
        if test_arrs_c[k] is not None:
            soft_counts[i] = gmm.predict_proba(test_arrs_c[k]).sum(axis=0)
    del gmm
    torch.cuda.empty_cache()

    res = evaluate(soft_counts, df)
    np.save(RESULTS_DIR / 'hists_spkcenter.npy', soft_counts)
    print(f"\n  ==> speaker-centered: WA {res['WA']:.2f} | UA {res['UA']:.2f} | "
          + ' '.join(f'{e}:{res["recalls"].get(e, 0):.0f}' for e in EMOTIONS6))
    print(f"  control (uncentered): WA {CONTROL_WA:.2f} | UA 54.84 | "
          "hap:28 sad:69 neu:61 ang:66 exc:53 fru:53")
    print(f"  DELTA: {res['WA'] - CONTROL_WA:+.2f} WA | {res['UA'] - 54.84:+.2f} UA")

    # ── probe comparison: did speaker organization actually collapse? ──
    print('\nprobe check (mechanism validation):')
    Xc = tfidf_transform(soft_counts, train_idx)
    emo = df['emotion'].values
    spk_probe_c = probe(Xc, spk_ids, train_idx)
    emo_probe_c = probe(Xc, emo, train_idx)
    print(f'  centered:   speaker probe {spk_probe_c:.1f}% | emotion probe {emo_probe_c:.1f}%')
    print(f'  reference (uncentered L18 from cluster_probe): speaker ~75.5% | emotion ~56.7%')
    ctrl_path = Path('/content/h21_train_metric/hists_control_v3.npy')
    if not ctrl_path.exists():
        ctrl_path = Path('/content/drive/MyDrive/h21_train_metric/hists_control_v3.npy')
    if ctrl_path.exists():
        ctrl_counts = np.load(ctrl_path)
        Xb = tfidf_transform(ctrl_counts, train_idx)
        print(f'  measured control this instance: speaker probe {probe(Xb, spk_ids, train_idx):.1f}% | '
              f'emotion probe {probe(Xb, emo, train_idx):.1f}%')

    print('\npre-registered reading:')
    print('  WA UP + speaker probe DOWN => nuisance-capture was causal: mechanism')
    print('    confirmed AND free accuracy — centering becomes standard preprocessing')
    print('  WA DOWN => speaker means carry emotion-relevant information: speakers')
    print('    have emotional personalities; nuisance removal removes signal too —')
    print('    points to softer invariance methods rather than hard subtraction')
    print('  WA FLAT + probe DOWN => speaker geometry was orthogonal to emotion')
    print('    readout all along; capacity was never the binding constraint')

    res['probes'] = {'spk': spk_probe_c, 'emo': emo_probe_c}
    with open(RESULTS_DIR / 'spkcenter_results.pkl', 'wb') as f:
        pickle.dump(res, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h23_spkcenter')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(RESULTS_DIR, dst)
            print(f'\nbacked up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
