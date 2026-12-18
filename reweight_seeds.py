"""
reweight_seeds.py — multi-seed replication of the key reweighting arms
======================================================================
The single-seed sweep (reweight_experiment.py) left the decisive question
unanswered: is the alpha=2.0 advantage over control real, or one k-means++
lottery ticket? This script runs the two key arms — A0 (unweighted control)
and A3 (utterance-eta2, alpha=2.0) — across 3 independent GMM seeds each,
PAIRED by seed, and reports per-seed deltas.

Pre-registered reading:
  - A3-A0 delta consistent in sign across >=2/3 seeds AND mean delta > 0:
    the reweighting effect is REAL -> extend the alpha sweep upward
  - sign flips across seeds: the sweep differences were noise; noise floor
    calibrated; reweighting at these strengths is a measured null

Cost: ~15-20 min on L4. Histograms for every (arm, seed) are saved to
Drive so future classifier-side analyses never need to refit.
Leakage hygiene: weights from train-only stats; seeds vary nothing else.
"""

import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from reweight_experiment import (
    TorchGMMv3, compute_eta2, make_weight_vector, tfidf_transform,
    load_weighted, DIMS, K, EM_ITER, VAR_FLOOR, CHUNK_SIZE, INIT_METHOD,
    TEMPERATURE, EMOTIONS6, OUT_DIR, RESULTS_DIR, DRIVE_BACKUP,
)

import torch

SEEDS = [101, 202, 303]
ARMS = [
    {'name': 'A0_control', 'source': 'utt', 'alpha': 0.0},
    {'name': 'A3_utt_a2.0', 'source': 'utt', 'alpha': 2.0},
]
HIST_DIR = RESULTS_DIR / 'hists'


def fit_encode_arm_seed(arm, seed, df, stats_path, n_workers, device):
    """Fit GMM with given seed on arm-weighted geometry; encode train+test.
    Returns soft_counts histogram matrix (n_utt x K)."""
    import time as _t
    t0 = _t.time()
    eta2 = compute_eta2(stats_path)[arm['source']]
    w = make_weight_vector(eta2, arm['alpha'])

    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]

    train_paths = [df.iloc[i]['npy_path'] for i in train_idx]
    train_frames = [int(df.iloc[i]['num_frames']) for i in train_idx]
    slab = np.empty((sum(train_frames), DIMS), dtype=np.float32)
    offsets = np.zeros(len(train_idx) + 1, dtype=np.int64)
    for k in range(len(train_idx)):
        offsets[k + 1] = offsets[k] + train_frames[k]
    arrs = load_weighted(train_paths, w, n_workers)
    train_ok = np.ones(len(train_idx), dtype=bool)
    for k, a in enumerate(arrs):
        if a is None or a.shape[0] != train_frames[k]:
            train_ok[k] = False
            continue
        slab[offsets[k]:offsets[k + 1]] = a
    del arrs

    torch.manual_seed(seed)
    np.random.seed(seed)
    gmm = TorchGMMv3(n_components=K, dim=DIMS, n_iter=EM_ITER, device=device,
                     var_floor=VAR_FLOOR, chunk_size=CHUNK_SIZE,
                     init_method=INIT_METHOD, temperature=TEMPERATURE, seed=seed)
    gmm.fit(slab, verbose=False)

    n = len(df)
    soft_counts = np.zeros((n, K), dtype=np.float32)
    for k, i in enumerate(train_idx):
        if not train_ok[k]:
            continue
        soft_counts[i] = gmm.predict_proba(slab[offsets[k]:offsets[k + 1]]).sum(axis=0)
    del slab
    torch.cuda.empty_cache()

    test_paths = [df.iloc[i]['npy_path'] for i in test_idx]
    arrs = load_weighted(test_paths, w, n_workers)
    for k, i in enumerate(test_idx):
        if arrs[k] is None:
            continue
        soft_counts[i] = gmm.predict_proba(arrs[k]).sum(axis=0)
    del gmm, arrs
    torch.cuda.empty_cache()
    print(f'    {arm["name"]} seed {seed}: fit+encode in {(time.time()-t0)/60:.1f} min')
    return soft_counts


def evaluate(soft_counts, df, seed):
    from sklearn.linear_model import LogisticRegression
    train_idx = np.where((df['split'] == 'train').values)[0]
    test_idx = np.where((df['split'] == 'test').values)[0]
    X = tfidf_transform(soft_counts, train_idx)
    y = df['emotion'].values
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                             random_state=seed, n_jobs=-1)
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


def main():
    t00 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HIST_DIR.mkdir(parents=True, exist_ok=True)

    stats_path = OUT_DIR / 'utterance_stats_train.npz'
    if not stats_path.exists() and (DRIVE_BACKUP / 'utterance_stats_train.npz').exists():
        print('copying utterance_stats_train.npz from Drive backup...')
        shutil.copy(DRIVE_BACKUP / 'utterance_stats_train.npz', stats_path)
    index_path = OUT_DIR / 'utterance_index.pkl'
    if not index_path.exists() and (DRIVE_BACKUP / 'utterance_index.pkl').exists():
        print('copying utterance_index.pkl from Drive backup...')
        shutil.copy(DRIVE_BACKUP / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    import os
    n_workers = min(os.cpu_count() or 2, 8)

    # cache: skip (arm, seed) already computed — checkpointed by histogram file
    all_res = {}
    for arm in ARMS:
        for seed in SEEDS:
            tag = f'{arm["name"]}_s{seed}'
            hp = HIST_DIR / f'{tag}.npy'
            if hp.exists():
                print(f'  cached: {tag}')
                soft_counts = np.load(hp)
            else:
                print(f'  running: {tag}')
                soft_counts = fit_encode_arm_seed(arm, seed, df, stats_path,
                                                  n_workers, device)
                np.save(hp, soft_counts)
            all_res[tag] = evaluate(soft_counts, df, seed)
            r = all_res[tag]
            print(f'    WA {r["WA"]:.2f} | UA {r["UA"]:.2f} | hap {r["recalls"].get("hap", 0):.0f} '
                  f'exc {r["recalls"].get("exc", 0):.0f}')

    # ── paired analysis ────────────────────────────────────────────────
    print(f"\n{'='*70}\nPAIRED MULTI-SEED ANALYSIS\n{'='*70}")
    print(f"{'seed':>6} | {'A0 WA':>7} {'A3 WA':>7} {'dWA':>6} | {'A0 UA':>7} {'A3 UA':>7} {'dUA':>6} | "
          f"{'A0 hap':>6} {'A3 hap':>6} {'dhap':>5}")
    dwa, dua, dhap = [], [], []
    for seed in SEEDS:
        r0 = all_res[f'A0_control_s{seed}']
        r3 = all_res[f'A3_utt_a2.0_s{seed}']
        dw = r3['WA'] - r0['WA']
        du = r3['UA'] - r0['UA']
        dh = r3['recalls'].get('hap', 0) - r0['recalls'].get('hap', 0)
        dwa.append(dw); dua.append(du); dhap.append(dh)
        print(f"{seed:>6} | {r0['WA']:>6.2f} {r3['WA']:>6.2f} {dw:+5.2f} | "
              f"{r0['UA']:>6.2f} {r3['UA']:>6.2f} {du:+5.2f} | "
              f"{r0['recalls'].get('hap', 0):>5.0f} {r3['recalls'].get('hap', 0):>5.0f} {dh:+4.0f}")

    print(f"\nmean paired deltas: dWA {np.mean(dwa):+.2f} | dUA {np.mean(dua):+.2f} | dhap {np.mean(dhap):+.1f}")
    print(f"seed noise floor (std across seeds, A0 WA): "
          f"{np.std([all_res[f'A0_control_s{s}']['WA'] for s in SEEDS]):.2f}")
    cons = sum(1 for x in dhap if x > 0)
    print(f"\nVERDICT (pre-registered):")
    if cons >= 2 and np.mean(dua) > 0:
        print(f"  hap delta positive in {cons}/3 seeds with mean dUA {np.mean(dua):+.2f}")
        print("  -> reweighting effect is REAL: extend alpha sweep upward (try 3.0/4.0)")
    elif cons <= 1:
        print(f"  hap delta positive in only {cons}/3 seeds")
        print("  -> measured NULL: alpha=2.0 reweighting differences were seed noise")
        print("  -> geometry reweighting at these strengths does not move the needle;")
        print("     the bottleneck is elsewhere (aggregation, not geometry)")
    else:
        print(f"  ambiguous: {cons}/3 seeds positive — consider 2 more seeds before deciding")

    # backup histograms + this analysis
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h21_reweight')
            dst.mkdir(parents=True, exist_ok=True)
            hdst = dst / 'hists'
            hdst.mkdir(exist_ok=True)
            for f in HIST_DIR.glob('*.npy'):
                shutil.copy(f, hdst / f.name)
            with open(dst / 'seed_analysis.pkl', 'wb') as f:
                pickle.dump({'seeds': SEEDS, 'results': all_res,
                             'deltas': {'dWA': dwa, 'dUA': dua, 'dhap': dhap}}, f)
            print(f'\nbacked up to Drive: {dst} (histograms reusable without refitting)')
    except Exception as e:
        print(f'Drive backup failed: {e}')

    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
