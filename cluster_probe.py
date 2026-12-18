"""
cluster_probe.py — what do the clusters organize around, per layer?
===================================================================
H22 showed accuracy and raw emotion visibility ANTI-correlate across
depth. Two mechanisms compatible with that:
  M2 nuisance-crowding: low-layer clusters organize around speaker/
      channel/noise, drowning emotion; L18 wins by what it strips out
  M1 geometry-mediation: L18 tiles acoustic space into units whose
      occupancy emotion can modulate, regardless of visibility
This probe measures, per layer, using the histograms already produced
by layerwise_accuracy.py (no refitting, CPU-only):
  1. speaker probe: LR predicts speaker (8-class) from train histograms
     — high accuracy = clusters organize around speaker identity
  2. emotion probe: same for emotion (6-class) — reference level
  3. cluster usage statistics: dead fraction, effective number of
     clusters, occupancy concentration — the tiling-quality measure

Method note: speaker and emotion base rates covary in IEMOCAP, so the
probes are not fully independent — read the DEPTH PROFILES, not the
absolute numbers. Prediction under M2: speaker-probe accuracy high in
low layers, collapsing toward L18; emotion-probe accuracy peaks at L18.

Runtime ~10-20 min CPU (LR fits on 5810x4096).
"""

import pickle
import shutil
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path('/content/h20_outputs')
DRIVE_H22 = Path('/content/drive/MyDrive/h22_layerwise')
LOCAL_H22 = Path('/content/h22_layerwise')
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
LAYERS = [6, 12, 18, 24]


def load_inputs():
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass
    index_path = OUT_DIR / 'utterance_index.pkl'
    backup = Path('/content/drive/MyDrive/h20_outputs')
    if not index_path.exists() and (backup / 'utterance_index.pkl').exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(backup / 'utterance_index.pkl', index_path)
    with open(index_path, 'rb') as f:
        df = pickle.load(f)

    hists = {}
    for L in LAYERS:
        for srcdir in (LOCAL_H22, DRIVE_H22):
            p = srcdir / f'hists_layer{L}.npy'
            if p.exists():
                hists[L] = np.load(p)
                break
    return df, hists


def probe(X, labels, train_idx, seed=0):
    """Single stratified split within train; LR probe accuracy on val."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    y = labels[train_idx]
    tr, va = train_test_split(np.arange(len(y)), test_size=0.2,
                              random_state=seed, stratify=y)
    Xtr = X[train_idx][tr]
    Xva = X[train_idx][va]
    clf = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
    clf.fit(Xtr, y[tr])
    return float((clf.predict(Xva) == y[va]).mean() * 100)


def main():
    t00 = time.time()
    df, hists = load_inputs()
    print(f'layers with cached histograms: {sorted(hists.keys())}')
    if not hists:
        print('no histograms found — run layerwise_accuracy.py first')
        return

    train_mask = (df['split'] == 'train').values
    train_idx = np.where(train_mask)[0]
    emo = df['emotion'].values
    spk = df['speaker_id'].values

    from reweight_experiment import tfidf_transform

    rows = []
    for L in sorted(hists):
        print(f'\nlayer {L}:')
        counts = hists[L].astype(np.float64)
        X = tfidf_transform(counts.astype(np.float32), train_idx)

        # usage statistics on raw train counts
        usage = counts[train_idx].sum(axis=0)          # per-cluster total mass
        K = usage.shape[0]
        total = usage.sum()
        frac = usage / max(total, 1e-9)
        dead = int((usage < 1.0).sum())                # clusters with <1 frame-mass total
        nz = frac[frac > 0]
        entropy = float(-(nz * np.log(nz)).sum())
        effK = float(np.exp(entropy))                  # effective number of clusters
        top1share = float(np.sort(frac)[::-1][:K // 100].sum())  # mass of top 1% clusters
        print(f'  usage: dead {dead}/{K} | effective K {effK:.0f} | '
              f'top-1%-cluster mass share {top1share*100:.1f}%')

        spk_acc = probe(X, spk, train_idx)
        print(f'  speaker probe (8-class, chance 12.5%): {spk_acc:.1f}%')
        emo_acc = probe(X, emo, train_idx)
        print(f'  emotion probe (6-class, chance ~17-20%): {emo_acc:.1f}%')
        rows.append({'layer': L, 'speaker_probe': spk_acc, 'emotion_probe': emo_acc,
                     'dead': dead, 'effK': effK, 'top1share': top1share})

    print(f"\n{'='*76}\nCLUSTER ORGANIZATION PER LAYER\n{'='*76}")
    print(f"{'layer':>6} {'spkProbe':>9} {'emoProbe':>9} {'dead/4096':>10} {'effK':>7} {'top1%mass':>9}   (WA ref)")
    waref = {6: 50.22, 12: 53.23, 18: 56.32, 24: 52.56}
    for r in rows:
        print(f"L{r['layer']:>4} {r['speaker_probe']:>8.1f}% {r['emotion_probe']:>8.1f}% "
              f"{r['dead']:>10} {r['effK']:>7.0f} {r['top1share']*100:>8.1f}%   {waref.get(r['layer'], 0):.2f}")
    print('\nreading (depth profiles, not absolute numbers):')
    print('  speaker-probe accuracy HIGH in low layers and COLLAPSING toward L18')
    print('    => M2 confirmed: low-layer clusters organize around nuisance;')
    print('       L18 wins by subtraction')
    print('  emotion-probe accuracy peaking at L18 with similar speaker profiles')
    print('    => M1-ish geometry story instead')
    print('  effK/dead tell whether layers tile the space comparably at all')

    out = Path('/content/h20_outputs/journal')
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'cluster_probe.pkl', 'wb') as f:
        pickle.dump(rows, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            shutil.copy(out / 'cluster_probe.pkl',
                        Path('/content/drive/MyDrive/h20_outputs/journal/cluster_probe.pkl'))
    except Exception:
        pass
    print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
