"""
cluster_theater_profile.py — the theater map: what does each cluster encode?
============================================================================
All geometry-level levers are now closed (absorbed / weak / harmful /
impenetrable / self-mutilating — see registry Dec 19). The aggregation
level is the remaining frontier: not how distances are measured, but how
cluster occupancy is counted and weighted.

This script profiles every one of the 4096 clusters on TRAIN utterances:
  per-cluster emotion-specificity: utterance-level ANOVA F of occupancy
     rates across the 6 emotions (no frame pseudo-replication)
  per-cluster speaker-specificity: same across the 8 speakers
  usage mass: what fraction of all frames lands in each cluster

Outputs — the theater map:
  quadrant census: emotion-pure & speaker-neutral clusters (the SEATS
     worth reserving) vs speaker-captured vs neutral vs shared
  capacity measure: fraction of total occupancy mass in emotion-specific
     clusters — the key number for theater design (H8)
  top-20 emotion clusters with their per-emotion occupancy signatures
  figure: emotion-F vs speaker-F scatter colored by mass (300dpi)

Uses cached control histograms (no refitting, CPU-only, ~2 min).
"""

import pickle
import shutil
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path('/content/h20_outputs')
JDIR = OUT_DIR / 'journal'
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
K = 4096

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 300, 'savefig.dpi': 300, 'font.size': 9})


def anova_F_per_column(R, labels):
    """One-way ANOVA F for each column of R [U, K] across label groups.
    Utterance-level — no pseudo-replication. Returns [K] F values."""
    groups = sorted(set(labels.tolist()))
    F = np.zeros(R.shape[1])
    grand = R.mean(axis=0)
    ssb = np.zeros(R.shape[1])
    ssw = np.zeros(R.shape[1])
    N = R.shape[0]
    E = len(groups)
    for g in groups:
        sel = labels == g
        Rg = R[sel]
        ng = Rg.shape[0]
        mg = Rg.mean(axis=0)
        ssb += ng * (mg - grand) ** 2
        ssw += ((Rg - mg[None, :]) ** 2).sum(axis=0)
    F = (ssb / (E - 1)) / np.maximum(ssw / max(N - E, 1), 1e-30)
    return F


def main():
    t0 = time.time()
    # inputs: control histograms (local or Drive backup) + index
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

    hpath = None
    for cand in (Path('/content/h21_train_metric/hists_control_v3.npy'),
                 Path('/content/drive/MyDrive/h21_train_metric/hists_control_v3.npy')):
        if cand.exists():
            hpath = cand
            break
    if hpath is None:
        print('control histograms not found — run metric_train_experiment.py first')
        return
    print(f'loading histograms: {hpath}')
    counts = np.load(hpath).astype(np.float64)

    train_mask = (df['split'] == 'train').values
    train_idx = np.where(train_mask)[0]
    emo = df['emotion'].values[train_idx]
    spk = df['speaker_id'].values[train_idx]
    C = counts[train_idx]                                   # [Utr, K]
    rates = C / np.maximum(C.sum(axis=1, keepdims=True), 1e-9)   # occupancy fractions per utterance

    print(f'train utterances: {len(train_idx)} | computing per-cluster specificity...')
    F_emo = anova_F_per_column(rates, emo)
    F_spk = anova_F_per_column(rates, spk)
    mass = C.sum(axis=0)
    mass_frac = mass / mass.sum()

    # ── theater census ─────────────────────────────────────────────────
    def pct(a, q):
        return float(np.quantile(a, q))
    emo_hi = pct(F_emo, 0.90)     # top-10% thresholds as operational cutoffs
    spk_hi = pct(F_spk, 0.90)
    quadrants = {
        'seats (emo-hi, spk-low)':      (F_emo >= emo_hi) & (F_spk < spk_hi),
        'shared (emo-hi, spk-hi)':      (F_emo >= emo_hi) & (F_spk >= spk_hi),
        'speaker-captured (spk-hi only)': (F_emo < emo_hi) & (F_spk >= spk_hi),
        'neutral (neither)':            (F_emo < emo_hi) & (F_spk < spk_hi),
    }
    print(f"\n{'='*70}\nTHEATER CENSUS (4096 clusters, top-10% thresholds)\n{'='*70}")
    for name, mask in quadrants.items():
        nm = int(mask.sum())
        mf = float(mass_frac[mask].sum() * 100)
        print(f'  {name:>35}: {nm:>4} clusters | occupancy mass {mf:.1f}%')

    cap_seats = float(mass_frac[quadrants['seats (emo-hi, spk-low)']].sum() * 100)
    print(f"\n  THEATER CAPACITY: {cap_seats:.1f}% of all frame mass lands in")
    print(f'  emotion-specific speaker-neutral clusters.')
    print('  reading: if capacity is small (<10%), most frames are counted in')
    print('  uninformative seats — reallocating WEIGHT (not seats) is the lever.')

    # correlation: does speaker-specificity come with emotion-specificity?
    from scipy.stats import spearmanr
    rho = float(spearmanr(F_emo, F_spk)[0])
    print(f'\n  Spearman(emo-F, spk-F) across clusters: {rho:.3f}')
    print('  (positive = emotion info concentrated in speaker-captured clusters:')
    print('   the entanglement persists at aggregate level too)')

    # ── top emotion clusters: signatures ───────────────────────────────
    order = np.argsort(F_emo)[::-1][:20]
    print(f"\n  top-20 emotion-specific clusters (F_emo | F_spk | mass% | dominant emotion)")
    rows = []
    emo_rates = {e: rates[emo == e].mean(axis=0) for e in EMOTIONS6}
    for k in order:
        prof = np.array([emo_rates[e][k] for e in EMOTIONS6])
        dom = EMOTIONS6[int(prof.argmax())]
        rows.append({'cluster': int(k), 'F_emo': float(F_emo[k]), 'F_spk': float(F_spk[k]),
                     'mass': float(mass_frac[k]), 'dominant': dom,
                     'profile': {e: float(emo_rates[e][k]) for e in EMOTIONS6}})
        print(f"    c{k:>4}: F {F_emo[k]:6.1f} | spkF {F_spk[k]:6.1f} | "
              f"{mass_frac[k]*100:4.2f}% | {dom} | "
              + ' '.join(f'{e}:{prof[i]/prof.max():.1f}' for i, e in enumerate(EMOTIONS6)))
    print('  (emotion columns normalized to max=1 per cluster: the occupancy signature)')

    # ── figure ─────────────────────────────────────────────────────────
    JDIR.mkdir(parents=True, exist_ok=True)
    FIGD = JDIR / 'figures'
    FIGD.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    scat = ax.scatter(F_spk, F_emo, s=3 + 400 * mass_frac / mass_frac.max(),
                      c=np.log10(mass_frac + 1e-9), cmap='viridis', alpha=0.6)
    ax.axvline(spk_hi, color='red', ls=':', lw=0.8)
    ax.axhline(emo_hi, color='blue', ls=':', lw=0.8)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('speaker-specificity F (utterance-level)')
    ax.set_ylabel('emotion-specificity F (utterance-level)')
    ax.set_title('the theater map: what each of the 4096 clusters encodes')
    fig.colorbar(scat, label='log10 occupancy mass', shrink=0.7)
    for ext in ('png', 'pdf'):
        fig.savefig(FIGD / f'theater_map.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('  figure: theater_map.png')

    out = {'F_emo': F_emo, 'F_spk': F_spk, 'mass_frac': mass_frac,
           'quadrants': {k: v.tolist() for k, v in quadrants.items()},
           'capacity_pct': cap_seats, 'top20': rows, 'spearman_emo_spk': rho}
    with open(JDIR / 'theater_profile.pkl', 'wb') as f:
        pickle.dump(out, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h20_outputs/journal')
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(JDIR / 'theater_profile.pkl', dst / 'theater_profile.pkl')
            shutil.copy(FIGD / 'theater_map.png', dst / 'theater_map.png')
            print('backed up to Drive')
    except Exception as e:
        print(f'Drive backup failed: {e}')
    print(f'\nruntime: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
