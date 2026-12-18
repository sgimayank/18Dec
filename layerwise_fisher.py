"""
layerwise_fisher.py — cross-layer Fisher analysis (CPU-only, parallel)
======================================================================
THE question: WavLM layer 18 beats layers 6/12/24 in every downstream
accuracy test — but WHY? This script computes the Fisher emotion spectrum
independently per layer and compares how much emotion signal each layer's
geometry exposes, and how concentrated/diffuse it is.

What it does:
  1. For layers 6, 12, 24 (18 already done): downloads zips from Drive if
     missing, extracts (same layout as layer18), computes per-utterance
     sufficient statistics with the same parallel worker design as
     fisher_analysis.py — BUT only full-utterance sums are needed, so this
     is light and fast on CPU.
  2. Fisher spectrum + eta2 + permutation-light summary per layer.
  3. Cross-layer comparison: cumulative eta2 curves, total emotion mass,
     top-dim overlap between layers, per-layer speaker consistency.
  4. Saves layerwise_results.pkl + figures + CSV table + Drive backup.

Runtime estimate on 8 vCPU: downloads ~25-40 min (network-bound, ~24 GB),
extraction ~10 min, stats passes ~2-4 min per layer. One hour total worst
case. Everything checkpoints per layer.

NOTE: only TRAIN sessions feed the Fisher numbers (leakage hygiene), same
as the L18 analysis.
"""

import os
import pickle
import shutil
import time
import zipfile
from pathlib import Path
from multiprocessing import Pool

import numpy as np

SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
TRAIN_SESSIONS = {'Session1', 'Session2', 'Session3', 'Session4'}
LAYERS_NEW = [6, 12, 24]       # 18 already analyzed
DIMS = 1024
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
OUT_DIR = Path('/content/h20_outputs')
JDIR = OUT_DIR / 'journal'
DRIVE_EMB = Path('/content/drive/MyDrive/wavlmLarge_results/multi_layer_embeddings')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 300, 'savefig.dpi': 300, 'font.size': 9})


# ══════════════════════════════════════════════════════════════════════════
#  download / extract (same pattern as setup_data.py)
# ══════════════════════════════════════════════════════════════════════════

def ensure_layer(layer):
    base = Path(f'/content/extracted_features_layer{layer}')
    emb = base / 'utterancewise'
    if emb.exists() and any(emb.rglob('*.npy')):
        n = len(list(emb.rglob('*.npy')))
        print(f'  layer {layer}: already present ({n} files)')
        return emb
    drive_dir = DRIVE_EMB / f'layer{layer}'
    if not drive_dir.exists():
        print(f'  layer {layer}: NOT FOUND at {drive_dir} — skipping this layer')
        return None
    emb.mkdir(parents=True, exist_ok=True)
    for session in SESSIONS:
        sd = emb / session
        if sd.exists() and any(sd.rglob('*.npy')):
            continue
        zsrc = drive_dir / f'layer{layer}_{session}.zip'
        if not zsrc.exists():
            print(f'  layer {layer} {session}: zip missing — skipping')
            continue
        print(f'  layer {layer} {session}: copying {zsrc.stat().st_size/1e9:.2f} GB + extracting...')
        zdst = Path(f'/content/_l{layer}_{session}.zip')
        shutil.copy(zsrc, zdst)
        with zipfile.ZipFile(zdst) as zf:
            zf.extractall(base)
        zdst.unlink()
    n = len(list(emb.rglob('*.npy'))) if emb.exists() else 0
    print(f'  layer {layer}: ready ({n} files)')
    return emb if n else None


# ══════════════════════════════════════════════════════════════════════════
#  parallel stats pass — reuse utterance identity/order from the L18 index
# ══════════════════════════════════════════════════════════════════════════

def _work(args):
    path, utt_id = args
    try:
        x = np.load(path)
        if x.ndim != 2 or x.shape[1] != DIMS:
            return utt_id, None
        xf = x.astype(np.float64)
        return utt_id, (xf.shape[0], xf.sum(axis=0), (xf * xf).sum(axis=0))
    except Exception:
        return utt_id, None


def layer_paths(emb_base, df):
    """Map utterance_id -> path inside this layer's tree, using the L18
    index for ordering/identity. Directory layouts are parallel across layers."""
    lookup = {}
    for f in emb_base.rglob('*.npy'):
        lookup[f.stem] = str(f)
    items, missing = [], 0
    for uid in df['utterance_id']:
        p = lookup.get(uid)
        if p is None:
            missing += 1
        else:
            items.append((p, uid))
    return items, missing


def collect_stats_layer(layer, emb_base, df, n_workers):
    t0 = time.time()
    items, missing = layer_paths(emb_base, df)
    print(f'  layer {layer}: {len(items)} utterances mapped (missing: {missing})')
    recs = {}
    done = 0
    with Pool(processes=n_workers) as pool:
        for utt_id, res in pool.imap_unordered(_work, items, chunksize=32):
            if res is not None:
                recs[utt_id] = res
            done += 1
            if done % 2000 == 0:
                print(f'    ...{done}/{len(items)} ({(time.time()-t0)/60:.1f} min)')
    print(f'  layer {layer}: stats pass in {(time.time()-t0)/60:.1f} min '
          f'({len(recs)} utterances)')
    return recs


# ══════════════════════════════════════════════════════════════════════════
#  Fisher from utterance records (same math as fisher_analysis)
# ══════════════════════════════════════════════════════════════════════════

def fisher_from_recs(recs, df):
    emo_map = dict(zip(df['utterance_id'], df['emotion']))
    split_map = dict(zip(df['utterance_id'], df['split']))
    spk_map = dict(zip(df['utterance_id'], df['speaker_id']))
    cells = {}
    spk_cells = {}
    for uid, (T, s1, s2) in recs.items():
        if split_map.get(uid) != 'train':
            continue
        e = emo_map.get(uid)
        sp = spk_map.get(uid)
        if e is None:
            continue
        if e not in cells:
            cells[e] = [0, np.zeros(DIMS), np.zeros(DIMS)]
        c = cells[e]
        c[0] += T; c[1] += s1; c[2] += s2
        key = (sp, e)
        if key not in spk_cells:
            spk_cells[key] = [0, np.zeros(DIMS), np.zeros(DIMS)]
        sc = spk_cells[key]
        sc[0] += T; sc[1] += s1; sc[2] += s2

    def fisher(cells):
        emos = sorted(cells.keys())
        E = len(emos)
        if E < 2:
            return None, None
        N = sum(cells[e][0] for e in emos)
        means, ns, ssw = [], [], np.zeros(DIMS)
        for e in emos:
            n, s1, s2 = cells[e]
            means.append(s1 / n); ns.append(n)
            ssw += s2 - (s1 * s1) / n
        means = np.array(means); ns = np.array(ns)
        grand = (means * ns[:, None]).sum(axis=0) / ns.sum()
        ssb = (ns[:, None] * (means - grand[None, :]) ** 2).sum(axis=0)
        F = (ssb / (E - 1)) / np.maximum(ssw / (N - E), 1e-12)
        eta2 = ssb / np.maximum(ssb + ssw, 1e-30)
        return F, eta2

    F, eta2 = fisher(cells)

    # per-speaker spectra for consistency
    spk_spectra = {}
    for sp in sorted({k[0] for k in spk_cells}):
        sub = {e: spk_cells[(sp, e)] for (sp2, e) in spk_cells if sp2 == sp}
        sub = {e: v for e, v in sub.items() if v[0] >= 200}
        Fs, _ = fisher(sub)
        if Fs is not None:
            spk_spectra[sp] = Fs
    return F, eta2, spk_spectra


def main():
    t00 = time.time()
    JDIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(os.cpu_count() or 2, 8)
    print(f'layerwise Fisher — {n_workers} workers')

    # ── self-sufficiency on a fresh instance: mount Drive, restore inputs
    #    from the backup (utterance_index.pkl / fisher_results.pkl live in
    #    My Drive/h20_outputs/ after any completed fisher_analysis run)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception as e:
        print(f'WARNING: Drive mount attempt raised: {e}')
        print('  (if running via !python, mount Drive in a separate notebook cell first:')
        print('   from google.colab import drive; drive.mount("/content/drive"))')
    if not Path('/content/drive/MyDrive').exists():
        print('WARNING: /content/drive/MyDrive not visible — Drive is NOT mounted.')
        print('  mount it in a notebook cell first, then rerun this script.')
    backup = Path('/content/drive/MyDrive/h20_outputs')
    for needed in ('utterance_index.pkl', 'fisher_results.pkl'):
        dst = OUT_DIR / needed
        if not dst.exists():
            src = backup / needed
            if src.exists():
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                print(f'restoring {needed} from Drive backup...')
                shutil.copy(src, dst)
            else:
                print('DIAGNOSTICS:')
                print(f'  /content/drive exists: {Path("/content/drive").exists()}')
                print(f'  MyDrive exists: {Path("/content/drive/MyDrive").exists()}')
                print(f'  backup folder exists: {backup.exists()}')
                if backup.exists():
                    print(f'  backup contents: {[p.name for p in backup.iterdir()][:20]}')
                raise RuntimeError(
                    f'{needed} missing locally AND in Drive backup — '
                    f'run setup_data.py + build_index.py + fisher_analysis.py first')
    with open(OUT_DIR / 'utterance_index.pkl', 'rb') as f:
        df = pickle.load(f)

    # checkpoint cache
    cache_path = JDIR / 'layerwise_results.pkl'
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            results = pickle.load(f)
        print(f'resuming — layers already done: {sorted(results.keys())}')
    else:
        results = {}

    # seed with existing L18 numbers
    if 18 not in results:
        with open(OUT_DIR / 'fisher_results.pkl', 'rb') as f:
            R18 = pickle.load(f)
        det = R18['train']['global_details']
        N, E = det['N'], det['E']
        ssb = det['between_var'] * (E - 1)
        ssw = det['within_var'] * (N - E)
        eta2_18 = ssb / (ssb + ssw)
        results[18] = {'F': R18['train']['global_F'], 'eta2': eta2_18,
                       'source': 'reused fisher_results.pkl'}

    for layer in LAYERS_NEW:
        if layer in results:
            continue
        emb = ensure_layer(layer)
        if emb is None:
            continue
        recs = collect_stats_layer(layer, emb, df, n_workers)
        F, eta2, spk_spectra = fisher_from_recs(recs, df)
        # speaker consistency summary
        import itertools
        from scipy.stats import spearmanr
        sps = sorted(spk_spectra)
        rhos = []
        for a, b in itertools.combinations(sps, 2):
            rhos.append(float(spearmanr(spk_spectra[a], spk_spectra[b])[0]))
        results[layer] = {'F': F, 'eta2': eta2, 'spk_spectra': spk_spectra,
                          'mean_spk_consistency': float(np.mean(rhos)) if rhos else None}
        with open(cache_path, 'wb') as f:
            pickle.dump(results, f)
        print(f'  layer {layer}: F max {F.max():.0f} | eta2 max {eta2.max():.4f} | '
          f'cached')

        # free disk aggressively — keep only what is needed
        # (leave files in place; instance disk is large)

    # ── comparison outputs ─────────────────────────────────────────────
    done_layers = sorted(results.keys())
    print(f'\nlayers complete: {done_layers}')

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    summary_rows = []
    for L in done_layers:
        eta2 = results[L]['eta2']
        order = np.argsort(eta2)[::-1]
        cum = np.cumsum(eta2[order]) / eta2.sum()
        ax.plot(np.arange(1, DIMS + 1), cum, lw=1.2, label=f'layer {L}')
        total_mass = float(eta2.sum())
        k50 = int(np.searchsorted(cum, 0.5) + 1)
        k80 = int(np.searchsorted(cum, 0.8) + 1)
        summary_rows.append({
            'layer': L, 'F_max': float(results[L]['F'].max()),
            'eta2_max': float(eta2.max()), 'eta2_total': total_mass,
            'dims_for_50pct': k50, 'dims_for_80pct': k80,
            'mean_spk_consistency': results[L].get('mean_spk_consistency')})
    ax.set_xlabel('dimensions (ranked by eta²)')
    ax.set_ylabel('cumulative share of emotion variance')
    ax.set_title('emotion concentration per WavLM layer')
    ax.legend(frameon=False)
    FIGD = JDIR / 'figures'
    FIGD.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIGD / f'layerwise_eta2_cumulative.{ext}', bbox_inches='tight')
    plt.close(fig)

    import csv
    TABD = JDIR / 'tables'
    TABD.mkdir(parents=True, exist_ok=True)
    with open(TABD / 'layerwise_summary.csv', 'w', newline='') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(['layer', 'F_max', 'eta2_max', 'eta2_total',
                       'dims_for_50pct', 'dims_for_80pct', 'mean_spk_consistency'])
        for r in summary_rows:
            wcsv.writerow([r['layer'], f"{r['F_max']:.0f}", f"{r['eta2_max']:.4f}",
                           f"{r['eta2_total']:.3f}", r['dims_for_50pct'],
                           r['dims_for_80pct'],
                           f"{r['mean_spk_consistency']:.3f}" if r['mean_spk_consistency'] is not None else ''])

    print('\nLAYER COMPARISON TABLE:')
    for r in summary_rows:
        msc = f"{r['mean_spk_consistency']:.3f}" if r['mean_spk_consistency'] is not None else 'n/a'
        print(f"  L{r['layer']:>2}: eta2_total {r['eta2_total']:.3f} | "
              f"eta2_max {r['eta2_max']:.4f} | dims80 {r['dims_for_80pct']} | spk-cons {msc}")
    print('\n(reading: higher eta2_total = more emotion signal exposed in this layer;')
    print(' smaller dims_for_80pct = more concentrated/accessible emotion geometry)')

    # top-dim overlap between layers — same emotion dimensions or different?
    if len(done_layers) >= 2:
        print('\ntop-100 dim overlap between layers:')
        import itertools
        tops = {L: set(np.argsort(results[L]['eta2'])[::-1][:100].tolist()) for L in done_layers}
        for a, b in itertools.combinations(done_layers, 2):
            print(f'  L{a} ∩ L{b}: {len(tops[a] & tops[b])}/100')

    with open(cache_path, 'wb') as f:
        pickle.dump(results, f)
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h20_outputs/journal')
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(cache_path, dst / cache_path.name)
            shutil.copy(FIGD / 'layerwise_eta2_cumulative.png', dst / 'layerwise_eta2_cumulative.png')
            shutil.copy(TABD / 'layerwise_summary.csv', dst / 'layerwise_summary.csv')
            print(f'backed up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')

    print(f'\nlayerwise analysis complete in {(time.time()-t00)/60:.1f} min')


if __name__ == '__main__':
    main()
