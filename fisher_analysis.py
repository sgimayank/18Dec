"""
fisher_analysis.py — H20: parallel Fisher dimension analysis
============================================================
Requires: build_index.py already ran (utterance_index.pkl present).

WHAT IT COMPUTES (per dimension d of the 1024):
    F_d = between-emotion variance / within-emotion variance
        = [SSB/(E-1)] / [SSW/(N-E)]        (one-way ANOVA F-ratio)

Hypothesis (H20): dimensions that are stable WITHIN an emotion but shift
BETWEEN emotions carry the emotional signal — regardless of their total
variance. Phonetic dimensions inflate the denominator (phonemes occur inside
every emotion) and are automatically downweighted.

ANALYSIS SLICES (all computed in one parallel pass):
  global      — pooled over all train frames            [primary result]
  speakerwise — Fisher within each speaker separately   [speaker-independence
                                                         of the dimensions]
  groupwise   — Fisher within each duration group        [duration-dependence]
  chunkwise   — Fisher per temporal chunk (first/middle/last third of every
                utterance)                               [position-dependence]
  bandwise    — groups merged into ~8 duration bands     [stabler version of
                                                          groupwise]
  test        — same global computation on Session 5, CLEARLY LABELED
                (leakage hygiene: never use test spectra to choose anything)

PARALLELISM: work unit = one duration group (6-14 utterances of similar
duration, so every task costs roughly the same — balanced load). Workers
accumulate sufficient statistics (n, sum, sum-of-squares per 1024 dims) and
return compact partials; the master reduces them. Exact — no approximation:
sums of squares merge additively.

LEAKAGE DISCIPLINE: all primary outputs use train sessions 1-4 ONLY.
"""

import os
import pickle
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np

OUT_DIR   = Path('/content/h20_outputs')
DIMS      = 1024
N_CHUNKS  = 3            # temporal chunks per utterance: first/middle/last third
MIN_CELL_FRAMES = 200    # an emotion cell needs at least this many frames
                         # to enter a Fisher computation (guard against noise)
N_BANDS   = 8            # duration bands for the aggregated bandwise view


# ══════════════════════════════════════════════════════════════════════════
#  WORKER — processes one group of utterances, returns partial accumulators
# ══════════════════════════════════════════════════════════════════════════

def _acc_add(store, key, arr_sum, arr_sumsq, n):
    if key not in store:
        store[key] = [0, np.zeros(DIMS), np.zeros(DIMS)]
    a = store[key]
    a[0] += n
    a[1] += arr_sum
    a[2] += arr_sumsq


def process_group(task):
    """task = (group_id, [(npy_path, emotion, speaker_id), ...])
    Returns (group_id, partials) where partials maps accumulator keys to
    [n_frames, sum[1024], sumsq[1024]]."""
    group_id, items = task
    partials = {}
    for npy_path, emotion, speaker in items:
        try:
            x = np.load(npy_path)                      # [T, 1024] float32
        except Exception:
            continue
        if x.ndim != 2 or x.shape[1] != DIMS or x.shape[0] < 3:
            continue
        x = x.astype(np.float64)

        # full-utterance stats
        s1 = x.sum(axis=0)
        s2 = (x * x).sum(axis=0)
        T = x.shape[0]
        _acc_add(partials, ('global', emotion), s1, s2, T)
        _acc_add(partials, ('spk', speaker, emotion), s1, s2, T)
        _acc_add(partials, ('grp', group_id, emotion), s1, s2, T)

        # temporal-chunk stats (first/middle/last third)
        chunks = np.array_split(x, N_CHUNKS, axis=0)
        for ci, ch in enumerate(chunks):
            if ch.shape[0] == 0:
                continue
            c1 = ch.sum(axis=0)
            c2 = (ch * ch).sum(axis=0)
            _acc_add(partials, ('chk', ci, emotion), c1, c2, ch.shape[0])

    return group_id, partials


def merge_partials(master, partials):
    for key, (n, s1, s2) in partials.items():
        _acc_add(master, key, s1, s2, n)


# ══════════════════════════════════════════════════════════════════════════
#  FISHER MATH — from merged emotion cells
# ══════════════════════════════════════════════════════════════════════════

def fisher_from_cells(emotion_cells):
    """emotion_cells: dict emotion -> [n, s1, s2].
    Returns (F[1024], details) or None if not estimable."""
    emos = sorted(emotion_cells.keys())
    E = len(emos)
    if E < 2:
        return None
    N = sum(emotion_cells[e][0] for e in emos)
    if N <= E:
        return None

    means, ns = [], []
    ssw = np.zeros(DIMS)
    for e in emos:
        n, s1, s2 = emotion_cells[e]
        means.append(s1 / n)
        ns.append(n)
        ssw += s2 - (s1 * s1) / n        # within-emotion sum of squares
    means = np.array(means)              # [E, 1024]
    ns = np.array(ns, dtype=np.float64)

    grand = (means * ns[:, None]).sum(axis=0) / ns.sum()
    ssb = (ns[:, None] * (means - grand[None, :]) ** 2).sum(axis=0)

    within  = ssw / (N - E)
    between = ssb / (E - 1)
    F = between / np.maximum(within, 1e-12)
    details = {'N': int(N), 'E': E, 'grand_mean': grand,
               'within_var': within, 'between_var': between,
               'emotion_means': {e: means[i] for i, e in enumerate(emos)}}
    return F, details


def collect_cells(master, slice_filter):
    """Gather {emotion: accumulator} for a slice.
    slice_filter(key) -> emotion or None."""
    cells = {}
    for key, acc in master.items():
        emo = slice_filter(key)
        if emo is None:
            continue
        if emo not in cells:
            cells[emo] = [0, np.zeros(DIMS), np.zeros(DIMS)]
        c = cells[emo]
        c[0] += acc[0]; c[1] += acc[1]; c[2] += acc[2]
    return cells


def cells_min_frames(cells):
    return {e: a for e, a in cells.items() if a[0] >= MIN_CELL_FRAMES}


# ══════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def run(n_workers=None, splits=('train', 'test')):
    t0 = time.time()
    with open(OUT_DIR / 'utterance_index.pkl', 'rb') as f:
        df = pickle.load(f)

    if n_workers is None:
        n_workers = min(os.cpu_count() or 2, 8)
    print(f'vCPUs detected: {os.cpu_count()} — using {n_workers} parallel workers')

    # build parallel tasks: one per group, per split (kept strictly separate)
    tasks_by_split = {}
    for split in splits:
        sub = df[df.split == split]
        tasks = []
        for gid, gsub in sub.groupby('group_id', sort=True):
            items = [(r.npy_path, r.emotion, r.speaker_id) for r in gsub.itertuples()]
            tasks.append((f'{split}|{gid}', items))
        tasks_by_split[split] = tasks
        print(f'{split}: {len(sub)} utterances in {len(tasks)} group tasks')

    all_tasks = [t for split in splits for t in tasks_by_split[split]]

    # ── parallel pass ──────────────────────────────────────────────────────
    master = {}          # keys carry the split tag inside group ids for grp
    masters = {s: {} for s in splits}
    done = 0
    with Pool(processes=n_workers) as pool:
        for gid, partials in pool.imap_unordered(process_group, all_tasks, chunksize=4):
            split = gid.split('|')[0]
            merge_partials(masters[split], partials)
            done += 1
            if done % 100 == 0:
                print(f'  ...{done}/{len(all_tasks)} groups reduced '
                      f'({(time.time()-t0)/60:.1f} min)')

    print(f'Parallel pass complete in {(time.time()-t0)/60:.1f} min')

    results = {'meta': {'dims': DIMS, 'n_chunks': N_CHUNKS,
                        'min_cell_frames': MIN_CELL_FRAMES, 'n_bands': N_BANDS,
                        'runtime_min': (time.time()-t0)/60}}

    for split in splits:
        M = masters[split]
        R = {}

        # ── global ─────────────────────────────────────────────────────────
        cells = collect_cells(M, lambda k: k[1] if k[0] == 'global' else None)
        out = fisher_from_cells(cells_min_frames(cells))
        if out:
            R['global_F'], R['global_details'] = out

        # ── speakerwise ────────────────────────────────────────────────────
        speakers = sorted({k[1] for k in M if k[0] == 'spk'})
        R['per_speaker'] = {}
        for sp in speakers:
            cells = collect_cells(M, lambda k, sp=sp: k[2] if (k[0] == 'spk' and k[1] == sp) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_speaker'][sp] = {'F': out[0], 'N': out[1]['N']}

        # ── groupwise ──────────────────────────────────────────────────────
        groups = sorted({k[1] for k in M if k[0] == 'grp'})
        R['per_group'] = {}
        for g in groups:
            cells = collect_cells(M, lambda k, g=g: k[2] if (k[0] == 'grp' and k[1] == g) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_group'][g] = {'F': out[0], 'N': out[1]['N'], 'E': out[1]['E']}

        # ── chunkwise ──────────────────────────────────────────────────────
        R['per_chunk'] = {}
        for ci in range(N_CHUNKS):
            cells = collect_cells(M, lambda k, ci=ci: k[2] if (k[0] == 'chk' and k[1] == ci) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_chunk'][ci] = {'F': out[0], 'N': out[1]['N']}

        # ── bandwise (merge adjacent groups into N_BANDS duration bands) ───
        with open(OUT_DIR / 'utterance_groups.pkl', 'rb') as f:
            gdf = pickle.load(f)
        gids_in_order = list(gdf.sort_values('dur_median').group_id)
        # only groups that exist in this split
        present = [g for g in gids_in_order if any(k[0] == 'grp' and k[1] == g for k in M)]
        band_assignment = {}
        per_band = max(1, len(present) // N_BANDS)
        for bi in range(N_BANDS):
            for g in present[bi * per_band:(bi + 1) * per_band]:
                band_assignment[g] = bi
        # leftovers into last band
        for g in present[N_BANDS * per_band:]:
            band_assignment[g] = N_BANDS - 1

        R['per_band'] = {}
        for bi in range(N_BANDS):
            gs = {g for g, b in band_assignment.items() if b == bi}
            cells = collect_cells(
                M, lambda k, gs=gs: k[2] if (k[0] == 'grp' and k[1] in gs) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_band'][bi] = {'F': out[0], 'N': out[1]['N'], 'groups': sorted(gs)}
        R['band_assignment'] = band_assignment

        results[split] = R
        if 'global_F' in R:
            F = R['global_F']
            top = np.argsort(F)[::-1][:20]
            print(f'\n[{split}] GLOBAL Fisher — top-20 dimensions:')
            print('  ' + ' '.join(f'd{d}:{F[d]:.1f}' for d in top[:10]))
            print('  ' + ' '.join(f'd{d}:{F[d]:.1f}' for d in top[10:]))
            print(f'  F spectrum: max {F.max():.1f} | mean {F.mean():.2f} | '
                  f'median {np.median(F):.2f} | frames N={R["global_details"]["N"]:,}')

    # ── consistency across speakers (are the SAME dimensions emotional?) ───
    try:
        from scipy.stats import spearmanr
        trainR = results.get('train', {})
        spks = sorted(trainR.get('per_speaker', {}).keys())
        if len(spks) >= 2:
            import itertools
            cons = {}
            for a, b in itertools.combinations(spks, 2):
                rho, _ = spearmanr(trainR['per_speaker'][a]['F'],
                                   trainR['per_speaker'][b]['F'])
                cons[f'{a}~{b}'] = float(rho)
            results['speaker_consistency'] = cons
            mean_rho = float(np.mean(list(cons.values())))
            print(f'\nSpeaker consistency (mean pairwise Spearman of F spectra): {mean_rho:.3f}')
            print('  (high => emotion dimensions are speaker-independent — supports H18)')
    except ImportError:
        print('scipy unavailable — skipping speaker-consistency correlations')

    with open(OUT_DIR / 'fisher_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print(f'\n✅ saved {OUT_DIR/"fisher_results.pkl"}')
    print(f'⏱ total runtime: {(time.time()-t0)/60:.1f} min')
    return results


if __name__ == '__main__':
    run()
