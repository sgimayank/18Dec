"""
fisher_analysis.py — H20: parallel Fisher dimension analysis (v2)
=================================================================
Requires: build_index.py already ran (utterance_index.pkl present).

v2 additions (post-audit):
  * per-UTTERANCE sufficient statistics are collected during the parallel
    pass (n, sum, sumsq per utterance) and saved — enabling in-memory
    re-analysis without re-reading embeddings:
      - H20 TEST PROPER: Spearman(total variance, F) + top-k overlap
      - permutation null: utterance-level label shuffles (default 20),
        pointwise null + max-statistic (multiplicity-corrected) null
      - split-half reliability of the spectrum (10 random half-splits)
      - utterance-mean-pooled Fisher (duration-confound robustness)
      - speaker-consistency null baseline
  * test-split stdout print SUPPRESSED (leakage hygiene)
  * outputs backed up to Google Drive at the end
  * loader failure counters
  * train/test grouping is split-aware (done in build_index v2)

PRIMARY outputs use train sessions 1-4 ONLY. F is a RANKING statistic —
frames are pseudo-replicated (autocorrelated), so F magnitudes are not
evidence strength. The permutation null inherits the same autocorrelation,
which is exactly why it is the right yardstick.
"""

import os
import pickle
import shutil
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np

OUT_DIR   = Path('/content/h20_outputs')
DRIVE_BACKUP = Path('/content/drive/MyDrive/h20_outputs')
DIMS      = 1024
N_CHUNKS  = 3
MIN_CELL_FRAMES = 200
N_BANDS   = 8
N_PERM    = 20           # label permutations for the null
N_SPLITHALF = 10         # split-half reliability repetitions
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
PRINT_TEST_TOP20 = False  # leakage hygiene — keep False


# ══════════════════════════════════════════════════════════════════════════
#  WORKER
# ══════════════════════════════════════════════════════════════════════════

def _acc_add(store, key, arr_sum, arr_sumsq, n):
    if key not in store:
        store[key] = [0, np.zeros(DIMS), np.zeros(DIMS)]
    a = store[key]
    a[0] += n
    a[1] += arr_sum
    a[2] += arr_sumsq


def process_group(task):
    """task = (group_id, [(npy_path, utterance_id, emotion, speaker_id), ...])
    Returns slice partials + per-utterance records + failure count."""
    group_id, items = task
    partials = {}
    utt_records = []
    n_failed = 0
    for npy_path, utt_id, emotion, speaker in items:
        try:
            x = np.load(npy_path)
            if x.ndim != 2 or x.shape[1] != DIMS or x.shape[0] < 3:
                n_failed += 1
                continue
        except Exception:
            n_failed += 1
            continue
        x = x.astype(np.float64)
        s1 = x.sum(axis=0)
        s2 = (x * x).sum(axis=0)
        T = x.shape[0]

        _acc_add(partials, ('global', emotion), s1, s2, T)
        _acc_add(partials, ('spk', speaker, emotion), s1, s2, T)
        _acc_add(partials, ('grp', group_id, emotion), s1, s2, T)

        chunks = np.array_split(x, N_CHUNKS, axis=0)
        for ci, ch in enumerate(chunks):
            if ch.shape[0] == 0:
                continue
            _acc_add(partials, ('chk', ci, emotion),
                     ch.sum(axis=0), (ch * ch).sum(axis=0), ch.shape[0])

        utt_records.append({
            'utterance_id': utt_id, 'emotion': emotion, 'speaker_id': speaker,
            'group_id': group_id, 'n_frames': T, 's1': s1, 's2': s2,
        })
    return group_id, partials, utt_records, n_failed


def merge_partials(master, partials):
    for key, (n, s1, s2) in partials.items():
        _acc_add(master, key, s1, s2, n)


# ══════════════════════════════════════════════════════════════════════════
#  FISHER MATH
# ══════════════════════════════════════════════════════════════════════════

def fisher_from_cells(emotion_cells):
    """emotion_cells: dict emotion -> [n, s1, s2]. Returns (F, details) or None."""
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
        ssw += s2 - (s1 * s1) / n
    means = np.array(means)
    ns = np.array(ns, dtype=np.float64)
    grand = (means * ns[:, None]).sum(axis=0) / ns.sum()
    ssb = (ns[:, None] * (means - grand[None, :]) ** 2).sum(axis=0)
    within  = ssw / (N - E)
    between = ssb / (E - 1)
    F = between / np.maximum(within, 1e-12)
    details = {'N': int(N), 'E': E, 'grand_mean': grand,
               'within_var': within, 'between_var': between,
               'emotion_means': {e: means[i] for i, e in enumerate(emos)},
               'emotion_ns': {e: int(ns[i]) for i, e in enumerate(emos)}}
    return F, details


def collect_cells(master, slice_filter):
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
#  IN-MEMORY ANALYSES FROM PER-UTTERANCE TABLE (no re-reading of embeddings)
# ══════════════════════════════════════════════════════════════════════════

def build_arrays(utt_records):
    """Aligned arrays for the utterances of one split."""
    U = len(utt_records)
    S1 = np.zeros((U, DIMS))
    S2 = np.zeros((U, DIMS))
    nfr = np.zeros(U)
    emo = np.zeros(U, dtype=object)
    spk = np.zeros(U, dtype=object)
    uid = np.zeros(U, dtype=object)
    for i, r in enumerate(utt_records):
        S1[i] = r['s1']; S2[i] = r['s2']
        nfr[i] = r['n_frames']
        emo[i] = r['emotion']; spk[i] = r['speaker_id']; uid[i] = r['utterance_id']
    return {'S1': S1, 'S2': S2, 'nfr': nfr, 'emo': emo, 'spk': spk, 'uid': uid, 'U': U}


def cells_from_labels(arr, labels):
    """Frame-weighted emotion cells from per-utterance sums, given a label
    vector (one label per utterance). One-hot matmul — fast."""
    emos = EMOTIONS6
    OH = np.zeros((len(emos), arr['U']))
    for i, e in enumerate(emos):
        OH[i, labels == e] = 1.0
    cS1 = OH @ arr['S1']                     # [6, 1024]
    cS2 = OH @ arr['S2']
    cn  = OH @ arr['nfr']                    # frame counts per emotion
    cells = {}
    for i, e in enumerate(emos):
        if cn[i] > 0:
            cells[e] = [cn[i], cS1[i], cS2[i]]
    return cells


def fisher_quick(cells):
    out = fisher_from_cells(cells)
    return out[0] if out else None


def spearman_safe(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def h20_variance_test(arr, F_obs):
    """THE H20 TEST PROPER: is the F ranking independent of total variance?
    Spearman(var_total, F) + top-k overlap between the two rankings."""
    N = arr['nfr'].sum()
    tot_s1 = arr['S1'].sum(axis=0)
    tot_s2 = arr['S2'].sum(axis=0)
    mean = tot_s1 / N
    var_total = tot_s2 / N - mean ** 2               # what a PCA-style ranking uses

    rho = spearman_safe(var_total, F_obs)
    res = {'var_total': var_total, 'spearman_var_F': rho, 'topk_overlap': {}}
    rank_var = np.argsort(var_total)[::-1]
    rank_F = np.argsort(F_obs)[::-1]
    for k in (20, 50, 100):
        overlap = len(set(rank_var[:k].tolist()) & set(rank_F[:k].tolist()))
        res['topk_overlap'][k] = {'overlap': overlap, 'frac': overlap / k}
    return res


def permutation_null(arr, F_obs, n_perm=N_PERM, seed=0):
    """Utterance-level label permutation null.
    Shuffling emotion labels across utterances preserves class sizes,
    utterance structure, autocorrelation, duration distribution — everything
    except the emotion<->frame link. The right null for this design.
    Returns pointwise stats + max-statistic (multiplicity-corrected) null."""
    rng = np.random.RandomState(seed)
    U = arr['U']
    perm_Fs = np.zeros((n_perm, DIMS))
    base_labels = arr['emo'].copy()
    for p in range(n_perm):
        labels = base_labels[rng.permutation(U)]
        Fp = fisher_quick(cells_from_labels(arr, labels))
        if Fp is None:
            Fp = np.zeros(DIMS)
        perm_Fs[p] = Fp
    null_mean = perm_Fs.mean(axis=0)
    null_std  = perm_Fs.std(axis=0)
    null_q95  = np.quantile(perm_Fs, 0.95, axis=0)      # pointwise 95%
    maxnull   = perm_Fs.max(axis=1)                     # per-perm spectrum max
    maxnull_q95 = float(np.quantile(maxnull, 0.95))     # multiplicity-corrected
    z = (F_obs - null_mean) / np.maximum(null_std, 1e-12)
    return {
        'perm_Fs': perm_Fs, 'null_mean': null_mean, 'null_std': null_std,
        'null_q95_pointwise': null_q95, 'maxnull_q95': maxnull_q95,
        'z_scores': z,
        'n_dims_above_pointwise95': int((F_obs > null_q95).sum()),
        'n_dims_above_maxnull95': int((F_obs > maxnull_q95).sum()),
    }


def split_half_reliability(arr, n_rep=N_SPLITHALF, seed=1):
    """Random half-splits of utterances; Spearman between the two F spectra.
    Measures whether the spectrum is reproducible on independent data."""
    from scipy.stats import spearmanr
    rng = np.random.RandomState(seed)
    U = arr['U']
    rhos = []
    for _ in range(n_rep):
        idx = rng.permutation(U)
        halves = (idx[:U // 2], idx[U // 2:])
        Fs = []
        for h in halves:
            sub = {'S1': arr['S1'][h], 'S2': arr['S2'][h], 'nfr': arr['nfr'][h],
                   'emo': arr['emo'][h], 'U': len(h)}
            Fs.append(fisher_quick(cells_from_labels(sub, sub['emo'])))
        if all(F is not None for F in Fs):
            rhos.append(float(spearmanr(Fs[0], Fs[1])[0]))
    return {'rhos': rhos, 'mean': float(np.mean(rhos)), 'std': float(np.std(rhos))}


def utterance_level_fisher(arr, F_frame):
    """Robustness vs duration confound: treat each UTTERANCE as one
    observation (its mean vector) — frame count no longer inflates weight.
    Rank agreement with frame-level F tells whether top dims survive."""
    means = arr['S1'] / arr['nfr'][:, None]            # [U, 1024]
    cells = {}
    for e in EMOTIONS6:
        sel = arr['emo'] == e
        if sel.sum() < 2:
            continue
        M = means[sel]
        cells[e] = [M.shape[0], M.sum(axis=0), (M * M).sum(axis=0)]
    F_utt = fisher_quick(cells)
    if F_utt is None:
        return None
    rho = spearman_safe(F_frame, F_utt)
    top_frame = set(np.argsort(F_frame)[::-1][:20].tolist())
    top_utt = set(np.argsort(F_utt)[::-1][:20].tolist())
    return {'F_utt': F_utt, 'spearman_frame_vs_utt': rho,
            'top20_overlap': len(top_frame & top_utt),
            'top20_utt': sorted(int(d) for d in np.argsort(F_utt)[::-1][:20])}


def speaker_consistency(arr, n_perm=N_PERM, seed=2):
    """Observed mean pairwise Spearman of per-speaker F spectra, plus a
    permutation baseline (chance level from shared variance structure)."""
    from scipy.stats import spearmanr
    import itertools
    rng = np.random.RandomState(seed)
    speakers = sorted(set(arr['spk'].tolist()))
    base_labels = arr['emo'].copy()
    U = arr['U']

    def mean_pairwise_rho(labels):
        spectra = {}
        for sp in speakers:
            sel = arr['spk'] == sp
            sub = {'S1': arr['S1'][sel], 'S2': arr['S2'][sel],
                   'nfr': arr['nfr'][sel], 'emo': labels[sel], 'U': int(sel.sum())}
            F = fisher_quick(cells_from_labels(sub, sub['emo']))
            if F is not None:
                spectra[sp] = F
        pairs = list(itertools.combinations(sorted(spectra), 2))
        if len(pairs) < 2:
            return None, {}
        rhos = {}
        for a, b in pairs:
            rhos[f'{a}~{b}'] = float(spearmanr(spectra[a], spectra[b])[0])
        return float(np.mean(list(rhos.values()))), rhos

    obs_mean, obs_pairs = mean_pairwise_rho(base_labels)
    null_means = []
    for _ in range(n_perm):
        m, _ = mean_pairwise_rho(base_labels[rng.permutation(U)])
        if m is not None:
            null_means.append(m)
    null_means = np.array(null_means)
    return {
        'observed_mean_rho': obs_mean, 'pairwise': obs_pairs,
        'null_mean': float(null_means.mean()) if len(null_means) else None,
        'null_std': float(null_means.std()) if len(null_means) else None,
        'null_q95': float(np.quantile(null_means, 0.95)) if len(null_means) else None,
        'exceeds_null95': bool(obs_mean is not None and len(null_means)
                               and obs_mean > np.quantile(null_means, 0.95)),
    }


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

def run(n_workers=None, splits=('train', 'test')):
    t0 = time.time()
    with open(OUT_DIR / 'utterance_index.pkl', 'rb') as f:
        df = pickle.load(f)

    if n_workers is None:
        n_workers = min(os.cpu_count() or 2, 8)
    print(f'vCPUs detected: {os.cpu_count()} — using {n_workers} parallel workers')

    all_tasks = []
    for split in splits:
        sub = df[df.split == split]
        n_utts = 0
        for gid, gsub in sub.groupby('group_id', sort=True):
            items = [(r.npy_path, r.utterance_id, r.emotion, r.speaker_id)
                     for r in gsub.itertuples()]
            all_tasks.append((gid, items))
            n_utts += len(items)
        print(f'{split}: {n_utts} utterances queued')

    masters = {s: {} for s in splits}
    utt_records = {s: [] for s in splits}
    total_failed = 0
    done = 0
    with Pool(processes=n_workers) as pool:
        for gid, partials, recs, n_failed in pool.imap_unordered(
                process_group, all_tasks, chunksize=4):
            split = 'test' if str(gid).startswith('test') else 'train'
            merge_partials(masters[split], partials)
            utt_records[split].extend(recs)
            total_failed += n_failed
            done += 1
            if done % 100 == 0:
                print(f'  ...{done}/{len(all_tasks)} groups reduced '
                      f'({(time.time()-t0)/60:.1f} min)')

    print(f'Parallel pass complete in {(time.time()-t0)/60:.1f} min')
    print(f'Loader failures: {total_failed} utterance files unreadable '
          f'(0 = clean; large numbers mean a systematic path problem)')

    results = {'meta': {'dims': DIMS, 'n_chunks': N_CHUNKS,
                        'min_cell_frames': MIN_CELL_FRAMES, 'n_bands': N_BANDS,
                        'n_perm': N_PERM, 'n_splithalf': N_SPLITHALF,
                        'created_unixtime': time.time(),
                        'runtime_min': (time.time() - t0) / 60}}

    arrays = {}
    for split in splits:
        M = masters[split]
        R = {}
        arr = build_arrays(utt_records[split])
        arrays[split] = arr

        # ── slice spectra ─────────────────────────────────────────────
        cells = collect_cells(M, lambda k: k[1] if k[0] == 'global' else None)
        out = fisher_from_cells(cells_min_frames(cells))
        if out:
            R['global_F'], R['global_details'] = out

        speakers = sorted({k[1] for k in M if k[0] == 'spk'})
        R['per_speaker'] = {}
        for sp in speakers:
            cells = collect_cells(M, lambda k, sp=sp: k[2] if (k[0] == 'spk' and k[1] == sp) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_speaker'][sp] = {'F': out[0], 'N': out[1]['N']}

        groups = sorted({k[1] for k in M if k[0] == 'grp'})
        R['per_group'] = {}
        n_grp_computable = 0
        for g in groups:
            cells = collect_cells(M, lambda k, g=g: k[2] if (k[0] == 'grp' and k[1] == g) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_group'][g] = {'F': out[0], 'N': out[1]['N'], 'E': out[1]['E']}
                n_grp_computable += 1
        R['per_group_coverage'] = {'computable': n_grp_computable, 'total': len(groups)}
        print(f'  [{split}] per_group coverage: {n_grp_computable}/{len(groups)} groups computable')

        R['per_chunk'] = {}
        for ci in range(N_CHUNKS):
            cells = collect_cells(M, lambda k, ci=ci: k[2] if (k[0] == 'chk' and k[1] == ci) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_chunk'][ci] = {'F': out[0], 'N': out[1]['N']}

        with open(OUT_DIR / 'utterance_groups.pkl', 'rb') as f:
            gdf = pickle.load(f)
        gids_in_order = list(gdf.sort_values('dur_median').group_id)
        present = [g for g in gids_in_order if any(k[0] == 'grp' and k[1] == g for k in M)]
        band_assignment = {}
        per_band = max(1, len(present) // N_BANDS)
        for bi in range(N_BANDS):
            for g in present[bi * per_band:(bi + 1) * per_band]:
                band_assignment[g] = bi
        for g in present[N_BANDS * per_band:]:
            band_assignment[g] = N_BANDS - 1
        R['per_band'] = {}
        for bi in range(N_BANDS):
            gs = {g for g, b in band_assignment.items() if b == bi}
            if not gs:
                continue
            cells = collect_cells(
                M, lambda k, gs=gs: k[2] if (k[0] == 'grp' and k[1] in gs) else None)
            out = fisher_from_cells(cells_min_frames(cells))
            if out:
                R['per_band'][bi] = {'F': out[0], 'N': out[1]['N'], 'groups': sorted(gs)}
        R['band_assignment'] = band_assignment

        results[split] = R
        if 'global_F' in R and (split != 'test' or PRINT_TEST_TOP20):
            F = R['global_F']
            top = np.argsort(F)[::-1][:20]
            print(f'\n[{split}] GLOBAL Fisher — top-20 dimensions:')
            print('  ' + ' '.join(f'd{d}:{F[d]:.1f}' for d in top[:10]))
            print('  ' + ' '.join(f'd{d}:{F[d]:.1f}' for d in top[10:]))
            print(f'  spectrum: max {F.max():.1f} | mean {F.mean():.2f} | '
                  f'median {np.median(F):.2f} | frames N={R["global_details"]["N"]:,}')
        if split == 'test' and not PRINT_TEST_TOP20:
            print('\n[test] spectra computed and stored but NOT printed '
                  '(leakage hygiene — inspect only when design is frozen)')

    # ══════════════════════════════════════════════════════════════════════
    #  TRAIN-ONLY inferential analyses (in-memory, from utterance table)
    # ══════════════════════════════════════════════════════════════════════
    arr = arrays['train']
    F_obs = results['train']['global_F']
    infer = {}

    print('\n== H20 inferential analyses (train only) ==')

    print('  [1/5] variance-vs-F comparison (the H20 test proper) ...')
    infer['h20_variance_test'] = h20_variance_test(arr, F_obs)
    vt = infer['h20_variance_test']
    print(f'        Spearman(total variance, F) = {vt["spearman_var_F"]:.3f}')
    for k, ov in sorted(vt['topk_overlap'].items()):
        print(f'        top-{k} overlap var-and-F: {ov["overlap"]}/{k} ({ov["frac"]*100:.0f}%)')
    print('        (low correlation + low overlap => variance is NOT relevance: H20 supported)')

    print(f'  [2/5] permutation null ({N_PERM} shuffles) ...')
    infer['permutation_null'] = permutation_null(arr, F_obs)
    pn = infer['permutation_null']
    print(f'        dims above pointwise 95% null: {pn["n_dims_above_pointwise95"]}/1024')
    print(f'        dims above MAX-STATISTIC 95% null: {pn["n_dims_above_maxnull95"]}/1024')
    print('        (max-statistic corrects for testing 1024 dimensions at once)')

    print(f'  [3/5] split-half reliability ({N_SPLITHALF} reps) ...')
    infer['split_half'] = split_half_reliability(arr)
    sh = infer['split_half']
    print(f'        Spearman between independent halves: {sh["mean"]:.3f} +/- {sh["std"]:.3f}')
    print('        (near 1 = spectrum is reproducible, not noise)')

    print('  [4/5] utterance-pooled robustness (duration confound) ...')
    uf = utterance_level_fisher(arr, F_obs)
    infer['utterance_level'] = uf
    if uf:
        print(f'        Spearman(frame-level F, utterance-level F) = {uf["spearman_frame_vs_utt"]:.3f}')
        print(f'        top-20 overlap: {uf["top20_overlap"]}/20')
        print('        (high agreement = top dimensions are NOT a duration artifact)')
    else:
        print('        could not compute utterance-level Fisher')

    print('  [5/5] speaker-consistency null baseline ...')
    sc = speaker_consistency(arr)
    infer['speaker_consistency'] = sc
    if sc['observed_mean_rho'] is not None:
        print(f'        observed mean pairwise rho: {sc["observed_mean_rho"]:.3f}')
        if sc['null_mean'] is not None:
            print(f'        permutation null: {sc["null_mean"]:.3f} +/- {sc["null_std"]:.3f} '
                  f'(95% = {sc["null_q95"]:.3f})')
            verdict = ('EXCEEDS null — speaker-independence is real'
                       if sc['exceeds_null95'] else
                       'within null — agreement may be structural, interpret with care')
            print(f'        verdict: {verdict}')

    results['inference'] = infer

    # ── save everything ────────────────────────────────────────────────────
    with open(OUT_DIR / 'fisher_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print(f'\nsaved {OUT_DIR / "fisher_results.pkl"}')

    # per-utterance stats table — the reusable asset for ALL future analyses
    for split in splits:
        a = arrays[split]
        np.savez_compressed(
            OUT_DIR / f'utterance_stats_{split}.npz',
            S1=a['S1'].astype(np.float32), S2=a['S2'].astype(np.float32),
            nfr=a['nfr'], emo=a['emo'], spk=a['spk'], uid=a['uid'])
        print(f'saved {OUT_DIR / f"utterance_stats_{split}.npz"} '
              f'({a["U"]} utterances — reusable for H17/H18/future work, '
              f'no re-reading of embeddings needed)')

    # ── Drive backup (survives runtime disconnect) ─────────────────────────
    try:
        if Path('/content/drive/MyDrive').exists():
            DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
            for fp in OUT_DIR.iterdir():
                if fp.is_file():
                    shutil.copy(fp, DRIVE_BACKUP / fp.name)
            print(f'backed up outputs to Drive: {DRIVE_BACKUP}')
        else:
            print('Drive not mounted — outputs exist only in /content (ephemeral!)')
    except Exception as e:
        print(f'Drive backup failed (outputs still in /content): {e}')

    print(f'\ntotal runtime: {(time.time()-t0)/60:.1f} min')
    return results


if __name__ == '__main__':
    run()
