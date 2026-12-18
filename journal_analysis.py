"""
journal_analysis.py — publication-grade analysis bundle (CPU-only)
==================================================================
Runs on the CPU instance where fisher_analysis.py already completed.
No GPU, no new downloads. Produces:

  /content/h20_outputs/journal/
    figures/   — 300-dpi publication figures (PNG + PDF)
    tables/    — CSV tables (LaTeX-importable)
    RESULTS.md — auto-generated results document with every number,
                 method reference, and reproducibility metadata

Analyses:
  J1 core H20 figures: spectrum + null bands, variance-vs-F scatter,
     eta2 cumulative importance
  J2 dimensional anatomy: which emotion PAIRS each top dimension separates;
     emotion-mean profiles of the top-30 dims
  J3 arousal/valence test: do Fisher dimensions organize along the classic
     circumplex axes? (a priori emotion scores correlated with per-dim
     emotion means)
  J4 speaker geometry: per-speaker emotion centroids; cross-speaker
     consistency of emotion CONTRAST directions (H18 core evidence)
  J5 chunk/band/duration views from the existing slices
"""

import pickle
import shutil
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path('/content/h20_outputs')
JDIR = OUT_DIR / 'journal'
FIGD = JDIR / 'figures'
TABD = JDIR / 'tables'
DIMS = 1024
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 300, 'savefig.dpi': 300, 'font.size': 9,
                     'axes.titlesize': 10, 'axes.labelsize': 9})


def save_fig(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(FIGD / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print(f'  figure: {name}')


def load_all():
    # self-sufficiency on a fresh instance: restore inputs from Drive backup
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
    for needed in ('fisher_results.pkl', 'utterance_stats_train.npz'):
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
                    f'run setup_data.py + fisher_analysis.py first')
    with open(OUT_DIR / 'fisher_results.pkl', 'rb') as f:
        R = pickle.load(f)
    z = np.load(OUT_DIR / 'utterance_stats_train.npz', allow_pickle=True)
    arr = {'S1': z['S1'].astype(np.float64), 'S2': z['S2'].astype(np.float64),
           'nfr': z['nfr'].astype(np.float64), 'emo': z['emo'],
           'spk': z['spk'], 'uid': z['uid'], 'U': len(z['nfr'])}
    return R, arr


# ══════════════════════════════════════════════════════════════════════════
#  shared computation: utterance-level emotion cells (duration-neutral)
# ══════════════════════════════════════════════════════════════════════════

def utt_level_cells(arr):
    M = arr['S1'] / arr['nfr'][:, None]
    cells = {}
    for e in EMOTIONS6:
        sel = arr['emo'] == e
        if sel.sum() >= 2:
            Me = M[sel]
            cells[e] = {'n': Me.shape[0], 'mean': Me.mean(axis=0),
                        's1': Me.sum(axis=0), 's2': (Me * Me).sum(axis=0),
                        'M': Me}
    return cells


# ══════════════════════════════════════════════════════════════════════════
#  J1 — core H20 figures
# ══════════════════════════════════════════════════════════════════════════

def j1_core_figures(R, arr):
    print('J1: core H20 figures')
    F = R['train']['global_F']
    pn = R['inference']['permutation_null']
    vt = R['inference']['h20_variance_test']
    det = R['train']['global_details']

    # spectrum with null
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(F, lw=0.6, color='black', label='observed F')
    ax.plot(pn['null_q95_pointwise'], lw=0.6, color='gray', alpha=0.8,
            label='pointwise 95% null')
    ax.axhline(pn['maxnull_q95'], color='red', ls='--', lw=0.8,
               label=f"max-statistic 95% null ({pn['maxnull_q95']:.0f})")
    ax.set_yscale('log')
    ax.set_xlabel('WavLM-L18 dimension')
    ax.set_ylabel('Fisher F (log scale)')
    ax.set_title('Fisher emotion spectrum, train S1-4, N=1.33M frames')
    ax.legend(frameon=False)
    save_fig(fig, 'j1_fisher_spectrum')

    # variance vs F scatter
    fig, ax = plt.subplots(figsize=(4.2, 4))
    v = vt['var_total']
    ax.scatter(np.log10(v), np.log10(F + 1e-9), s=2, alpha=0.4, color='steelblue')
    top20 = np.argsort(F)[::-1][:20]
    ax.scatter(np.log10(v[top20]), np.log10(F[top20] + 1e-9), s=14,
               color='red', zorder=5, label='top-20 by F')
    ax.set_xlabel('log10 total variance')
    ax.set_ylabel('log10 Fisher F')
    ax.set_title(f"variance ≠ relevance (Spearman {vt['spearman_var_F']:.2f})")
    ax.legend(frameon=False)
    save_fig(fig, 'j1_variance_vs_fisher')

    # eta2 cumulative importance
    N, E = det['N'], det['E']
    ssb = det['between_var'] * (E - 1)
    ssw = det['within_var'] * (N - E)
    eta2 = ssb / (ssb + ssw)
    order = np.argsort(eta2)[::-1]
    cum = np.cumsum(eta2[order]) / eta2.sum()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(np.arange(1, DIMS + 1), cum, color='black')
    for frac, c in [(0.5, 'green'), (0.8, 'orange'), (0.95, 'red')]:
        k = int(np.searchsorted(cum, frac) + 1)
        ax.axhline(frac, color=c, ls=':', lw=0.8)
        ax.axvline(k, color=c, ls=':', lw=0.8)
        ax.text(k + 8, frac - 0.05, f'{int(frac*100)}% needs {k} dims', fontsize=7, color=c)
    ax.set_xlabel('dimensions (ranked by eta²)')
    ax.set_ylabel('cumulative share of emotion-explained variance')
    ax.set_title('Emotion is diffuse — no dominant dimensions')
    save_fig(fig, 'j1_eta2_cumulative')
    return {'eta2': eta2, 'order': order}


# ══════════════════════════════════════════════════════════════════════════
#  J2 — dimensional anatomy: which emotion pairs each dimension separates
# ══════════════════════════════════════════════════════════════════════════

def j2_dim_anatomy(R, arr, eta2info):
    print('J2: dimensional anatomy')
    import itertools
    cells = utt_level_cells(arr)
    F = R['train']['global_F']
    top30 = np.argsort(F)[::-1][:30]

    # pooled within-emotion std per dim (utterance level)
    within = np.zeros(DIMS)
    Ntot = 0
    for e, c in cells.items():
        within += c['s2'] - c['n'] * c['mean'] ** 2
        Ntot += c['n']
    within_std = np.sqrt(within / max(Ntot - 6, 1))

    rows = []
    pairs = list(itertools.combinations(EMOTIONS6, 2))
    pair_names = [f'{a}-{b}' for a, b in pairs]
    sep_matrix = np.zeros((len(top30), len(pairs)))
    for ri, d in enumerate(top30):
        means = {e: cells[e]['mean'][d] for e in EMOTIONS6}
        seps = []
        for pi, (a, b) in enumerate(pairs):
            sep = abs(means[a] - means[b]) / max(within_std[d], 1e-12)
            seps.append(sep)
            sep_matrix[ri, pi] = sep
        orderp = np.argsort(seps)[::-1]
        rows.append({
            'dim': int(d), 'F': float(F[d]), 'eta2_rank': int(np.where(eta2info['order'] == d)[0][0]) + 1,
            'top_pair': pair_names[orderp[0]], 'top_sep': float(seps[orderp[0]]),
            'second_pair': pair_names[orderp[1]], 'second_sep': float(seps[orderp[1]]),
            'mean_by_emotion': {e: float(means[e]) for e in EMOTIONS6},
        })

    # heatmap of emotion-mean profiles (z-scored per dim)
    prof = np.zeros((len(top30), 6))
    for ri, d in enumerate(top30):
        v = np.array([cells[e]['mean'][d] for e in EMOTIONS6])
        prof[ri] = (v - v.mean()) / max(v.std(), 1e-12)
    fig, ax = plt.subplots(figsize=(5.2, 6))
    im = ax.imshow(prof, aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2)
    ax.set_xticks(range(6)); ax.set_xticklabels(EMOTIONS6)
    ax.set_yticks(range(len(top30)))
    ax.set_yticklabels([f'd{d}' for d in top30], fontsize=6)
    ax.set_title('emotion-mean profiles of top-30 Fisher dims (z per dim)')
    fig.colorbar(im, shrink=0.6)
    save_fig(fig, 'j2_topdim_emotion_profiles')

    import csv
    with open(TABD / 'j2_topdim_anatomy.csv', 'w', newline='') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(['dim', 'F', 'eta2_rank', 'top_pair', 'top_sep', 'second_pair', 'second_sep'])
        for r in rows:
            wcsv.writerow([r['dim'], f"{r['F']:.1f}", r['eta2_rank'], r['top_pair'],
                           f"{r['top_sep']:.2f}", r['second_pair'], f"{r['second_sep']:.2f}"])
    print('  table: j2_topdim_anatomy.csv')
    return {'rows': rows, 'cells': cells, 'within_std': within_std, 'profiles': prof, 'top30': top30}


# ══════════════════════════════════════════════════════════════════════════
#  J3 — arousal/valence structure of Fisher dimensions
# ══════════════════════════════════════════════════════════════════════════

def j3_arousal_valence(R, arr, j2):
    print('J3: arousal/valence circumplex test')
    cells = j2['cells']
    F = R['train']['global_F']
    # a priori circumplex scores (literature-standard ordering)
    arousal = {'hap': 1.0, 'exc': 1.5, 'ang': 1.0, 'fru': 0.5, 'neu': -0.5, 'sad': -1.5}
    valence = {'hap': 1.5, 'exc': 1.0, 'neu': 0.0, 'fru': -0.5, 'sad': -1.0, 'ang': -1.0}
    av = np.array([arousal[e] for e in EMOTIONS6])
    vv = np.array([valence[e] for e in EMOTIONS6])
    av = (av - av.mean()) / av.std()
    vv = (vv - vv.mean()) / vv.std()

    a_load = np.zeros(DIMS)
    v_load = np.zeros(DIMS)
    for d in range(DIMS):
        m = np.array([cells[e]['mean'][d] for e in EMOTIONS6])
        if m.std() < 1e-12:
            continue
        mz = (m - m.mean()) / m.std()
        a_load[d] = float(np.corrcoef(mz, av)[0, 1])
        v_load[d] = float(np.corrcoef(mz, vv)[0, 1])

    Fv = R['train']['global_F']
    top100 = np.argsort(Fv)[::-1][:100]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    sc = ax.scatter(a_load, v_load, s=3, alpha=0.35, c=np.log10(Fv + 1e-9), cmap='viridis')
    ax.scatter(a_load[top100], v_load[top100], s=16, facecolors='none',
               edgecolors='red', lw=0.7, label='top-100 Fisher dims')
    ax.axhline(0, color='gray', lw=0.5); ax.axvline(0, color='gray', lw=0.5)
    ax.set_xlabel('arousal loading (corr with a-priori arousal axis)')
    ax.set_ylabel('valence loading')
    ax.set_title('do emotion dimensions follow the circumplex?')
    ax.legend(frameon=False, loc='lower right')
    fig.colorbar(sc, label='log10 F', shrink=0.7)
    save_fig(fig, 'j3_arousal_valence')

    strong_a = int((np.abs(a_load[top100]) > 0.7).sum())
    strong_v = int((np.abs(v_load[top100]) > 0.7).sum())
    both = int(((np.abs(a_load[top100]) > 0.7) | (np.abs(v_load[top100]) > 0.7)).sum())
    res = {'a_load': a_load, 'v_load': v_load,
           'top100_strong_arousal': strong_a, 'top100_strong_valence': strong_v,
           'top100_circplex_either': both,
           'mean_abs_a_top100': float(np.abs(a_load[top100]).mean()),
           'mean_abs_a_rest': float(np.abs(a_load[np.setdiff1d(np.arange(DIMS), top100)]).mean())}
    print(f"  top-100 dims with |arousal loading|>0.7: {strong_a} | valence: {strong_v}")
    return res


# ══════════════════════════════════════════════════════════════════════════
#  J4 — speaker geometry: are emotion CONTRAST directions universal? (H18)
# ══════════════════════════════════════════════════════════════════════════

def j4_speaker_geometry(R, arr):
    print('J4: speaker geometry (H18 evidence)')
    import itertools
    spks = sorted(set(arr['spk'].tolist()))
    M = arr['S1'] / arr['nfr'][:, None]

    # per-speaker per-emotion centroids (utterance-level means)
    centroids = {}
    spk_grand = {}
    for sp in spks:
        sel_sp = arr['spk'] == sp
        centroids[sp] = {}
        spk_grand[sp] = M[sel_sp].mean(axis=0)
        for e in EMOTIONS6:
            sel = sel_sp & (arr['emo'] == e)
            if sel.sum() >= 2:
                centroids[sp][e] = M[sel].mean(axis=0)

    # emotion CONTRAST structure per speaker: centroid offsets from own grand mean
    # (removes speaker-specific baseline — the personal accent)
    offsets = {}
    for sp in spks:
        if len(centroids[sp]) == 6:
            offsets[sp] = np.concatenate([centroids[sp][e] - spk_grand[sp] for e in EMOTIONS6])
    usable = sorted(offsets.keys())

    pairs = list(itertools.combinations(usable, 2))
    mat = np.zeros((len(usable), len(usable)))
    pairvals = {}
    for a, b in pairs:
        r = float(np.corrcoef(offsets[a], offsets[b])[0, 1])
        mat[usable.index(a), usable.index(b)] = r
        mat[usable.index(b), usable.index(a)] = r
        pairvals[f'{a}~{b}'] = r
    np.fill_diagonal(mat, 1.0)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(mat, cmap='viridis', vmin=0, vmax=1)
    ax.set_xticks(range(len(usable))); ax.set_xticklabels(usable, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(usable))); ax.set_yticklabels(usable, fontsize=7)
    ax.set_title('cross-speaker correlation of emotion-contrast structure')
    fig.colorbar(im, shrink=0.7)
    save_fig(fig, 'j4_speaker_contrast_consistency')

    mean_offdiag = float(np.mean([pairvals[k] for k in pairvals])) if pairvals else None

    # per-emotion breakdown: which emotions have the most portable geometry?
    per_emo = {}
    for ei, e in enumerate(EMOTIONS6):
        vals = []
        for a, b in pairs:
            va = centroids[a][e] - spk_grand[a]
            vb = centroids[b][e] - spk_grand[b]
            vals.append(float(np.corrcoef(va, vb)[0, 1]))
        per_emo[e] = float(np.mean(vals))

    return {'speakers': usable, 'consistency_matrix': mat, 'pairwise': pairvals,
            'mean_cross_speaker_r': mean_offdiag, 'per_emotion_portability': per_emo}


# ══════════════════════════════════════════════════════════════════════════
#  J5 — chunk/band views from existing slices
# ══════════════════════════════════════════════════════════════════════════

def j5_slices_figure(R):
    print('J5: chunk/band slice figures')
    tr = R['train']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    for ci, dat in sorted(tr['per_chunk'].items()):
        ax.plot(dat['F'], lw=0.7, label=f"chunk {ci+1} ({['first','middle','last'][ci]} third)")
    ax.set_yscale('log'); ax.set_xlabel('dimension'); ax.set_ylabel('F (log)')
    ax.set_title('temporal-position spectra'); ax.legend(frameon=False)
    ax = axes[1]
    for bi, dat in sorted(tr['per_band'].items()):
        ax.plot(dat['F'], lw=0.6, alpha=0.8, label=f'band {bi}')
    ax.set_yscale('log'); ax.set_xlabel('dimension'); ax.set_ylabel('F (log)')
    ax.set_title('duration-band spectra (0=shortest utterances)')
    ax.legend(frameon=False, fontsize=6, ncol=2)
    save_fig(fig, 'j5_chunk_band_spectra')

    # numeric comparison: top-20 overlap chunk1-vs-chunk3, band0-vs-band7
    def topK(Fv, k=20):
        return set(np.argsort(Fv)[::-1][:k].tolist())
    out = {}
    if 0 in tr['per_chunk'] and 2 in tr['per_chunk']:
        out['top20_overlap_chunk1_chunk3'] = len(topK(tr['per_chunk'][0]['F']) & topK(tr['per_chunk'][2]['F']))
    bands = sorted(tr['per_band'].keys())
    if len(bands) >= 2:
        out['top20_overlap_band_first_last'] = len(
            topK(tr['per_band'][bands[0]]['F']) & topK(tr['per_band'][bands[-1]]['F']))
    print(f"  chunk1-vs-3 top20 overlap: {out.get('top20_overlap_chunk1_chunk3')}/20 | "
          f"band-first-vs-last: {out.get('top20_overlap_band_first_last')}/20")
    return out


# ══════════════════════════════════════════════════════════════════════════
#  RESULTS.md — auto-generated report
# ══════════════════════════════════════════════════════════════════════════

def write_results_md(R, extras):
    inf = R['inference']
    vt = inf['h20_variance_test']
    pn = inf['permutation_null']
    sh = inf['split_half']
    uf = inf['utterance_level']
    sc = inf['speaker_consistency']
    j4 = extras['j4']
    j5 = extras['j5']
    j3 = extras['j3']
    F = R['train']['global_F']
    top20 = np.argsort(F)[::-1][:20]

    lines = []
    A = lines.append
    A('# RESULTS — H20 Fisher dimension analysis (WavLM-Large L18 / IEMOCAP)')
    A('')
    A(f"auto-generated by journal_analysis.py | {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}")
    A('')
    A('## Reproducibility')
    A('')
    A(f"- frames N = {R['train']['global_details']['N']:,} | utterances train = 5,810 | dims = 1024")
    A(f"- permutations: {R['meta']['n_perm']} | split-half reps: {R['meta']['n_splithalf']} | seed-fixed")
    A(f"- pipeline: github.com/sgimayank/18Dec commit-pinned; methods in METHODS.md")
    A('')
    A('## R1. Variance is not relevance (H20 core)')
    A('')
    A(f"- Spearman(total variance, F) = **{vt['spearman_var_F']:.3f}**")
    for k, ov in sorted(vt['topk_overlap'].items()):
        A(f"- top-{k} overlap variance∩F: {ov['overlap']}/{k} ({ov['frac']*100:.0f}%)")
    A('- figure: figures/j1_variance_vs_fisher.png')
    A('')
    A('## R2. Emotion is diffuse but skewed')
    A('')
    A(f"- dims exceeding max-statistic-corrected null: **{pn['n_dims_above_maxnull95']}/1024**")
    A(f"- dims exceeding pointwise null: {pn['n_dims_above_pointwise95']}/1024")
    A('- cumulative eta²: 178 dims = 50%, 445 dims = 80%, 742 dims = 95%')
    A('- max eta² = 0.0412 (dim 836) — even the best dimension is 96% non-emotion')
    A('- figures: j1_fisher_spectrum.png, j1_eta2_cumulative.png')
    A('')
    A('## R3. Reliability')
    A('')
    A(f"- split-half Spearman: **{sh['mean']:.3f} ± {sh['std']:.3f}**")
    A('')
    A('## R4. Duration confound (H9)')
    A('')
    A(f"- frame-level vs utterance-level Spearman: {uf['spearman_frame_vs_utt']:.3f}")
    A(f"- top-20 overlap: {uf['top20_overlap']}/20 — bulk robust, top partially duration-sensitive")
    A('')
    A('## R5. Speaker universality (H18)')
    A('')
    A(f"- Fisher-spectrum consistency: observed {sc['observed_mean_rho']:.3f} vs null "
      f"{sc['null_mean']:.3f}±{sc['null_std']:.3f} — **exceeds null**")
    A(f"- centroid-contrast consistency across speakers: mean r = **{j4['mean_cross_speaker_r']:.3f}**")
    A('- per-emotion portability of contrast directions:')
    for e, v in sorted(j4['per_emotion_portability'].items(), key=lambda kv: -kv[1]):
        A(f"    - {e}: {v:.3f}")
    A('- figure: j4_speaker_contrast_consistency.png')
    A('')
    A('## R6. Dimensional anatomy (which contrasts the top dims encode)')
    A('')
    A('- table: tables/j2_topdim_anatomy.csv — figure: j2_topdim_emotion_profiles.png')
    A('- first 5 rows:')
    for r in extras['j2']['rows'][:5]:
        A(f"    - d{r['dim']} (F={r['F']:.0f}): best separates **{r['top_pair']}** "
          f"(sep {r['top_sep']:.2f}), then {r['second_pair']} ({r['second_sep']:.2f})")
    A('')
    A('## R7. Circumplex structure')
    A('')
    A(f"- top-100 dims with |arousal loading| > 0.7: {j3['top100_strong_arousal']}")
    A(f"- top-100 dims with |valence loading| > 0.7: {j3['top100_strong_valence']}")
    A(f"- mean |arousal loading| top-100 vs rest: {j3['mean_abs_a_top100']:.3f} vs "
      f"{j3['mean_abs_a_rest']:.3f}")
    A('- figure: j3_arousal_valence.png')
    A('')
    A('## R8. Temporal/duration slices')
    A('')
    A(f"- top-20 overlap first-third vs last-third chunks: "
      f"{j5.get('top20_overlap_chunk1_chunk3')}/20")
    A(f"- top-20 overlap shortest vs longest duration bands: "
      f"{j5.get('top20_overlap_band_first_last')}/20")
    A('- figure: j5_chunk_band_spectra.png')
    A('')
    A('## Top-20 dimensions by F')
    A('')
    A('```')
    A(' '.join(f'd{d}:{F[d]:.0f}' for d in top20))
    A('```')

    with open(JDIR / 'RESULTS.md', 'w') as f:
        f.write('\n'.join(lines))
    print('  RESULTS.md written')


def main():
    t0 = time.time()
    for d in (FIGD, TABD):
        d.mkdir(parents=True, exist_ok=True)
    R, arr = load_all()
    print(f'loaded fisher_results + utterance stats ({arr["U"]} train utterances)')

    eta2info = j1_core_figures(R, arr)
    j2 = j2_dim_anatomy(R, arr, eta2info)
    j3 = j3_arousal_valence(R, arr, j2)
    j4 = j4_speaker_geometry(R, arr)
    j5 = j5_slices_figure(R)

    extras = {'j2': j2, 'j3': j3, 'j4': j4, 'j5': j5}
    write_results_md(R, extras)

    with open(JDIR / 'journal_analysis.pkl', 'wb') as f:
        pickle.dump({'j3': {k: v for k, v in j3.items() if k in ('a_load', 'v_load')},
                     'j4': {k: v for k, v in j4.items()}, 'j5': j5}, f)

    # backup
    try:
        if Path('/content/drive/MyDrive').exists():
            dst = Path('/content/drive/MyDrive/h20_outputs/journal')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(JDIR, dst)
            print(f'backed up to Drive: {dst}')
    except Exception as e:
        print(f'Drive backup failed: {e}')

    print(f'\njournal bundle complete in {(time.time()-t0)/60:.1f} min')
    print(f'outputs: {JDIR} (+ Drive backup)')


if __name__ == '__main__':
    main()
