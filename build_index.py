"""
build_index.py — H20: utterance index pickle + duration-based grouping
======================================================================
Requires: setup_data.py already ran (embeddings + GT CSV present).

Produces:
  /content/h20_outputs/utterance_index.pkl   — one row per utterance
  /content/h20_outputs/utterance_groups.pkl  — one row per duration group

Index columns (first two exactly as the researcher requested):
  1. utterance_id   — file stem / GT id, e.g. 'Ses01F_impro01_M001'
  2. emotion        — annotator label, 6-class: hap sad neu ang exc fru
  3. speaker_id     — e.g. 'Ses01_M' (session + turn gender = unique speaker;
                      IEMOCAP has exactly 1 male + 1 female per session)
  4. session        — 'Session1'..'Session5'
  5. split          — 'train' (Sessions 1-4) or 'test' (Session 5)
  6. num_frames     — T, from the .npy header (no full load)
  7. duration_sec   — num_frames / 50  (WavLM frame rate: 50 fps, 20ms hops)
  8. npy_path       — absolute path to the embedding file
  9. group_id       — duration-stratified group (see METHODS.md)

GROUPING METHOD (exact spec — see METHODS.md for rationale):
  * ALL 6-class utterances are pooled and sorted by duration ascending
    (NOT split per emotion — groups are duration strata across emotions,
    which is what makes groupwise x emotionwise Fisher analysis meaningful).
  * Greedy sweep: a group grows while
        size < 14   AND   duration(candidate) <= 1.5 x duration(first member)
  * Tail groups with < 6 members are merged into the previous group if the
    merged size stays <= 14; otherwise kept and flagged underfull=True.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

LAYER     = 18
EMB_BASE  = Path(f'/content/extracted_features_layer{LAYER}/utterancewise')
GT_CSV    = '/content/iemocap_ground_truth.csv'
OUT_DIR   = Path('/content/h20_outputs')

EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
FPS       = 50.0          # 20ms frames
MIN_GROUP = 6
MAX_GROUP = 14
DUR_RATIO = 1.5           # max duration spread inside one group (vs first member)


def parse_speaker_id(utterance_id: str) -> str:
    """Ses01F_impro01_M001 -> 'Ses01_M'.
    The final token's first letter (M/F) is the TURN speaker's gender;
    combined with the session number it uniquely identifies one of the
    10 IEMOCAP speakers (exactly one male + one female per session)."""
    parts = utterance_id.split('_')
    ses = parts[0][:5]                    # 'Ses01'
    turn_gender = parts[-1][0].upper()    # 'M' or 'F'
    return f'{ses}_{turn_gender}'


def build_index():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt = pd.read_csv(GT_CSV)
    gt = gt[gt['emotion'].isin(EMOTIONS6)].copy()
    print(f'GT rows in 6-class vocabulary: {len(gt)}')

    # scan embedding files, read frame counts from headers only (mmap — fast)
    rows = []
    n_header_fail = 0
    files = sorted(EMB_BASE.rglob('*.npy'))
    print(f'Scanning {len(files)} embedding files...')
    for f in files:
        try:
            arr = np.load(f, mmap_mode='r')
            T = arr.shape[0]
        except Exception:
            n_header_fail += 1
            continue
        session = next((s for s in f.parts if s.startswith('Session')), None)
        rows.append({
            'utterance_id': f.stem,
            'session':      session,
            'num_frames':   int(T),
            'duration_sec': T / FPS,
            'npy_path':     str(f),
        })
    emb = pd.DataFrame(rows)
    print(f'  header-read failures: {n_header_fail} (0 = clean)')

    df = emb.merge(gt[['utterance_id', 'emotion']], on='utterance_id', how='inner')
    df['speaker_id'] = df['utterance_id'].map(parse_speaker_id)
    df['split'] = np.where(df['session'] == 'Session5', 'test', 'train')

    # canonical column order — first two as requested
    df = df[['utterance_id', 'emotion', 'speaker_id', 'session', 'split',
             'num_frames', 'duration_sec', 'npy_path']]

    print(f'Matched utterances (embedding + GT + 6-class): {len(df)}')
    print(f'  train: {(df.split=="train").sum()}   test: {(df.split=="test").sum()}')
    print(f'  emotion counts: {df.emotion.value_counts().to_dict()}')
    print(f'  speakers: {sorted(df.speaker_id.unique())}')
    print(f'  duration: min {df.duration_sec.min():.2f}s  '
          f'median {df.duration_sec.median():.2f}s  max {df.duration_sec.max():.2f}s')

    # ── grouping: greedy duration-stratified sweep, SPLIT-AWARE (v2) ────────
    # train and test are grouped SEPARATELY so test utterances can never
    # influence the train partition (audit fix). group ids carry the split
    # prefix: 'train_g0001' / 'test_g0001'.
    def group_one_split(sub_df, split_name):
        sub_df = sub_df.sort_values('duration_sec', ascending=True)
        idxs = list(sub_df.index)
        durs = sub_df['duration_sec'].values
        groups = []
        i = 0
        while i < len(idxs):
            j = i
            while (j + 1 < len(idxs)
                   and (j - i + 1) < MAX_GROUP
                   and durs[j + 1] <= DUR_RATIO * durs[i]):
                j += 1
            groups.append([idxs[k] for k in range(i, j + 1)])
            i = j + 1
        # tail-merge: fold underfull tail groups into previous where possible
        merged = []
        for members in groups:
            if merged and len(members) < MIN_GROUP and \
               len(merged[-1]) + len(members) <= MAX_GROUP:
                merged[-1].extend(members)
            else:
                merged.append(list(members))
        grow = []
        labels = {}
        dur_lookup = sub_df['duration_sec']
        for gi, members in enumerate(merged):
            gid = f'{split_name}_g{gi:04d}'
            gd = dur_lookup.loc[members].values
            for k in members:
                labels[k] = gid
            grow.append({
                'group_id':    gid,
                'split':       split_name,
                'n_utts':      len(members),
                'dur_min':     float(gd.min()),
                'dur_median':  float(np.median(gd)),
                'dur_max':     float(gd.max()),
                'dur_spread_ratio': float(gd.max() / max(gd.min(), 1e-9)),
                'underfull':   len(members) < MIN_GROUP,
                'spread_broken': bool(gd.max() / max(gd.min(), 1e-9) > DUR_RATIO),
            })
        return labels, grow

    all_labels = {}
    all_grows = []
    for split_name in ['train', 'test']:
        lab, grow = group_one_split(df[df.split == split_name], split_name)
        all_labels.update(lab)
        all_grows.extend(grow)

    df['group_id'] = df.index.map(all_labels)
    df = df.sort_values('duration_sec', ascending=True).reset_index(drop=True)
    gdf = pd.DataFrame(all_grows)

    n_under = int(gdf.underfull.sum())
    n_spread = int(gdf.spread_broken.sum())
    print(f'Groups: {len(gdf)} total | size min {gdf.n_utts.min()} max {gdf.n_utts.max()} '
          f'median {gdf.n_utts.median():.0f} | underfull(<{MIN_GROUP}): {n_under} '
          f'| spread-broken(>{DUR_RATIO}x after tail-merge): {n_spread}')
    print(f'  duration spread ratio within groups: median {gdf.dur_spread_ratio.median():.2f}x '
          f'(target <= {DUR_RATIO}x)')

    with open(OUT_DIR / 'utterance_index.pkl', 'wb') as f:
        pickle.dump(df, f)
    with open(OUT_DIR / 'utterance_groups.pkl', 'wb') as f:
        pickle.dump(gdf, f)
    print(f'✅ saved {OUT_DIR/"utterance_index.pkl"} ({len(df)} rows)')
    print(f'✅ saved {OUT_DIR/"utterance_groups.pkl"} ({len(gdf)} groups)')
    return df, gdf


if __name__ == '__main__':
    build_index()
