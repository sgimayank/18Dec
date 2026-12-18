"""
setup_data.py — H20 Fisher Analysis: Colab data setup + verification
====================================================================
Run on Google Colab. CPU runtime is sufficient (no GPU needed for H20).

Steps:
  1. Mount Google Drive
  2. Copy + extract layer-18 WavLM-Large embedding zips (frame-level,
     1024-dim, 50 fps, one .npy per utterance)
  3. Build IEMOCAP ground-truth CSV (emotion + speaker per utterance)
  4. verify_embeddings() — existence/integrity check, GO / NO-GO verdict

TRAP WARNING (verified against the July pipeline code):
  The shared gdown file IDs in the old July setup_colab.py download the
  ORIGINAL extraction = last_hidden_state = **LAYER 24**, NOT layer 18.
  Layer 18 exists ONLY as zips in the Drive folder:
      My Drive/wavlmLarge_results/multi_layer_embeddings/layer18/
          layer18_Session1.zip ... layer18_Session5.zip
  This script uses ONLY that source. Do NOT substitute the gdown IDs.

Expected .npy counts per layer (from July extraction logs):
  Session1: 1,819   Session2: 1,811   Session3: 2,136
  Session4: 2,103   Session5: 2,170   total: 10,039
"""

import os, sys, pickle, shutil, zipfile, subprocess
from pathlib import Path

LAYER            = 18
SESSIONS         = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
EXPECTED_COUNTS  = {'Session1': 1819, 'Session2': 1811, 'Session3': 2136,
                    'Session4': 2103, 'Session5': 2170}

DRIVE_LAYER_DIR  = Path(f'/content/drive/MyDrive/wavlmLarge_results/multi_layer_embeddings/layer{LAYER}')
LAYER_BASE       = Path(f'/content/extracted_features_layer{LAYER}')
EMB_BASE         = LAYER_BASE / 'utterancewise'          # .../utterancewise/SessionX/<dialogue>/<utt>.npy
GT_CSV           = '/content/iemocap_ground_truth.csv'
CANONICAL_LINK   = Path('/content/extracted_features/utterancewise')


def mount_drive():
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        drive.mount('/content/drive')
    print('✅ Drive mounted')


def setup_layer18_embeddings():
    """Copy layer{LAYER}_SessionX.zip from Drive and extract each session.
    Idempotent — sessions already extracted are skipped."""
    if not DRIVE_LAYER_DIR.exists():
        print(f'❌ Drive folder not found: {DRIVE_LAYER_DIR}')
        print('   (The gdown single-layer IDs are LAYER 24 — do NOT use them.)')
        return False

    EMB_BASE.mkdir(parents=True, exist_ok=True)
    for session in SESSIONS:
        session_dir = EMB_BASE / session
        if session_dir.exists() and any(session_dir.rglob('*.npy')):
            print(f'  ⏭  {session}: already extracted, skipping')
            continue
        zip_src = DRIVE_LAYER_DIR / f'layer{LAYER}_{session}.zip'
        if not zip_src.exists():
            print(f'  ❌ {session}: zip missing at {zip_src}')
            continue
        print(f'  ⏳ {session}: copying {zip_src.stat().st_size/1e9:.2f} GB from Drive...')
        zip_dst = Path(f'/content/_layer{LAYER}_{session}.zip')
        shutil.copy(zip_src, zip_dst)
        print(f'  ⏳ {session}: extracting...')
        with zipfile.ZipFile(zip_dst, 'r') as zf:
            zf.extractall(LAYER_BASE)          # zip contains utterancewise/SessionX/...
        zip_dst.unlink()                        # free disk — 5 zips + extracted won't fit
        print(f'  ✅ {session}: done')

    try:
        if CANONICAL_LINK.is_symlink():
            CANONICAL_LINK.unlink()
        elif CANONICAL_LINK.exists():
            shutil.rmtree(CANONICAL_LINK.parent, ignore_errors=True)
        CANONICAL_LINK.parent.mkdir(parents=True, exist_ok=True)
        CANONICAL_LINK.symlink_to(str(EMB_BASE))
        print(f'✅ Symlinked {CANONICAL_LINK} -> {EMB_BASE}')
    except Exception as e:
        print(f'⚠ symlink skipped (non-critical): {e}')
    return True


def build_ground_truth():
    """Same source as the July pipeline: DialogueGCN IEMOCAP_features.pkl.
    Columns: dialogue_id, utterance_id, utterance_idx, speaker, emotion
    emotion in 6-class abbreviations: hap sad neu ang exc fru"""
    if Path(GT_CSV).exists():
        import pandas as pd
        df = pd.read_csv(GT_CSV)
        print(f'✅ Ground truth already present ({len(df)} rows, {df["emotion"].nunique()} emotions)')
        return True

    import pandas as pd
    PKL_URL   = 'https://github.com/declare-lab/conv-emotion/raw/master/DialogueGCN/IEMOCAP_features/IEMOCAP_features.pkl'
    PKL_LOCAL = '/content/IEMOCAP_features.pkl'
    r = subprocess.run(['wget', '-q', '-O', PKL_LOCAL, PKL_URL], capture_output=True)
    if r.returncode != 0 or not Path(PKL_LOCAL).exists() or Path(PKL_LOCAL).stat().st_size < 1000:
        print('❌ Ground-truth pickle download failed')
        return False

    with open(PKL_LOCAL, 'rb') as f:
        data = pickle.load(f)
    videoIDs, videoSpeakers, videoLabels, videoText, \
        videoAudio, videoVisual, videoSentence, trainVid, testVid = data

    EMAP_I = {0: 'happy', 1: 'sad', 2: 'neutral', 3: 'angry', 4: 'excited', 5: 'frustrated'}
    EMAP_S = {'happy': 'hap', 'sad': 'sad', 'neutral': 'neu',
              'angry': 'ang', 'excited': 'exc', 'frustrated': 'fru'}

    rows = []
    for d_id in videoIDs:
        for ui in range(len(videoLabels[d_id])):
            rows.append({
                'dialogue_id':   d_id,
                'utterance_id':  videoIDs[d_id][ui],
                'utterance_idx': ui,
                'speaker':       str(videoSpeakers[d_id][ui]),
                'emotion':       EMAP_S[EMAP_I[videoLabels[d_id][ui]]],
            })
    df = pd.DataFrame(rows)
    df.to_csv(GT_CSV, index=False)
    print(f'✅ Ground truth CSV built ({len(df)} rows, {df["emotion"].nunique()} emotions, '
          f'{df["speaker"].nunique()} speaker-genders)')
    return True


def verify_embeddings():
    """Existence + integrity check with GO / NO-GO verdict. Run before heavy compute."""
    import numpy as np
    import pandas as pd
    rng = np.random.RandomState(42)
    all_ok = True

    print('=' * 70)
    print('EMBEDDING VERIFICATION')
    print('=' * 70)

    total_files = 0
    for s in SESSIONS:
        sd = EMB_BASE / s
        n = len(list(sd.rglob('*.npy'))) if sd.exists() else 0
        total_files += n
        ok = (n == EXPECTED_COUNTS[s])
        all_ok &= ok
        print(f'  {"✅" if ok else "❌"} {s}: {n} files (expected {EXPECTED_COUNTS[s]})')
    print(f'  total: {total_files} files')
    if total_files == 0:
        print('❌ NO-GO: no embeddings at all')
        return False

    sample_n = 25
    all_files = sorted(EMB_BASE.rglob('*.npy'))
    idx = rng.choice(len(all_files), size=min(sample_n, len(all_files)), replace=False)
    bad, shapes = [], []
    for i in idx:
        f = all_files[i]
        try:
            arr = np.load(f, mmap_mode='r')
            if arr.ndim != 2 or arr.shape[1] != 1024:
                bad.append((f.name, f'bad shape {arr.shape}')); continue
            if arr.shape[0] < 10:
                bad.append((f.name, f'too few frames {arr.shape[0]}')); continue
            probe = np.asarray(arr[:50])
            if not np.isfinite(probe).all():
                bad.append((f.name, 'NaN/Inf detected')); continue
            shapes.append(arr.shape[0])
        except Exception as e:
            bad.append((f.name, f'load error: {e}'))
    if bad:
        all_ok = False
        print(f'  ❌ integrity: {len(bad)}/{sample_n} sampled files problematic:')
        for name, why in bad[:10]:
            print(f'       {name}: {why}')
    else:
        print(f'  ✅ integrity: {sample_n} random files all [T,1024] float, finite')

    if shapes:
        med = sorted(shapes)[len(shapes)//2]
        print(f'  ✅ frame sanity: median sampled T={med} frames ≈ {med/50.0:.1f}s of speech')

    if Path(GT_CSV).exists():
        df = pd.read_csv(GT_CSV)
        stems = {f.stem for f in all_files}
        overlap = df['utterance_id'].isin(stems).sum()
        pct = 100 * overlap / len(df)
        if overlap > 0:
            print(f'  ✅ GT cross-check: {overlap}/{len(df)} GT utterances ({pct:.1f}%) have embedding files')
            if pct < 90:
                print('     (some GT rows legitimately lack embeddings — check 6-class filtering downstream)')
        else:
            all_ok = False
            print('  ❌ GT cross-check: ZERO overlap between GT utterance_ids and file stems')
            print(f'     example file:  {all_files[0].stem}')
            print(f'     example GT id: {df["utterance_id"].iloc[0]}')

    print('=' * 70)
    print('✅ GO — embeddings verified' if all_ok else '❌ NO-GO — fix problems above first')
    print('=' * 70)
    return all_ok


if __name__ == '__main__':
    print('=' * 70)
    print(f'H20 SETUP — WavLM-Large layer {LAYER} frame embeddings')
    print('=' * 70)
    mount_drive()
    ok_dl = setup_layer18_embeddings()
    ok_gt = build_ground_truth()
    if ok_dl and ok_gt:
        verify_embeddings()
    print('Done.')
