"""
embed_setup.py — shared embedding/index provisioning with fallback chain
=========================================================================
Ensures layer-18 utterancewise tree + utterance_index.pkl exist on any
instance, trying sources IN ORDER:
  1. local tree already extracted (10039 files) — nothing to do
  2. own-Drive zips:   MyDrive/wavlmLarge_results/multi_layer_embeddings/layer18/
  3. own-Drive zips:   .../layer18x/   (fresh-account extraction, same layout)
  4. public link-shared zips (gdown, account-independent)
Then ground truth + utterance index (Drive copy if present, else deterministic
rebuild from public DialogueGCN labels), then the per-session count gate.
"""

import os, sys, shutil, zipfile, subprocess
from pathlib import Path

LAYER = 18
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
EXPECTED_COUNTS = {'Session1': 1819, 'Session2': 1811, 'Session3': 2136,
                   'Session4': 2103, 'Session5': 2170}
ZIP_IDS_PUBLIC = [
    '14RumQtIY2SByMoPnV_Zjqw2g7rXey2n2',
    '19V4CdQrfADqEAZlvyAb9puAPfaMl3RzM',
    '1AQ85pXJnkmcS_9lQ3Ik0YRziOK2mDBKR',
    '1SgAGd30BYLTEQQmVSoRZp8mz1GWO2f9F',
    '1fScjYCqJF0OPKkYUJ_PAz7hxVJMRMTEQ',
]

LAYER_BASE = Path(f'/content/extracted_features_layer{LAYER}')
EMB_BASE = LAYER_BASE / 'utterancewise'
CANONICAL_LINK = Path('/content/extracted_features/utterancewise')
DRIVE_EMB_ROOT = Path('/content/drive/MyDrive/wavlmLarge_results/multi_layer_embeddings')


def tree_file_count():
    return len(list(EMB_BASE.rglob('*.npy'))) if EMB_BASE.exists() else 0


def extract_zip(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(LAYER_BASE)


def finalize_tree():
    try:
        if CANONICAL_LINK.is_symlink():
            CANONICAL_LINK.unlink()
        elif CANONICAL_LINK.exists():
            shutil.rmtree(CANONICAL_LINK.parent, ignore_errors=True)
        CANONICAL_LINK.parent.mkdir(parents=True, exist_ok=True)
        CANONICAL_LINK.symlink_to(str(EMB_BASE))
    except Exception as e:
        print(f'(symlink skipped, non-critical: {e})')


def try_drive_zips(folder_name):
    zdir = DRIVE_EMB_ROOT / folder_name
    if not zdir.exists():
        return False
    zips = sorted(zdir.glob('*.zip'))
    if len(zips) < 5:
        return False
    print(f'source: own-Drive {folder_name} zips')
    EMB_BASE.mkdir(parents=True, exist_ok=True)
    for z in zips:
        print(f'  copying + extracting {z.name} ({z.stat().st_size/1e9:.2f} GB)...')
        tmp = Path(f'/content/_tmp_emb.zip')
        shutil.copy(z, tmp)
        extract_zip(tmp)
        tmp.unlink()
        print(f'    cumulative files: {tree_file_count()}')
    return True


def try_public_links():
    print('source: public link-shared zips (gdown)')
    try:
        import gdown  # noqa
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
    import gdown
    EMB_BASE.mkdir(parents=True, exist_ok=True)
    for i, fid in enumerate(ZIP_IDS_PUBLIC):
        tmp = Path(f'/content/_tmp_emb.zip')
        print(f'  downloading zip {i+1}/5...')
        out = gdown.download(f'https://drive.google.com/uc?id={fid}', str(tmp), quiet=False)
        if out is None or not tmp.exists() or tmp.stat().st_size < 1e6:
            print(f'  download failed for id {fid}')
            return False
        print(f'  extracting ({tmp.stat().st_size/1e9:.2f} GB)...')
        extract_zip(tmp)
        tmp.unlink()
        print(f'    cumulative files: {tree_file_count()}')
    return True


def verify_gate():
    ok = True
    for s in SESSIONS:
        sd = EMB_BASE / s
        n = len(list(sd.rglob('*.npy'))) if sd.exists() else 0
        good = (n == EXPECTED_COUNTS[s])
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} {s}: {n} (expected {EXPECTED_COUNTS[s]})")
    return ok


def ensure_embeddings():
    total_expected = sum(EXPECTED_COUNTS.values())
    if tree_file_count() >= total_expected:
        print(f'embeddings already present ({tree_file_count()} files)')
        finalize_tree()
        return True
    for source in (lambda: try_drive_zips('layer18'),
                   lambda: try_drive_zips('layer18x'),
                   try_public_links):
        try:
            if source():
                break
        except Exception as e:
            print(f'  source failed: {e}')
    else:
        print('FATAL: no embedding source succeeded')
        return False
    finalize_tree()
    print('per-session gate:')
    return verify_gate()


def ensure_index():
    """utterance_index.pkl — Drive copy if present, else deterministic rebuild."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    index_path = Path('/content/h20_outputs/utterance_index.pkl')
    drive_index = Path('/content/drive/MyDrive/h20_outputs/utterance_index.pkl')
    if index_path.exists():
        print('utterance index already present')
        return True
    if drive_index.exists():
        index_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(drive_index, index_path)
        print('utterance index restored from Drive')
        return True
    print('rebuilding ground truth + index deterministically...')
    import setup_data
    if not setup_data.build_ground_truth():
        return False
    import build_index
    build_index.build_index()
    return index_path.exists()


def ensure_all():
    return ensure_embeddings() and ensure_index()


if __name__ == '__main__':
    ok = ensure_all()
    print('SETUP GO' if ok else 'SETUP NO-GO')
