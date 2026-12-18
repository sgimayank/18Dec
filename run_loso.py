"""
run_loso.py — one-command portable LOSO pipeline
================================================
Fully account-independent: needs only the five public link-shared zips
and public GitHub ground truth. No manual Drive copying required.

Stages:
  1. gdown-download the five layer-18 session zips from shared links
     (one at a time, extract, delete zip — disk stays bounded)
     NOTE: which link is which session does NOT matter — each zip
     internally carries its own utterancewise/SessionX/... paths,
     so extraction self-organizes the correct layout.
  2. build ground truth CSV (DialogueGCN IEMOCAP_features.pkl, public)
  3. rebuild utterance_index.pkl deterministically from embeddings + GT
  4. verify per-session file counts — GO / NO-GO gate before heavy compute
  5. run loso_experiment.main()

Environment:
  LOSO_SAVE_GMM=1  upload the five fitted fold-GMM states to Drive
                   (~25-30 MB each, ~130 MB total; allows future reuse
                   without refitting) — anything else skips the upload.
                   Local checkpoints are ALWAYS kept during the run
                   regardless (needed for crash resumability).
"""

import os, sys, shutil, subprocess, zipfile
from pathlib import Path

LAYER = 18
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
EXPECTED_COUNTS = {'Session1': 1819, 'Session2': 1811, 'Session3': 2136,
                   'Session4': 2103, 'Session5': 2170}

# public "anyone with link" shares of layer18_Session*.zip
ZIP_IDS = [
    '14RumQtIY2SByMoPnV_Zjqw2g7rXey2n2',
    '19V4CdQrfADqEAZlvyAb9puAPfaMl3RzM',
    '1AQ85pXJnkmcS_9lQ3Ik0YRziOK2mDBKR',
    '1SgAGd30BYLTEQQmVSoRZp8mz1GWO2f9F',
    '1fScjYCqJF0OPKkYUJ_PAz7hxVJMRMTEQ',
]

LAYER_BASE = Path(f'/content/extracted_features_layer{LAYER}')
EMB_BASE = LAYER_BASE / 'utterancewise'
CANONICAL_LINK = Path('/content/extracted_features/utterancewise')


def download_and_extract():
    EMB_BASE.mkdir(parents=True, exist_ok=True)
    try:
        import gdown  # noqa
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
    import gdown

    existing = len(list(EMB_BASE.rglob('*.npy'))) if EMB_BASE.exists() else 0
    expected_total = sum(EXPECTED_COUNTS.values())
    if existing >= expected_total:
        print(f'embeddings already present ({existing} files) — skipping download')
        return True

    for i, fid in enumerate(ZIP_IDS):
        # skip if this looks already done: crude check — count grows per zip;
        # simplest robust rule: if total already complete we returned above.
        zip_dst = Path(f'/content/_l18_zip{i}.zip')
        if not zip_dst.exists():
            print(f'downloading zip {i+1}/5 (id {fid[:8]}...)...')
            url = f'https://drive.google.com/uc?id={fid}'
            out = gdown.download(url, str(zip_dst), quiet=False)
            if out is None or not zip_dst.exists() or zip_dst.stat().st_size < 1e6:
                print(f'FATAL: download failed for {fid}')
                return False
        print(f'extracting zip {i+1}/5 ({zip_dst.stat().st_size/1e9:.2f} GB)...')
        with zipfile.ZipFile(zip_dst, 'r') as zf:
            zf.extractall(LAYER_BASE)   # zip contains utterancewise/SessionX/...
        zip_dst.unlink()                # disk protection: never hold two zips
        n_now = len(list(EMB_BASE.rglob('*.npy')))
        print(f'  done — cumulative npy files: {n_now}')

    try:
        if CANONICAL_LINK.is_symlink():
            CANONICAL_LINK.unlink()
        elif CANONICAL_LINK.exists():
            shutil.rmtree(CANONICAL_LINK.parent, ignore_errors=True)
        CANONICAL_LINK.parent.mkdir(parents=True, exist_ok=True)
        CANONICAL_LINK.symlink_to(str(EMB_BASE))
    except Exception as e:
        print(f'(symlink skipped, non-critical: {e})')
    return True


def verify_gate():
    print('=' * 64)
    print('PRE-COMPUTE GATE — per-session file counts')
    ok = True
    for s in SESSIONS:
        sd = EMB_BASE / s
        n = len(list(sd.rglob('*.npy'))) if sd.exists() else 0
        good = (n == EXPECTED_COUNTS[s])
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} {s}: {n} files (expected {EXPECTED_COUNTS[s]})")
    print('GO' if ok else 'NO-GO — aborting before wasting compute')
    print('=' * 64)
    return ok


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    print('=' * 64)
    print('PORTABLE LOSO PIPELINE')
    print('=' * 64)

    # 1. embeddings
    if not download_and_extract():
        sys.exit(1)

    # 2. ground truth (reuse setup_data's builder — public source)
    import setup_data
    if not setup_data.build_ground_truth():
        print('FATAL: ground truth build failed')
        sys.exit(1)

    # 3. index — rebuild deterministically (no Drive dependency)
    import build_index
    build_index.build_index()

    # 4. gate
    if not verify_gate():
        sys.exit(1)

    # 5. the experiment
    print()
    print(f'LOSO_SAVE_GMM={os.environ.get("LOSO_SAVE_GMM", "<unset>")} '
          f'({"will" if os.environ.get("LOSO_SAVE_GMM") == "1" else "will NOT"} upload fold GMM states to Drive)')
    print()
    import loso_experiment
    loso_experiment.main()


if __name__ == '__main__':
    main()
