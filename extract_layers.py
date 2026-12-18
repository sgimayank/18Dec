"""
extract_layers.py — full self-contained pipeline for a FRESH Colab account
===========================================================================
Downloads raw IEMOCAP audio from Cloudflare R2, extracts WavLM-Large
multilayer embeddings REPLICATING THE EXACT JULY PIPELINE, zips per session
in the exact July layout, uploads to whatever Google account this instance
is authenticated with, ready to merge adjacent to the existing layer data.

JULY PIPELINE (from extract_wavlm_lld_multilayer.py — replicated exactly):
  - torchaudio load, mono-averaged, resampled to 16kHz
  - RAW WAVEFORM fed directly to model — NO feature-extractor normalization
  - WavLMModel(microsoft/wavlm-large, output_hidden_states=True)
  - hidden_states[L]: index 0 = CNN encoder output, 1..24 transformer layers
  - output layout: extracted_features_layer{L}/utterancewise/SessionX/
                   <dialogue>/<utt>.npy   (dialogue subdirs preserved)

STAGES (all resumable — safe to rerun after disconnects):
  0. download iemocap_audio.tar.gz from R2 (~3.1 GB, zero egress) + extract
  1. multilayer extraction pass — layers [16,17,18,19,20] in ONE forward
     pass per file. Layer 18 comes along free: the scan then never mixes
     extraction provenances, and frame counts are validated against the
     utterance index (July-derived num_frames) as a structural check.
  2. zip per session per layer (ZIP_STORED — tensors don't compress),
     upload to MyDrive/wavlmLarge_results/multi_layer_embeddings/layerN/

PREREQUISITE — ONE manual file copy (audio tar has no emotion labels):
  copy `utterance_index.pkl` from the ORIGINAL account's
  MyDrive/h20_outputs/ into THIS account's MyDrive/h20_outputs/
  (small file ~1-2 MB; everything else is self-contained)

R2 credentials are read from environment variables so they never enter
the public repo — set them in the notebook before running:
  %env R2_ACCESS_KEY_ID=...
  %env R2_SECRET_ACCESS_KEY=...
(or edit R2_CONFIG below for a private copy of the script)

Then run: !python extract_layers.py && python layerwise_neighborhood.py
"""

import os
import sys
import time
import pickle
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

# ── R2 / dataset config ─────────────────────────────────────────────────
R2_CONFIG = {
    'account_id': '528b6a26667204a35fb8b881df51e605',
    'access_key_id': os.environ.get('R2_ACCESS_KEY_ID', ''),
    'secret_access_key': os.environ.get('R2_SECRET_ACCESS_KEY', ''),
    'bucket': 'ai-ml-files-1',
    'key': 'iemocap_audio.tar.gz',
}
DATASET_TAR = Path('/content/iemocap_audio.tar.gz')
DATASET_EXTRACT = Path('/content/iemocap_audio')
BASE_DIR = Path('/content')

LAYERS_ALL = [16, 17, 18, 19, 20]     # one pass; 18 = same-pass reference
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']
EXTRACT_TEMPLATE = '/content/extracted_features_layer{layer}/utterancewise'
DRIVE_EMB = Path('/content/drive/MyDrive/wavlmLarge_results/multi_layer_embeddings')
INDEX_BACKUP = Path('/content/drive/MyDrive/h20_outputs/utterance_index.pkl')
INDEX_LOCAL = Path('/content/h20_outputs/utterance_index.pkl')
OUTDIR = Path('/content/h31_extraction')


# ══════════════════════════════════════════════════════════════════════════
#  stage 0: download + extract dataset
# ══════════════════════════════════════════════════════════════════════════

def stage0_dataset():
    if (BASE_DIR / 'Session1' / 'sentences' / 'wav').exists():
        n = len(list((BASE_DIR / 'Session1').rglob('*.wav')))
        print(f'dataset already present (Session1: {n} wavs) — skipping download')
        return

    if not DATASET_TAR.exists():
        if not R2_CONFIG['access_key_id'] or not R2_CONFIG['secret_access_key']:
            print('FATAL: R2 credentials not set. In the notebook, before running:')
            print('  %env R2_ACCESS_KEY_ID=<read-only key>')
            print('  %env R2_SECRET_ACCESS_KEY=<read-only secret>')
            sys.exit(1)
        print('downloading iemocap_audio.tar.gz from R2 (~3.1 GB)...')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'boto3'], check=True)
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config
        s3 = boto3.client(
            's3',
            endpoint_url=f"https://{R2_CONFIG['account_id']}.r2.cloudflarestorage.com",
            aws_access_key_id=R2_CONFIG['access_key_id'],
            aws_secret_access_key=R2_CONFIG['secret_access_key'],
            region_name='auto',
            config=Config(signature_version='s3v4', max_pool_connections=20),
        )
        # diagnostic: list what else is in the bucket (best-effort)
        try:
            objs = s3.list_objects_v2(Bucket=R2_CONFIG['bucket'], MaxKeys=50)
            print('  bucket contents (first 50):')
            for o in objs.get('Contents', []):
                print(f"    {o['Key']}  ({o['Size']/1e9:.2f} GB)")
        except Exception as e:
            print(f'  (bucket listing not permitted: {type(e).__name__})')
        tc = TransferConfig(multipart_threshold=8*1024*1024, max_concurrency=16,
                            num_download_attempts=10)
        t0 = time.time()
        s3.download_file(R2_CONFIG['bucket'], R2_CONFIG['key'], str(DATASET_TAR), Config=tc)
        gb = DATASET_TAR.stat().st_size / 1e9
        print(f'  downloaded {gb:.2f} GB in {(time.time()-t0)/60:.1f} min')

    print('extracting dataset tar...')
    import tarfile
    DATASET_EXTRACT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(DATASET_TAR, 'r:gz') as tf:
        tf.extractall(DATASET_EXTRACT)
    for session in SESSIONS:
        src = DATASET_EXTRACT / session
        dst = BASE_DIR / session
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
    print('verification:')
    total = 0
    for session in SESSIONS:
        p = BASE_DIR / session / 'sentences' / 'wav'
        n = len(list(p.rglob('*.wav'))) if p.exists() else 0
        total += n
        print(f'  {session}: {n} wavs')
    if total < 9000:
        print(f'FATAL: only {total} wavs found — archive structure unexpected.')
        print('inspect /content/iemocap_audio manually and adjust paths.')
        sys.exit(1)
    DATASET_TAR.unlink()   # free 3.1 GB — no longer needed
    print(f'  total {total} wavs — dataset ready')


# ══════════════════════════════════════════════════════════════════════════
#  stage 1: extraction (exact July replication)
# ══════════════════════════════════════════════════════════════════════════

def stage1_extract():
    import torch
    import torchaudio
    from transformers import WavLMModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type == 'cuda', 'GPU required'
    print(f'\nloading WavLM-Large on {device}...')
    model = WavLMModel.from_pretrained('microsoft/wavlm-large',
                                       output_hidden_states=True).to(device)
    model.eval()

    def load_audio_torchaudio(path, target_sr=16000):
        waveform, sr = torchaudio.load(path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        return waveform.squeeze(0)

    def load_audio_soundfile(path, target_sr=16000):
        # equivalent for PCM wavs: soundfile also returns float in [-1, 1];
        # no normalization either way — exact July replication either way
        import soundfile as sf
        wav, sr = sf.read(path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = torch.from_numpy(wav.astype(np.float32))
        if sr != target_sr:
            wav = torchaudio.transforms.Resample(sr, target_sr)(wav.unsqueeze(0)).squeeze(0)
        return wav

    # probe loader once: torchaudio preferred (exact July), soundfile fallback
    load_audio = load_audio_torchaudio
    try:
        probe = sorted((BASE_DIR / 'Session1' / 'sentences' / 'wav').rglob('*.wav'))[0]
        load_audio_torchaudio(str(probe))
        print('audio loader: torchaudio (exact July path)')
    except Exception as e:
        load_audio = load_audio_soundfile
        print(f'audio loader: soundfile fallback ({type(e).__name__}: torchaudio unavailable)')

    # frame-count validation data (July index num_frames)
    nfr_check = {}
    if INDEX_LOCAL.exists():
        with open(INDEX_LOCAL, 'rb') as f:
            df_idx = pickle.load(f)
        nfr_check = dict(zip(df_idx['utterance_id'], df_idx['num_frames']))

    t0 = time.time()
    processed, skipped, errors, mismatch = 0, 0, 0, 0
    mismatch_examples = []
    for session in SESSIONS:
        session_dir = BASE_DIR / session / 'sentences' / 'wav'
        out_dirs = {L: Path(EXTRACT_TEMPLATE.format(layer=L)) / session
                    for L in LAYERS_ALL}
        for d in out_dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        audio_files = sorted(session_dir.rglob('*.wav'))
        print(f'{session}: {len(audio_files)} files')
        for audio_file in audio_files:
            try:
                rel = audio_file.relative_to(session_dir)
                out_paths = {L: (out_dirs[L] / rel).with_suffix('.npy')
                             for L in LAYERS_ALL}
                for p in out_paths.values():
                    p.parent.mkdir(parents=True, exist_ok=True)
                if all(p.exists() for p in out_paths.values()):
                    skipped += 1
                    continue
                waveform = load_audio(str(audio_file)).unsqueeze(0).to(device)
                with torch.no_grad():
                    hs = model(waveform).hidden_states
                for L in LAYERS_ALL:
                    np.save(out_paths[L], hs[L].squeeze(0).cpu().numpy().astype(np.float32))
                # structural validation: frame count vs July index
                utt = audio_file.stem
                if utt in nfr_check:
                    T_ours = hs[18].shape[1]
                    T_july = int(nfr_check[utt])
                    if T_ours != T_july:
                        mismatch += 1
                        if len(mismatch_examples) < 5:
                            mismatch_examples.append((utt, T_july, T_ours))
                processed += 1
                if processed % 1000 == 0:
                    print(f'  {processed} done ({(time.time()-t0)/60:.1f} min)')
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f'  ERROR {audio_file.name}: {e}')
        print(f'  {session} complete — cumulative {processed} processed, '
              f'{skipped} skipped, {errors} errors')

    print(f'\nextraction done: {processed} processed, {skipped} skipped-resume, '
          f'{errors} errors in {(time.time()-t0)/60:.1f} min')
    if nfr_check:
        n_checked = sum(1 for u in nfr_check)
        print(f'frame-count validation vs July index: {mismatch} mismatches')
        for utt, tj, to in mismatch_examples:
            print(f'  {utt}: july T={tj} ours T={to}')
        if mismatch == 0:
            print('  => extraction structurally IDENTICAL to July pipeline')
        elif mismatch < 20:
            print('  => minor mismatches (edge-effect tolerance) — inspect examples')
        else:
            print('  WARNING: systematic frame mismatch — extraction differs from July!')
    return processed + skipped


# ══════════════════════════════════════════════════════════════════════════
#  stage 2: zip + upload
# ══════════════════════════════════════════════════════════════════════════

def stage2_upload():
    print('\nzipping + uploading to Drive...')
    t0 = time.time()
    for layer in LAYERS_ALL:
        tree = Path(EXTRACT_TEMPLATE.format(layer=layer))
        if not tree.exists():
            continue
        # layer 18 uploads as 'layer18x' — same-pass reference copy; must NOT
        # collide with July's layer18 zips when merged into the main account
        zip_layer_name = 'layer18x' if layer == 18 else f'layer{layer}'
        dst_dir = DRIVE_EMB / zip_layer_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for session in SESSIONS:
            zname = f'{zip_layer_name}_{session}.zip'
            zdst = dst_dir / zname
            if zdst.exists():
                print(f'  {zname}: already on Drive — skipped')
                continue
            sdir = tree / session
            if not sdir.exists():
                continue
            zlocal = Path(f'/content/_tmp_{zname}')
            nfiles = 0
            with zipfile.ZipFile(zlocal, 'w', zipfile.ZIP_STORED) as zf:
                for fp in sorted(sdir.rglob('*.npy')):
                    # preserve July layout: utterancewise/SessionX/<dialogue>/<utt>.npy
                    rel = fp.relative_to(tree)
                    zf.write(fp, f'utterancewise/{rel.as_posix()}')
                    nfiles += 1
            shutil.copy(zlocal, zdst)
            zlocal.unlink()
            print(f'  {zname}: {nfiles} files uploaded ({zdst.stat().st_size/1e9:.2f} GB)')
    print(f'upload phase: {(time.time()-t0)/60:.1f} min')


def main():
    t00 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass

    # prerequisite check: utterance index (holds emotion labels — not in audio tar)
    if not INDEX_LOCAL.exists():
        if INDEX_BACKUP.exists():
            INDEX_LOCAL.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(INDEX_BACKUP, INDEX_LOCAL)
            print('utterance index restored from Drive backup')
        else:
            print('WARNING: utterance_index.pkl not found yet — needed by the scan.')
            print('  copy it from the ORIGINAL account MyDrive/h20_outputs/')
            print('  into THIS account MyDrive/h20_outputs/ before the scan phase.')
            print('  (extraction itself does not need it — continuing)')

    print('=' * 60)
    print('STAGE 0: dataset download')
    print('=' * 60)
    stage0_dataset()
    print('=' * 60)
    print('STAGE 1: multilayer extraction (exact July replication)')
    print('=' * 60)
    stage1_extract()
    print('=' * 60)
    print('STAGE 2: zip + upload')
    print('=' * 60)
    stage2_upload()

    print(f'\nDONE — total runtime {(time.time()-t00)/60:.1f} min')
    print('next: python layerwise_neighborhood.py')
    print('(scan reads same-pass trees locally; Drive zips are the permanent copy)')


if __name__ == '__main__':
    main()
