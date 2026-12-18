"""
extract_layers.py — extract WavLM-Large layer embeddings for missing layers,
upload to Drive adjacent to July's data, in the exact same layout.

WHY: the layer-neighborhood scan (16/17/19/20) needs embeddings that July
may not have extracted. One WavLM forward pass yields ALL layers' hidden
states, so extraction cost is independent of how many layers we keep.
We always also extract OUR OWN layer 18 in the same pass:
  (a) numeric validation against July's layer18 zips (same utterances)
  (b) the scan becomes internally consistent even if July's preprocessing
      differed — every new scan row comes from the same extraction pass.

PIPELINE:
  phase 0: discover audio root + inspect July zip layout
  phase 1: extract layers [16,17,18,19,20] for all indexed utterances
           (resumable per-utterance; validates against July L18 inline)
  phase 2: zip per session per layer, upload to Drive next to July's zips
           (skip L18-ours for upload — local validation/reference only;
           skip anything already present on Drive: resumable)
Then run layerwise_neighborhood.py for the scan itself.

Runtime on T4 high-RAM: extraction ~20-40 min, zip+upload ~20-40 min.
Fit for a fresh separate instance: only needs this repo + Drive mount;
the utterance index self-restores from the h20_outputs backup.

REQUIREMENT: raw IEMOCAP utterance-level wavs somewhere on Drive
(the full-release layout SessionX/sentences/wav/<dialogue>/<utt>.wav).
The script searches standard locations; if your audio lives elsewhere,
set AUDIO_ROOT_HINT below.
"""

import io
import os
import sys
import time
import pickle
import shutil
import zipfile
from pathlib import Path

import numpy as np

# ── config ──────────────────────────────────────────────────────────────
LAYERS_NEEDED = [16, 17, 19, 20]     # scan targets
LAYERS_ALL = [16, 17, 18, 19, 20]    # extracted in one pass (18 = validation)
AUDIO_ROOT_HINT = None               # e.g. '/content/drive/MyDrive/IEMOCAP_full_release'
DRIVE_EMB = Path('/content/drive/MyDrive/wavlmLarge_results/multi_layer_embeddings')
EXTRACT_ROOT = Path('/content/extracted_new')      # local staging trees
INDEX_BACKUP = Path('/content/drive/MyDrive/h20_outputs/utterance_index.pkl')
INDEX_LOCAL = Path('/content/h20_outputs/utterance_index.pkl')
OUTDIR = Path('/content/h31_extraction')
SESSIONS = ['Session1', 'Session2', 'Session3', 'Session4', 'Session5']

AUDIO_CANDIDATES = [
    '/content/drive/MyDrive/IEMOCAP_full_release',
    '/content/drive/MyDrive/IEMOCAP',
    '/content/drive/MyDrive/iemocap',
    '/content/drive/MyDrive/IEMOCAP_full_release/Session1/sentences/wav',
    '/content/drive/MyDrive/wavlmLarge_results/IEMOCAP_full_release',
]


# ── phase 0: discovery ──────────────────────────────────────────────────

def find_audio_root():
    """Locate utterance-level IEMOCAP wavs. Returns (root_dir_of_sessions,
    lookup-builder) or None. We probe for a known utterance wav pattern."""
    probe = 'Ses01F_impro01_F000.wav'
    candidates = list(AUDIO_CANDIDATES)
    if AUDIO_ROOT_HINT:
        candidates.insert(0, AUDIO_ROOT_HINT)
    # one-level scan of MyDrive for anything iemocap-ish
    try:
        for d in os.listdir('/content/drive/MyDrive'):
            if 'iemocap' in d.lower():
                p = f'/content/drive/MyDrive/{d}'
                if p not in candidates:
                    candidates.append(p)
    except Exception:
        pass

    for root in candidates:
        root = str(root)
        if not os.path.exists(root):
            continue
        # case A: root is the full-release dir (contains Session1/...)
        for probe_rel in [
            f'Session1/sentences/wav/Ses01F_impro01/{probe}',
            f'sentences/wav/Ses01F_impro01/{probe}',   # root IS Session1
        ]:
            if os.path.exists(os.path.join(root, probe_rel)):
                print(f'audio root found: {root} (layout: {probe_rel.split("/")[0]})')
                return root
        # case B: root itself is the wav tree — probe shallow
        for dirpath, dirnames, filenames in os.walk(root):
            depth = dirpath[len(root):].count(os.sep)
            if depth > 3:
                dirnames[:] = []
                continue
            if probe in filenames:
                print(f'audio root found by walk: {root}')
                return root
    return None


def inspect_july_zip_layout():
    """Read the central directory of an existing July zip — replicate layout."""
    for layer in [18, 6, 12, 24]:
        z = DRIVE_EMB / f'layer{layer}' / f'layer{layer}_Session1.zip'
        if z.exists():
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()[:5]
            print(f'July zip layout sample ({z.name}):')
            for nm in names:
                print(f'  {nm}')
            return names
    print('WARNING: no July zip found for layout inspection — using default layout')
    return None


# ── phase 1: extraction ─────────────────────────────────────────────────

def main():
    t00 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
    except Exception:
        pass

    # ---- index ----
    if not INDEX_LOCAL.exists() and INDEX_BACKUP.exists():
        INDEX_LOCAL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(INDEX_BACKUP, INDEX_LOCAL)
    with open(INDEX_LOCAL, 'rb') as f:
        df = pickle.load(f)
    print(f'index: {len(df)} utterances')

    # ---- what already exists on Drive? ----
    missing_layers = []
    for layer in LAYERS_NEEDED:
        d = DRIVE_EMB / f'layer{layer}'
        nz = len(list(d.glob('*.zip'))) if d.exists() else 0
        print(f'layer {layer}: {nz} zips on Drive')
        if nz < 5:
            missing_layers.append(layer)
    if not missing_layers:
        print('\nALL LAYERS ALREADY ON DRIVE — nothing to extract.')
        print('run layerwise_neighborhood.py next.')
        return
    print(f'layers needing extraction: {missing_layers} (+18 for validation/consistency)')

    layout_sample = inspect_july_zip_layout()

    # ---- audio ----
    audio_root = find_audio_root()
    if audio_root is None:
        print()
        print('FATAL: could not locate IEMOCAP utterance-level wavs on Drive.')
        print('looked for e.g. Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav')
        print('under the standard candidate roots. Either:')
        print('  1. upload the IEMOCAP full release to MyDrive, or')
        print('  2. set AUDIO_ROOT_HINT at the top of this script to its path')
        sys.exit(1)

    print('building wav lookup (one-time walk)...')
    tw = time.time()
    wav_lookup = {}
    for dirpath, dirnames, filenames in os.walk(audio_root):
        for fn in filenames:
            if fn.endswith('.wav'):
                wav_lookup[fn[:-4]] = os.path.join(dirpath, fn)
    print(f'  {len(wav_lookup)} wavs indexed in {(time.time()-tw)/60:.1f} min')

    n_found = sum(1 for u in df['utterance_id'] if u in wav_lookup)
    print(f'  coverage: {n_found}/{len(df)} indexed utterances have audio')
    if n_found < len(df) * 0.95:
        print('FATAL: audio coverage <95% — wrong audio root or incomplete dataset')
        sys.exit(1)

    # ---- model ----
    import torch
    from transformers import WavLMModel, Wav2Vec2FeatureExtractor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'GPU required'
    print('loading WavLM-Large...')
    processor = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-large')
    model = WavLMModel.from_pretrained('microsoft/wavlm-large').to(device).eval()
    print('  model ready')

    import soundfile as sf

    def load_audio(path):
        wav, sr = sf.read(path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if sr != 16000:
            import scipy.signal
            n = int(len(wav) * 16000 / sr)
            wav = scipy.signal.resample(wav, n).astype(np.float32)
        return wav

    # ---- July L18 reference for validation: read a few members from Drive zip
    july_ref = {}
    z18 = DRIVE_EMB / 'layer18' / 'layer18_Session1.zip'
    if z18.exists():
        with zipfile.ZipFile(z18) as zf:
            cands = [nm for nm in zf.namelist() if nm.endswith('.npy')][:8]
            for nm in cands:
                utt = Path(nm).stem
                buf = zf.read(nm)
                july_ref[utt] = np.load(io.BytesIO(buf))
        print(f'July L18 reference: {len(july_ref)} utterances for validation')

    # ---- extraction loop ----
    extract_layers = sorted(set(missing_layers) | {18})
    print(f'\nextracting layers {extract_layers} in one pass per utterance...')
    te = time.time()
    done, skipped, validated = 0, 0, False
    val_report = []

    for ui, row in df.iterrows():
        utt = row['utterance_id']
        session = row['session']   # 'Session1'..'Session5' from the index

        out_paths = {}
        for layer in extract_layers:
            op = EXTRACT_ROOT / f'layer{layer}' / 'utterancewise' / session / f'{utt}.npy'
            out_paths[layer] = op
        if all(p.exists() for p in out_paths.values()):
            skipped += 1
            continue

        wav_path = wav_lookup.get(utt)
        if wav_path is None:
            continue
        wav = load_audio(wav_path)
        inputs = processor(wav, sampling_rate=16000, return_tensors='pt')
        with torch.no_grad():
            out = model(inputs.input_values.to(device), output_hidden_states=True)
        hs = out.hidden_states  # tuple: [0]=conv out, [i]=transformer layer i

        for layer in extract_layers:
            arr = hs[layer][0].cpu().numpy().astype(np.float32)  # [T, 1024]
            out_paths[layer].parent.mkdir(parents=True, exist_ok=True)
            np.save(out_paths[layer], arr)

            # inline validation against July L18 (first matching utterance)
            if layer == 18 and utt in july_ref and not validated:
                ref = july_ref[utt]
                same_shape = ref.shape == arr.shape
                if same_shape:
                    corrs = []
                    for d in range(0, 1024, 128):
                        a, b = arr[:, d], ref[:, d]
                        if a.std() > 0 and b.std() > 0:
                            corrs.append(float(np.corrcoef(a, b)[0, 1]))
                    mc = float(np.mean(corrs)) if corrs else 0.0
                    val_report.append((utt, ref.shape, arr.shape, mc))
                    print(f'  validation {utt}: july {ref.shape} ours {arr.shape} '
                          f'mean dim-corr {mc:.3f}')
                    if len(val_report) >= 3:
                        validated = True
                else:
                    val_report.append((utt, ref.shape, arr.shape, -1.0))
                    print(f'  validation {utt}: SHAPE MISMATCH july {ref.shape} ours {arr.shape}')
        done += 1
        if done % 500 == 0:
            print(f'  {done} extracted ({(time.time()-te)/60:.1f} min) — '
                  f'{len(df)-done-skipped} remaining')

    print(f'\nextraction pass complete: {done} new, {skipped} already present, '
          f'{(time.time()-te)/60:.1f} min')

    if val_report:
        good = [v for v in val_report if v[3] > 0.9]
        print(f'validation vs July L18: {len(good)}/{len(val_report)} utterances corr>0.9')
        if not good:
            print('WARNING: extraction does NOT match July preprocessing —')
            print('scan rows remain internally consistent (same-pass extraction),')
            print('but cross-comparison with July L18 numbers is confounded.')

    # ---- phase 2: zip + upload ----
    print('\nzipping + uploading to Drive (resumable)...')
    tz = time.time()
    for layer in sorted(set(missing_layers)):
        tree = EXTRACT_ROOT / f'layer{layer}' / 'utterancewise'
        if not tree.exists():
            continue
        dst_dir = DRIVE_EMB / f'layer{layer}'
        dst_dir.mkdir(parents=True, exist_ok=True)
        for session in SESSIONS:
            zname = f'layer{layer}_{session}.zip'
            zdst = dst_dir / zname
            if zdst.exists():
                print(f'  {zname}: already on Drive — skipped')
                continue
            sdir = tree / session
            if not sdir.exists():
                print(f'  {zname}: no local tree — skipped')
                continue
            zlocal = Path(f'/content/_tmp_{zname}')
            nfiles = 0
            with zipfile.ZipFile(zlocal, 'w', zipfile.ZIP_DEFLATED) as zf:
                for fp in sorted(sdir.rglob('*.npy')):
                    arc = f'utterancewise/{session}/{fp.name}'
                    zf.write(fp, arc)
                    nfiles += 1
            shutil.copy(zlocal, zdst)
            zlocal.unlink()
            print(f'  {zname}: {nfiles} files, uploaded '
                  f'({zdst.stat().st_size/1e9:.2f} GB)')
    print(f'zip+upload phase: {(time.time()-tz)/60:.1f} min')

    # keep our own L18 local for the scan's internal consistency
    print(f'\nDONE — total runtime {(time.time()-t00)/60:.1f} min')
    print('next: python layerwise_neighborhood.py')


if __name__ == '__main__':
    main()
