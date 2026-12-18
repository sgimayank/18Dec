"""
fusion_experiment.py — does temporal-dynamics signal ADD to the static bag?

H25 follow-up. The diff probe established: first-half -> second-half occupancy
CHANGE alone discriminates emotion at WA ~39.7 (chance ~20). But naive feature
concatenation HURT (bag+diff 53.7 vs bag 56.1) — feature-doubling overfitting.

This experiment tests proper integration of the two views:
  view 1: bag  = normalized occupancy (h1+h2)         [4096 dims]
  view 2: diff = normalized temporal change (h2-h1)   [4096 dims]
  view 3: diff3 = thirds-level change (t3-t1)         [4096 dims] (if counts exist)

Arms (all zero-noise: same counts, same splits, same seed):
  control_bag       — bag alone, raw counts (the exact v11 reference pipeline)
  diff_alone        — temporal change only (sanity re-check ~39.7)
  concat_c1.0       — concat 8192, C=1.0   (replicates the failure)
  concat_c0.05      — concat 8192, C=0.05  (is concat failure just overfitting?)
  late_mean         — mean of per-view log-probs (bag+diff)
  stack_bag_diff    — meta-LR on out-of-fold logits of bag+diff (12 features)
  stack_all3        — meta-LR on bag+diff+diff3 logits (18 features)

Pre-registered reading:
  stacking/late-fusion clearly ABOVE bag (+1.5 or more) => temporal dynamics
    are an INDEPENDENT additive emotion channel: biggest lever in the program,
    pivot to dynamics features (multi-scale diffs, trajectory statistics,
    sequence models over posteriors)
  fusion ~= bag => diff signal is real but redundant: diffs and bag are a
    bijection of the halves representation, so the discriminant directions
    overlap — temporal road narrows to fine-scale structure only
  fusion < bag => even proper integration fails; temporal case closes

requires: counts_halves_2x4096.npy (restored from Drive h25_temporal backup
or /content/h25_temporal), utterance_index.pkl. If missing, run
temporal_probe_experiment.py first (~3 min).
"""
import os, sys, time, pickle, shutil
import numpy as np

t00 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUTDIR = '/content/h26_fusion'
os.makedirs(OUTDIR, exist_ok=True)

df = pickle.load(open('/content/h20_outputs/utterance_index.pkl', 'rb'))
K = 4096

# ---- restore counts ----
def load_counts(name):
    local = f'/content/h25_temporal/{name}'
    backup = f'/content/drive/MyDrive/h25_temporal/{name}'
    if not os.path.exists(local) and os.path.exists(backup):
        shutil.copy(backup, local)
    if not os.path.exists(local):
        print(f'MISSING {name} — run temporal_probe_experiment.py first')
        sys.exit(1)
    return np.load(local).astype(np.float64)

counts2 = load_counts('counts_halves_2x4096.npy')
have_thirds = os.path.exists('/content/h25_temporal/counts_thirds_3x4096.npy') or \
              os.path.exists('/content/drive/MyDrive/h25_temporal/counts_thirds_3x4096.npy')
counts3 = load_counts('counts_thirds_3x4096.npy') if have_thirds else None
print(f"counts loaded: halves {counts2.shape} | thirds {'yes' if counts3 is not None else 'NO'}")

train_idx = np.where((df['split'] == 'train').values)[0]
test_idx = np.where((df['split'] == 'test').values)[0]
y = df['emotion'].values
EMOTIONS6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']

# ---- build views ----
h1, h2 = counts2[:, :K], counts2[:, K:]
tot2 = np.maximum(h1.sum(1, keepdims=True) + h2.sum(1, keepdims=True), 1e-9)
bag_norm = (h1 + h2) / tot2
diff2 = (h2 - h1) / tot2
bag_raw = h1 + h2                       # exact v11-style unnormalized counts

diff3 = None
if counts3 is not None:
    t1, t2, t3 = counts3[:, :K], counts3[:, K:2*K], counts3[:, 2*K:]
    tot3 = np.maximum(counts3.sum(1, keepdims=True), 1e-9)
    diff3 = (t3 - t1) / tot3            # coarse trajectory: end minus beginning

def tfidf(counts, tr, signed=False):
    if signed:
        tf = np.log1p(np.abs(counts)) * np.sign(counts)
    else:
        tf = np.log1p(counts)
    dfc = (counts[tr] != 0).sum(0)
    idf = np.log((len(tr) + 1) / (dfc + 1)) + 1.0
    X = tf * idf[None, :]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)

X_bagraw = tfidf(bag_raw, train_idx)
X_bag = tfidf(bag_norm, train_idx)
X_diff = tfidf(diff2, train_idx, signed=True)
X_diff3 = tfidf(diff3, train_idx, signed=True) if diff3 is not None else None

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

def fit_lr(X, tr, C=1.0):
    clf = LogisticRegression(max_iter=1000, C=C, class_weight='balanced',
                             random_state=42, n_jobs=-1)
    clf.fit(X[tr], y[tr])
    return clf

def metrics(preds, truth):
    WA = (preds == truth).mean() * 100
    recs = {e: (preds[truth == e] == e).mean() * 100 for e in EMOTIONS6}
    UA = np.mean(list(recs.values()))
    return WA, UA, ' '.join(f'{e}:{recs[e]:.0f}' for e in EMOTIONS6)

results = []

def report(tag, WA, UA, pc):
    print(f'{tag:>16}: WA {WA:.2f} | UA {UA:.2f} | {pc}')
    results.append((tag, WA, UA, pc))

def eval_simple(X, tag, C=1.0):
    clf = fit_lr(X, train_idx, C)
    WA, UA, pc = metrics(clf.predict(X[test_idx]), y[test_idx])
    report(tag, WA, UA, pc)
    return clf

print()
# simple arms
clf_bag = eval_simple(X_bagraw, 'control_bag')
eval_simple(X_diff, 'diff_alone')
Xcat = np.concatenate([X_bag, X_diff], 1)
eval_simple(Xcat, 'concat_c1.0')
eval_simple(Xcat, 'concat_c0.05', C=0.05)

# late fusion: mean of log-probs
clf_diff = fit_lr(X_diff, train_idx)
lp_bag = clf_bag.predict_proba(X_bagraw[test_idx])
lp_diff = clf_diff.predict_proba(X_diff[test_idx])
assert (clf_diff.classes_ == clf_bag.classes_).all()
fused = np.log(lp_bag + 1e-12) + np.log(lp_diff + 1e-12)
WA, UA, pc = metrics(clf_bag.classes_[fused.argmax(1)], y[test_idx])
report('late_mean', WA, UA, pc)

# stacking: out-of-fold probabilities on train, meta-LR, evaluate on test
def stack_views(views, tag):
    train_feats, test_feats = [], []
    for X in views:
        base = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                  random_state=42, n_jobs=-1)
        oof = cross_val_predict(base, X[train_idx], y[train_idx], cv=5,
                                method='predict_proba', n_jobs=-1)
        train_feats.append(np.log(oof + 1e-12))
        full = fit_lr(X, train_idx)
        test_feats.append(np.log(full.predict_proba(X[test_idx]) + 1e-12))
    Ztr, Zte = np.concatenate(train_feats, 1), np.concatenate(test_feats, 1)
    meta = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    meta.fit(Ztr, y[train_idx])
    preds = meta.predict(Zte)
    WA, UA, pc = metrics(preds, y[test_idx])
    report(tag, WA, UA, pc)

stack_views([X_bagraw, X_diff], 'stack_bag_diff')
if X_diff3 is not None:
    stack_views([X_bagraw, X_diff, X_diff3], 'stack_all3')

print()
print('=' * 70)
print('FUSION SUMMARY (zero-noise exact deltas vs control_bag)')
print('=' * 70)
base = results[0][1]
print(f'control reproduction: WA {base:.2f} (expect ~56.3)')
for name, WA, UA, pc in results:
    print(f'{name:>16} WA {WA:6.2f} ({WA-base:+.2f})  UA {UA:6.2f}  {pc}')

print()
print('pre-registered reading:')
print('  stacking clearly above bag (+1.5+) => dynamics are an INDEPENDENT')
print('    additive channel — pivot to trajectory/dynamics representations')
print('  fusion ~= bag => real but redundant signal — temporal road narrows')
print('  fusion < bag => temporal case closes at this representation level')

pickle.dump({'rows': results}, open(f'{OUTDIR}/fusion_results.pkl', 'wb'))
try:
    drive_out = '/content/drive/MyDrive/h26_fusion'
    os.makedirs(drive_out, exist_ok=True)
    shutil.copy(f'{OUTDIR}/fusion_results.pkl', f'{drive_out}/fusion_results.pkl')
    print(f'\nbacked up to Drive: {drive_out}')
except Exception as e:
    print(f'Drive backup failed: {e}')
print(f'\ntotal runtime: {(time.time()-t00)/60:.1f} min')
