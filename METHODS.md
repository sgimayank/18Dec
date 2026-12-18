# METHODS — H20 Fisher Dimension Analysis (exact specification)

This document records the exact methods so results are reproducible and
interpretation decisions are explicit. Where the researcher's instruction
was ambiguous, the chosen interpretation is marked **[DECISION]** with its
rationale — correct it and rerun if a different reading was intended.

---

## 1. Data

- **Embeddings**: WavLM-Large **layer 18** frame-level hidden states,
  1024-dim, 50 fps (one vector per 20ms frame), one `.npy` per utterance,
  shape `[T, 1024]` float32.
  Source: Google Drive `My Drive/wavlmLarge_results/multi_layer_embeddings/layer18/layer18_Session{1-5}.zip`.
  **WARNING**: the gdown file IDs circulated in the July `setup_colab.py`
  are the *original* extraction = `last_hidden_state` = **layer 24**. Do not
  use them for this project.
- **Labels**: DialogueGCN `IEMOCAP_features.pkl` (same source as the July
  pipeline), filtered to the 6-class vocabulary `hap sad neu ang exc fru`.
- **Split**: Sessions 1–4 = train, Session 5 = test. **All primary Fisher
  outputs use train only.** Test-set spectra are computed in a separate,
  clearly labeled pass purely for later comparison — never for selection.

## 2. Utterance index (`utterance_index.pkl`)

One row per utterance, columns in this order:

| # | column | meaning |
|---|--------|---------|
| 1 | `utterance_id` | file stem / GT id, e.g. `Ses01F_impro01_M001` |
| 2 | `emotion` | annotator label (6-class abbreviations) |
| 3 | `speaker_id` | `Ses<NN>_<M/F>` — see below |
| 4 | `session` | Session1..Session5 |
| 5 | `split` | train / test |
| 6 | `num_frames` | T, read from the `.npy` header (mmap, no full load) |
| 7 | `duration_sec` | `num_frames / 50` |
| 8 | `npy_path` | absolute path |
| 9 | `group_id` | assigned in §3 |

**[DECISION] index richer than requested**: the researcher asked for a
2-column pickle (utterance, emotion). Extra columns are appended *after*
those two because speaker/session/duration are required by every downstream
slice; the first two columns remain exactly as requested.

**Speaker identity**: IEMOCAP has exactly one male and one female speaker
per session. In `Ses01F_impro01_M001`, the final token's first letter (`M`)
is the *turn* speaker's gender, so `speaker_id = Ses01_M` uniquely identifies
one of the 10 speakers. (The `F` in `Ses01F` is a dialogue-level tag, not the
speaker.)

## 3. Duration grouping (exact algorithm)

**[DECISION] groups are cross-emotion duration strata, NOT per-emotion
partitions.** Rationale: (a) the researcher asked for *groupwise ×
emotionwise* evaluation — impossible inside single-emotion groups, since
Fisher needs ≥2 emotions present; (b) parallel work units must be
cost-balanced, and cost scales with frames ≈ duration. Sorting the pooled
list by duration satisfies both. If per-emotion grouping was intended, the
groupwise Fisher slice is meaningless and should be dropped.

Algorithm (in `build_index.py`):

1. Pool all 6-class utterances, sort by `duration_sec` ascending.
2. Greedy sweep: open a group at the first unassigned utterance; keep
   appending the next utterances while **both**:
   - group size < **14**, and
   - `duration(candidate) ≤ 1.5 × duration(first member of the group)`.
3. Tail pass: any group with < **6** members is merged into the previous
   group when the merged size stays ≤ 14; otherwise it is kept and flagged
   `underfull=True`.
4. Recorded per group (`utterance_groups.pkl`): `group_id`, `n_utts`,
   `dur_min`, `dur_median`, `dur_max`, `dur_spread_ratio`, `underfull`.

Result: 6–14 utterances per group (except rare flagged tails), duration
spread inside a group typically ≤ 1.5×, group ordering by construction is
the duration ordering.

## 4. Fisher statistic (exact definition)

Frames are weakly labeled: every frame inherits its utterance's emotion
label. For dimension `d`, treating frames as samples grouped by emotion
(one-way ANOVA F-ratio):

```
mean_e[d]  = mean of x_d over frames of emotion e
SSW[d]     = Σ_e Σ_{x∈e} (x_d − mean_e[d])²          within-emotion
SSB[d]     = Σ_e n_e (mean_e[d] − grand[d])²          between-emotion
F_d        = [SSB/(E−1)] / [SSW/(N−E)]                E=6 emotions
```

Computed exactly via sufficient statistics per emotion cell
`(n, Σx, Σx²)`, which merge additively across workers — no approximation.

**Interpretation guardrails:**
- F is a *univariate* score per dimension. High F ⇒ the dimension is stable
  within emotions and shifts between them. It says nothing about redundancy
  (two high-F dimensions may carry the same information) nor about
  interactions. Dimension *combinations* are a separate (LDA-style) question.
- Weak labeling dilutes but does not bias the ranking in expectation:
  non-emotional frames inflate within-emotion variance roughly uniformly
  across emotions, shrinking all F values but preserving order.
- An emotion cell must contribute ≥ **200 frames** to enter a slice's
  computation (`MIN_CELL_FRAMES`), guarding against noise-dominated cells.

## 5. Analysis slices

All slices are computed in a **single parallel pass** over the data:

| slice | unit of emotion-grouping | question it answers |
|-------|--------------------------|---------------------|
| `global` | all train frames | which dimensions carry emotion overall (primary) |
| `per_speaker` | frames of one speaker | are the same dimensions emotional for every speaker? (supports/falsifies H18 universality; measured by mean pairwise Spearman rank correlation of the per-speaker F spectra) |
| `per_group` | frames of one duration group | exploratory duration-dependence (noisy — groups are small) |
| `per_chunk` | frames in utterance-third 1/2/3 | does emotional information live in different dimensions at the beginning/middle/end of utterances? (**[DECISION]** "chunkwise" = within-utterance temporal thirds) |
| `per_band` | groups merged into 8 duration bands | stabler version of per_group: does the emotion spectrum change with utterance duration? |
| `test` slice | Session 5, all the same cuts | comparison only — clearly labeled, never used for selection |

**Band construction**: groups ordered by `dur_median`, divided into 8
consecutive equal-count blocks (leftovers into the last band). Band emotion
cells = exact sums of member groups' cells.

## 6. Parallelization

- Work unit = one group (6–14 similar-duration utterances ⇒ balanced cost).
- `multiprocessing.Pool`, `workers = min(cpu_count, 8)`; `imap_unordered`
  with `chunksize=4`.
- Workers load `.npy` files and return only compact accumulators
  (a few KB per group) — memory-flat, exact reduction on the master.
- The work unit assignment is by *duration stratum*, not by
  speaker×emotion cell **[DECISION]**: speaker×emotion cells are wildly
  imbalanced (frustration cells are several× larger than happy cells), so
  cell-based workers would straggle. Duration groups cost almost identically.
  Nothing is lost statistically — sufficient statistics merge additively
  regardless of how the data was partitioned.

## 7. Outputs

`/content/h20_outputs/`:
- `utterance_index.pkl`, `utterance_groups.pkl` — §2, §3
- `fisher_results.pkl` — dict with keys `train`/`test`, each containing
  `global_F` [1024], `global_details` (emotion means, variances, N),
  `per_speaker`, `per_group`, `per_chunk`, `per_band`, plus
  `speaker_consistency` and `meta`.

Reading guide for first inspection:
1. `global_F` spectrum shape — a few isolated peaks vs broad ridge tells
   whether emotion is concentrated in few dimensions or spread.
2. Speaker consistency — high mean Spearman ⇒ dimensions are universal;
   low ⇒ speaker-personal (then H18 stitching is *required*, not optional).
3. Chunk comparison — if chunk spectra are near-identical, position doesn't
   matter; if chunk 3 (utterance ends) dominates, emotional peaks are late.
4. Band comparison — if short-utterance bands lose the spectrum, the
   duration confound is real and must enter the weighting design (H9).

---

## 8. v2 additions (post-audit revision, 18 Dec)

### 8.1 What changed and why

| change | motivation |
|--------|------------|
| per-utterance sufficient statistics `(n, sum, sumsq)` collected in the parallel pass and saved as `utterance_stats_{split}.npz` | enables all inferential analyses in-memory without re-reading embeddings; also a reusable asset for H17/H18 and future work |
| split-aware grouping (`train_gNNNN` / `test_gNNNN`) | removes the minor train/test coupling where test durations influenced the pooled grouping partition |
| test-split top-20 no longer printed to stdout | leakage hygiene — test spectra are stored but inspection is deferred until the design is frozen |
| loader failure counters printed | a systematic load failure can no longer shrink the dataset silently |
| outputs backed up to `My Drive/h20_outputs/` | Colab runtime disconnects no longer lose the 25-minute run |
| tail-merged groups that violate the 1.5x duration rule now flagged `spread_broken` | honest bookkeeping |

### 8.2 The H20 test proper (previously missing)

H20 claims *variance is not relevance*. Testing it requires comparing the two
rankings directly:

- `var_total[d]` = total frame-level variance of dimension d (the criterion a
  PCA/variance-based ranking would use)
- `F[d]` = Fisher ratio
- reported: **Spearman(var_total, F)** over all 1024 dims, and the **overlap
  between top-k by variance and top-k by F** for k in {20, 50, 100}.
- interpretation: low correlation + small overlap => the variance ranking and
  the relevance ranking are different orderings => H20 supported. High
  correlation => variance-based dimension selection would have been
  sufficient and the Fisher machinery adds nothing (negative result for H20,
  still informative).

### 8.3 Permutation null

- 20 utterance-level label permutations: emotion labels are shuffled ACROSS
  UTTERANCES (never across frames), preserving class sizes, utterance
  structure, autocorrelation, and the duration distribution — everything
  except the emotion-frame link.
- reported per dimension: pointwise null mean/std/95th percentile, z-score of
  observed F; count of dims above pointwise 95%.
- **max-statistic null**: the distribution of each permutation's SPECTRUM
  MAXIMUM. Its 95th percentile is the threshold a dimension must cross to be
  significant while testing 1024 dimensions simultaneously (family-wise
  correction). This is the number to quote first.
- note: because the null inherits the same frame pseudo-replication as the
  observed statistic, the comparison is fair even though raw F magnitudes
  are inflated by autocorrelation.

### 8.4 Split-half reliability

- 10 random half-splits of train utterances; Spearman correlation between
  the two independently computed F spectra; mean +/- std reported.
- interpretation: near +1 => spectrum is reproducible signal; near 0 => the
  spectrum is estimation noise and no downstream conclusion survives.
- caveat: Spearman over all 1024 dims is dominated by the noise bulk; a
  moderately positive value with a sharply peaked spectrum can still mean
  the peak is stable.

### 8.5 Utterance-pooled robustness (duration confound)

- recomputes Fisher with each UTTERANCE as one observation (its mean vector):
  frame count no longer inflates weight, breaking the duration-weighting
  confound flagged in the audit.
- reported: Spearman(frame-level F, utterance-level F) and top-20 overlap.
- interpretation: high agreement => top dimensions are not a duration
  artifact. Disagreement => the frame-level spectrum partly reflects
  duration/emotion correlation and the utterance-level ranking is the
  trustworthy one.

### 8.6 Speaker-consistency null baseline

- the mean pairwise Spearman of per-speaker F spectra is now accompanied by
  a permutation baseline (same computation on shuffled labels): some
  cross-speaker agreement is expected trivially from shared variance
  structure; only agreement EXCEEDING the null's 95th percentile is evidence
  for speaker-independent emotion dimensions (H18-relevant).
- caveat unchanged: speaker and session are perfectly confounded in IEMOCAP
  (one speaker pair per session), so "speaker-independence" here is equally
  "session-independence".

### 8.7 Smoke-test validation performed before pushing v2

On synthetic data (5 planted signal dims, one noise dim inflated 25x in
variance, 300 pseudo-utterances):
- Fisher ranked the 5 signal dims at ~170,000 and the inflated noise dim at 0.85
- the max-statistic permutation null flagged EXACTLY the 5 planted dims
- speaker-consistency null correctly showed no excess agreement when none
  was planted

---

## 10. H21 reweight experiment — Fisher-weighted geometry (reweight_experiment.py)

### Question
Does reweighting embedding dimensions by their Fisher importance BEFORE
clustering improve the downstream GMM-BoW pipeline accuracy?

### Exact design
- Weight vector: `w_d = (eta2_d)^alpha`, normalized to mean-square 1
  (`sum(w²) = 1024`) so overall vector scale — and therefore covariance
  magnitudes and all numerical hyperparameters — stays comparable across
  arms. Only RELATIVE weights matter geometrically.
- eta2 source: computed from `utterance_stats_train.npz` (train-only,
  leakage-safe). Two variants compared: utterance-level (duration-neutral,
  primary) and frame-level.
- Arms:

| arm | weight source | alpha | role |
|-----|--------------|-------|------|
| A0 | utterance | 0.0 | CONTROL — uniform weights = exact baseline replication |
| A1 | utterance | 0.5 | gentle reweighting |
| A2 | utterance | 1.0 | strong reweighting |
| A3 | utterance | 2.0 | very strong — expected to over-amplify (registered prediction P2) |
| A4 | frame | 1.0 | weight-source comparison |

- Pipeline: VERBATIM July v11 math (TorchGMMv3 tied full covariance,
  eigenvalue-clipped M-step, x-transpose-Sigma-inverse-mu bug fix included;
  log1p TF-IDF, presence threshold 0.5, train-only smoothed IDF, L2 rows;
  sklearn LR C=1.0 class_weight=balanced). K=4096, random init, EM 25 iters,
  ALL train frames, train S1-4 / test S5. Seed 42 everywhere.
- Baseline to beat: WA 57.36% / UA 55.85% (validated July number at this
  exact configuration). A0 replicates it — deviation of A0 from 57.36 is the
  replication-validity check.
- Pre-registered predictions: P1 hap/exc recall improves first if the idea
  works; P2 alpha=2 hurts; P3 expected positive gain +1..+3 WA;
  P4 no effect at any alpha = strong negative result (geometry was never
  the bottleneck).

### Memory design (two-pass, bounded)
Train utterances are loaded into one preallocated slab (frame counts known
from the index — no concatenation copies), GMM is fit, train rows are
encoded directly from slab slices, slab is freed, THEN test utterances are
loaded/encoded. Peak RAM ≈ slab (5.4 GB) + small temporaries — safe even on
12 GB runtimes, trivially safe on the 53 GB target runtime.

### Checkpointing
Results pickle is rewritten after EVERY arm, so a crash mid-sweep loses at
most the in-flight arm. Everything backs up to Drive/h21_reweight.

### Pre-run validation performed locally
- weight math: alpha=0 returns exactly ones; mean-square normalized to 1
- TorchGMMv3 CPU smoke test: log-likelihood monotonically increases and
  converges on synthetic 3-cluster data; posteriors row-normalized and
  sharp on cluster members; tfidf rows L2-normalized
