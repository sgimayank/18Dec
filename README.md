# 18Dec — WavLM-Large BoW Emotion Recognition Program

Frozen WavLM-Large layer-18 frame embeddings -> GMM bag-of-words -> TF-IDF
-> logistic regression on IEMOCAP (6-class). This README is the program-level
document: canonical recipe, complete results ledger, run instructions.
Hypothesis registry (project root): HYPOTHESES_WavLM_BoW_Dec18.txt.
Method spec for the Fisher analyses: METHODS.md.

================================================================
CANONICAL PIPELINE (validated, LOSO-audited)
================================================================

    WavLM-Large layer 18 frozen frame embeddings
      -> GMM K=4096 shared-full-covariance (seed 42, random init)
      -> soft-posterior histogram encoding (NO precision edit)
      -> log1p TF x nonzero-presence IDF, L2-normalized rows
      -> LogisticRegression C=1.0 class_weight='balanced'

5-fold LOSO at K=4096: WA 55.02 | UA 56.05
July v11-idf reference in identical LOSO conditions: WA 54.20 | UA 54.61
Single-split session-5 reference: WA 57.92 | UA 57.34 (LOSO fold-5 row)

Canonical split (all experiments unless stated): train sessions 1-4,
test session 5. 6-class vocabulary {ang, exc, fru, hap, neu, sad};
7,433 utterances (train 5,810 / test 1,623); 1,330,143 train frames.

================================================================
RESULTS LEDGER — every measurement, with validation status
================================================================

Validation tiers:
  [LOSO]      replicated across session rotations = program-grade evidence
  [SPLIT]     single session-5 split = provisional until rotated
  [NULL]      measured, no effect beyond noise
  [REFUTED]   measured, contradicts the hypothesis

----------------------------------------------------------------
1. THE LOSO AUDIT (h33, complete) — [LOSO]
----------------------------------------------------------------
nz-idf vs v11-idf: nz wins in ALL 10 arm x fold comparisons, mean +0.8 WA.
  The one solidly validated readout upgrade at K=4096.
Metric-edit encoding (the Dec-19 "58.10 crown"): fold deltas
  -0.29/+0.44/-0.19/-0.33/-0.74, mean -0.22 WA. DEFLATED — split-specific
  luck. Pre-registered reading: inconsistent sign => deflate to zero.
Session difficulty dominates: fold WA ranges ~51 (S1) to ~58 (S5) —
  a ~7-point swing, an order of magnitude beyond any readout effect.
  Every single-split number in the literature is mostly split luck.
Open caveat: fold-5 control/nz reads 57.92 vs December canonical 56.32 —
  likely chunk-size numerics (fold GMMs fit at chunk 25k vs original ~97k;
  chaotic EM trajectories). Never resolved; cheap check available.
Fold GMMs checkpointed: Drive h33_loso/gmm_Session{1..5}.pt (~21 MB each).

----------------------------------------------------------------
2. SCALE: K=32768 LOSO (h36, COMPLETE — all 5 folds) — [LOSO] VALIDATED
----------------------------------------------------------------
control/nz per fold: 56.52 / 58.78 / 54.94 / 56.35 / 59.70
  MEAN WA 57.26 / UA 57.43  vs  K=4096 control/nz 55.02 / 56.05
  per-fold deltas: +5.25 / +2.44 / +0.38 / +1.34 / +1.78  (mean +2.24)
  POSITIVE IN ALL 5 FOLDS — the largest validated improvement in
  program history, and it is not close. Gain concentrates in the
  hardest rotation (fold-1 +5.25). H2 resolved: diminishing returns
  per doubling are real, but the cumulative 4k->32k step is worth
  +2.2 WA — triple the pre-experiment estimate.
Fold-5 (canonical split) control/nz at 32k: 59.70 WA / 57.83 UA —
  the strongest single measurement of the program; exceeds the K=4096
  fusion peak (57.49) on the same split. SCALE DOMINATES every
  readout-side intervention ever tested.
control/v11 mean: 56.93/56.55. nz vs v11 at 32k: v11 wins folds 1-2
  (+0.58/+0.22), nz wins folds 3-5 (+0.57/+0.33/+1.54); nz ahead on
  mean (+0.33 WA, +0.88 UA). PARTIAL RETRACTION of the folds-1-3
  inversion claim: no systematic inversion — the nz advantage NARROWS
  at fine resolution (+0.8 at 4k -> +0.3 at 32k) but survives. The
  degeneration mechanism (thin soft mass -> nz document frequencies
  -> uniform) remains the plausible explanation of the narrowing.
  nz-idf stays canonical at both resolutions.

3. CLASS-BALANCED CODEBOOKS — [NULL at BOTH resolutions — chapter CLOSED]
----------------------------------------------------------------
K=4096 LOSO (h34, complete): rep/nz mean 55.11 vs control 55.02
  (signs +/-/-/+/-); syn/nz 54.96. NULL both arms.
K=32768 LOSO (h36, complete): rep-vs-control per fold:
  under nz:  -0.95 / +1.54 / +0.06 / +0.33 / -0.43  (mean +0.11)
  under v11: -1.38 / -0.22 / -1.09 / -0.20 / +0.62  (mean -0.45)
  PRE-REGISTERED VERDICT: INCONSISTENT — positive in only 3/5 under nz,
  negative in 4/5 under v11, magnitudes inside the noise band, and
  internally contradictory (fold-2: +1.54 nz but -0.22 v11 same fold —
  a mechanism cannot depend on idf flavor). Scale-independent NULL:
  class-mass reweighting does not work at ANY granularity.
  hap recall WORSE under rep in all 5 folds at 32k (25/34/18/42/19 vs
  control 36/37/22/46/26) — even 12-14x mass amplification cannot create
  minority ownership. H25 (ownership-vs-mass) survives every test:
  only allocation-by-construction (H-Q2) or information weighting
  (H-Q1) remain as live balancing mechanisms.
  User correction on record: rep's random-repetition sampling injects
  avoidable variance; deterministic fractional weights are the correct
  instrument for any future mass manipulation — though the verdict
  makes one unnecessary.

4. BIGRAM PROBE — order is fully redundant with occupancy [SPLIT, decisive]
----------------------------------------------------------------
RLE-collapsed cluster sequences; median collapsed length 132 (~181 raw
frames — heavy churn at 50fps); vocab 33,401 bigrams (min count 5).
  unigram tf-idf:        WA 57.92 / UA 57.34  (replicates canonical)
  bigram alone:          WA 50.28             (order info is ABUNDANT)
  uni + bi concatenated: WA 57.67             (delta -0.25 vs unigram)
Pre-registered threshold +0.5 not met: positional order adds NOTHING once
occupancy is known — same-information redundancy, not absence of order
information. Kills transformer-over-cluster-IDs at this granularity.
Consistent with the kNN finding: emotion lives in WHERE frames sit on
the manifold, not the ORDER they visit those places.

----------------------------------------------------------------
5. THE kNN NEIGHBORHOOD CHANNEL — [LOSO] VALIDATED, second upgrade in
   program history
----------------------------------------------------------------
Frame-level neighbor voting, zero training: test frame -> k nearest train
frames (cosine) -> vote with neighbor utterance labels, class-base-rate
corrected, same-utterance exclusion for train-side.
Split-level discoveries (session-5): raw cosine/classcorr k=100 votes
  WA 53.23/UA 52.95 with NO training; top-2 76.46%; k-curve monotone
  decreasing (genuine local structure); mahalanobis degenerates at k>=1000.

FUSION LOSO (h39, COMPLETE — the deciding experiment, K=4096):
  mean WA/UA across 5 folds:
    a=0.0  (pure BoW):   54.62/55.49     a=0.35: 55.36/55.93
    a=0.5  (a-priori):   55.82/56.15     a=0.65: 56.14/56.43
    a=1.0  (pure kNN):   53.49/53.29
  per-fold a0.5-minus-a0 deltas: +2.92/+1.10/+0.76/-0.66/+1.91 (mean +1.21)
  per-fold a0.65-minus-a0:       +4.08/+1.54/+1.15/-1.46/+2.28 (mean +1.52)
  PRE-REGISTERED VERDICT: interior alpha beats BOTH endpoints in 4/5
  folds (fold-4 exception, where low-alpha is best) — COMPLEMENTARITY IS
  SESSION-ROBUST. Second validated upgrade in program history.
  User's session-dependent-alpha hypothesis partially confirmed: best
  alpha 0.65 in folds 1/2/3/5 but 0.35 in fold 4; the a-priori center
  a=0.5 retains +1.2 mean, so the validation does not depend on tuning.
  Caveat: h33 fold-GMM checkpoints absent on the run account, GMMs refit
  per fold — absolute a0 mean (54.62) sits below h33 canonical (55.02)
  by fit jitter; all within-fold comparisons remain exact (same encode).
  Fold-4 negative delta (-0.66/-1.46): complementarity is strong in
  4 rotations, absent in one — honest upper bound, not uniform physics.

THE UNEXPECTED RESULT — knn6+MLP validated LOSO:
    knn6+MLP mean WA/UA: 56.27/54.17 — folds 57.17/57.23/54.24/55.42/57.30
  A SIX-DIMENSIONAL nonparametric channel (pooled vote shares) through a
  tiny MLP BEATS every BoW-fusion row at K=4096 on WA — including its
  own fusion family — and nearly matches even the K=32768 full pipeline
  (57.26). Fold-1 (hardest rotation): 57.17 vs best fusion 54.33.
  Cost: UA 54.17 vs fusion 56.43 — raw-vote fusion carries minority-class
  balance the MLP channel lacks. Program implication: nonlinear readout
  on nonparametric neighborhood evidence is a first-class channel in its
  own right; the obvious untested v2 is fusing BoW with knn6+MLP
  posteriors instead of raw votes, and the composite endgame is
  K32k-BoW + knn channel (orthogonal levers: scale + locality).

6. GEOMETRY-OF-CLUSTERS PROBES [SPLIT]
----------------------------------------------------------------
Per-dimension Fisher pruning (K=4096): full 55.87 | 341 dims 56.88 |
  170 dims 56.58 | 85 dims 55.11. Pruning null-to-harmful; holography
  quantified (~1/3 of dimensions carry independent-ish Fisher bits).
k-median emotion representatives: full vocab 55.31 | k=1 50.50 | k=4 54.22.
  Clusters are acoustic clouds; per-class median positions are lossy.
Speaker-centering (mean removal): 52.37 vs control 55.87 — REMOVING the
  speaker mean destroys emotion information (entanglement is load-bearing).

----------------------------------------------------------------
7. THE DECEMBER AUDIT ARC (Dec 18-19, all in registry)
----------------------------------------------------------------
  - input reweighting is a mathematical NO-OP in shared-full-covariance
    GMM (exact absorption); correct injection = precision-matrix editing
    at encoding time — but that edit does NOT survive LOSO (ledger item 1)
  - emotion information holographic at every level (dims, clusters),
    speaker-entangled but speaker-universal in organization
  - depth inverts visibility vs usability (H22): L6 triple the Fisher
    signal of L18 but worst accuracy; L18 wins by speaker subtraction
  - +-1.6 WA swings from idf implementation details: noise floor is
    chaos-driven; small single-run deltas mean nothing
  - temporal occupancy-change carries real signal (40% WA) but is
    redundant and calibration-fragile; positional order adds nothing
  - every readout-side intervention caps under +2 WA; strong pushes
    destroy — the frozen static representation is near fully harvested
    AT THIS RESOLUTION (scale is the exception — ledger item 2)

----------------------------------------------------------------
8. DESIGNED, NOT YET BUILT (the H-Q series — see registry)
----------------------------------------------------------------
  H-Q1 information-weighted fitting: weight frames in the GMM fit by
       per-frame emotion information (kNN vote confidence, leakage-exact)
  H-Q2 guaranteed allocation: per-class sub-codebooks concatenated —
       ownership by construction, not mass (systematic version of H8)
  H-Q3 duration normalization (H9): weight frames by 1/utterance-length

================================================================
IN FLIGHT / STATUS UNKNOWN
================================================================
    layer scan L16/17/19/20 (h30_layerhood) — never reported
  bestk_experiment.py K=32768 single split (L4 instance) — never reported

================================================================
MEASUREMENT DISCIPLINE (the program's rules)
================================================================
  - pre-registration: readings written before results land
  - noise band: ~+-1.6-2 WA for single-split implementation perturbations;
    single deltas inside the band mean nothing
  - inconsistent sign across folds => deflate to zero
  - single-split results are provisional until LOSO
  - zero-noise comparisons (same fit, same seed, same encode) are the only
    exact measurements; cross-fit comparisons carry EM trajectory jitter
  - random-repetition sampling injects avoidable variance — fractional
    deterministic weighting is the correct instrument (user correction,
    Dec-21); multi-seed averaging for final claims pending implementation

================================================================
RUN INSTRUCTIONS (Colab)
================================================================

Fresh-instance validated sequence — Drive mount MUST be in the notebook
cell, not inside !python:

    import os
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists("/content/h20_repo"):
        !git clone https://github.com/sgimayank/18Dec.git /content/h20_repo
    else:
        !git -C /content/h20_repo pull --ff-only
    %cd /content/h20_repo
    !python <script.py>     # per experiment below

Data bootstrap (automatic in every experiment script): own-Drive layer18
zips at My Drive/wavlmLarge_results/multi_layer_embeddings/layer18/
-> fallback layer18x -> fallback public gdown links. Per-session file
gates: 1819/1811/2136/2103/2170. DO NOT delete multi_layer_embeddings —
sole copies; the public share links point at them.

Per-script purpose:

  setup_data.py             Drive, layer-18 download/extract, ground truth
  build_index.py            utterance index + duration groups
  fisher_analysis.py        H20 Fisher spectra (CPU)
  journal_analysis.py       publication figures/tables bundle (CPU)
  layerwise_fisher.py       cross-layer Fisher, layers 6/12/24 (CPU, ~24GB)
  reweight_experiment.py    H21 v1 historical (no-op math, archival)
  reweight_seeds.py         multi-seed replication harness
  metric_edit_experiment.py H21 redux eval-time precision edit (archival)
  metric_train_experiment.py H21 v3 train-time edit (archival)
  speaker_center_experiment.py  speaker-mean-removal causal test
  validation_experiment.py  canonical pipeline reproduction check
  loso_experiment.py / run_loso.py   5-fold LOSO harness (h33)
  balance_loso_experiment.py    K=4096 balancing LOSO (h34)
  balance32k_loso.py          K=32768 balance+scale LOSO (h36) ~5-8h A100
  bigram_probe.py           order-redundancy probe (h35)
  knn_probe.py              raw neighbor-vote information measurement (h37)
  knn_fusion_experiment.py  top-2 + MLP probe + alpha-curve fusion
  fusion_loso.py            THE deciding fusion validation, 5-fold
  bestk_experiment.py       K=32768 single-split scaling probe
  layerwise_accuracy.py     H22 per-layer frozen-pipeline accuracy
  layerwise_neighborhood.py layerwise Fisher neighborhood structure
  cluster_probe.py / cluster_theater_profile.py / theater_weighting_experiment.py
                            H8-theater diagnostics lineage
  combine_experiment.py / stacking_idf_audit.py / temporal_probe_experiment.py
                            December readout-combination audits

Drive checkpoints (do not delete):
  h33_loso/gmm_Session*.pt           fold GMMs K=4096 (reused by fusion_loso)
  h34_balance/gmm_*.pt               balanced fold GMMs K=4096
  h25_temporal/gmm_control_k4096.pt  canonical session-split GMM
  h35_bigram/encoding_cache.npz      bigram+unigram encodings (one account)
  h37_knn/                           kNN vote caches
  h36_balance32k/                    K=32768 fold GMMs + results (resumable)
  h20_outputs/utterance_index.pkl    utterance index
