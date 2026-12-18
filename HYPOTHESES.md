================================================================================
HYPOTHESIS MAP — WavLM BoW Emotion Recognition Research
================================================================================
Created: 18 Dec 2026
Location: C:\18_Dec_WavLM_BoW\HYPOTHESES_WavLM_BoW_Dec18.txt

PURPOSE:
This file collects every hypothesis discussed in the Dec 18 research
conversation, broken down ONE BY ONE (not mixed). For each hypothesis:

  COLUMN A — MY WORDS (layman, as stated/paraphrased by me, the researcher)
  COLUMN B — WHAT IT MEANS (technical decoding of the intent)
  COLUMN C — TECH SUGGESTION (concrete method / experiment / verdict)

Each hypothesis also carries a STATUS tag:
  [UNTESTED]            never run
  [PARTIALLY VALIDATED] some evidence exists, not conclusive
  [VALIDATED]           measured evidence in existing logs
  [REFUTED]             evidence against it exists

================================================================================
H1. WHAT ARE THE CLUSTERS ACTUALLY ENCODING?
================================================================================

COLUMN A — MY WORDS:
  "What is happening inside this system? Are the clusters encoding emotion
  information, or are they encoding phonetics and lexical things? At this
  magnitude of K and at such short frames, what could actually be happening?"

COLUMN B — WHAT IT MEANS:
  Question about the representation content of GMM components over WavLM-Large
  L18 frame embeddings: phonetic states vs emotional states vs speaker states,
  and the mechanism by which the pipeline achieves emotion recognition.

COLUMN C — TECH SUGGESTION / ANSWER SO FAR:
  Already largely answered by existing diagnostics:
  - Clusters are PHONETIC MICRO-STATES modulated by voice quality
    (mean cluster emotion purity only 0.43 at K=4096).
  - Emotion acts as a DISTRIBUTION SHIFT over clusters, not ownership:
    anger/fru occupy tense-phonation regions, sad occupies breathy low-energy
    regions. The histogram IS the feature.
  - fru owns 46.6% of clusters (acoustically diverse), hap starved at 2.7%
    (no distinct acoustic territory).
  - L18 frames are contextually enriched (18 transformer layers, ~200ms
    syllable-rate autocorrelation) — the "frame-level" model is secretly a
    short-segment model.

  STATUS: [VALIDATED] — settled, well-evidenced.

================================================================================
H2. K-SCALING DIMINISHING RETURNS
================================================================================

COLUMN A — MY WORDS:
  "K=65k is going to give at max a 1% upgrade, not a game changer, I believe."

COLUMN B — WHAT IT MEANS:
  Hypothesis: accuracy gain per doubling of K follows a diminishing/logarithmic
  curve; the marginal utility of K beyond 32768 is small enough to not justify
  compute; the representational bottleneck lies elsewhere.

COLUMN C — TECH SUGGESTION / ANSWER SO FAR:
  Supported by measurements: +1–1.5 WA per doubling early, shrinking to
  +0.37 WA going 16K→32K. Recommendation: deprioritize pure K scaling;
  invest in mechanism changes (allocation, covariance structure) instead.
  K=65536 remains a cheap (~35 min L4) confirmatory run if wanted, but is
  not a research priority.

  STATUS: [PARTIALLY VALIDATED] — trend strongly suggested, endpoint unmeasured.

================================================================================
H3. BLOCK-TIED COVARIANCE
================================================================================

COLUMN A — MY WORDS:
  "I see some interest in block-tied covariance matrix. I could experiment at
  K=4k and then scale once the preliminary results are out."

COLUMN B — WHAT IT MEANS:
  Hypothesis: the single shared (tied) full covariance is a mis-specified
  geometry — per-cluster covariances genuinely differ — so grouping clusters
  into G super-clusters, each with its own covariance (block-tied), should
  correct Mahalanobis distortions and improve posterior quality, hence accuracy.

COLUMN C — TECH SUGGESTION:
  Evidence FOR: mean relative Frobenius deviation of per-cluster covariances
  vs tied ≈ 2.2; 100% of clusters deviate >10%; covariances differ by emotion.
  Evidence AGAINST: pipeline insensitive to posterior quality (temperature
  ±0.5 WA; hard-vs-soft VQ +0.18); bottleneck appears downstream.
  Predicted benefit: ~40% chance +0.5–1.5 WA, ~35% ~0, ~15% +2+, ~10% negative.

  Cheap derisk probe BEFORE building full EM (~1 hour):
  reuse existing K=4096 GMM, hard-assign frames, group into G=64
  super-clusters, estimate per-group Sigma, RE-ENCODE ONLY with block-tied
  Mahalanobis, compare vs 57.36% WA baseline. Build full EM only if the
  eval-only probe shows >= +1 WA. Canary metric: hap recall.

  STATUS: [UNTESTED] — analysis done, code never written.

================================================================================
H4. KINDS OF ANGER — EMOTION SUBTYPES EXIST
================================================================================

COLUMN A — MY WORDS:
  "Once we map frames into clusters, did we try to find emotional centroids,
  or maybe different kinds of anger? I remember thinking of all this but not
  sure what output came."

COLUMN B — WHAT IT MEANS:
  Hypothesis: an emotion label (e.g. anger) is not monolithic — it decomposes
  into acoustic subtypes (hot anger vs cold anger); clustering within an
  emotion should reveal these modes. Related: emotion centroids in embedding
  space.

COLUMN C — TECH SUGGESTION:
  What was already tried: emotion centroids computed (separable as means, but
  only 5.7% of happy frames nearest their own centroid — means lie);
  attention-profile clustering failed (NMI 0.05, anger never dominates a
  cluster, always mixed with fru); experiment2e_hierarchical_states_v1.py
  written but apparently NEVER RUN.
  Proposed model: TIED-MIXTURE (semi-continuous) Gaussian model — shared means
  {mu_k} + per-emotion weights w_{e,k}; anger subtypes = multiple modes in
  w_{ang,·}. Build levels: Level 0 probe (~150 lines, cluster whitened means
  of anger-pure GMM components, runnable immediately), Level 1 semi-supervised
  joint GMM, Level 2 fitted per-emotion weights.
  WARNING: anger may not have clean subtypes in this representation;
  a negative result is itself publishable.

  STATUS: [UNTESTED] in cluster/component space (failed only in attention space).

================================================================================
H5. WEAKLY-LABELED FRAMES — NOT ALL 1000 FRAMES ARE THE EMOTION
================================================================================

COLUMN A — MY WORDS:
  "We don't say that all the 1000 frames in 20 sec speech are of the same
  emotion (though it seems so). Can we put some kind of loss function like in
  MLP which pulls similar frames closer and pushes dissimilar frames away?"

COLUMN B — WHAT IT MEANS:
  Hypothesis: frame-level emotion is sparse within an utterance; treating the
  utterance label as every frame's label is a lie. Weakly-supervised /
  contrastive representation learning should reshape embedding geometry so
  that emotion-bearing frames attract and non-emotional or cross-emotion
  frames separate — without needing per-frame labels.

COLUMN C — TECH SUGGESTION:
  This is CONTRASTIVE LEARNING + weak supervision. IMPORTANT: two versions
  were already built in July — experiment5_discriminative_softvq.py
  (end-to-end Gumbel-Softmax codebook shaped by emotion labels) and
  experiment6_contrastive_pretraining.py (CPC-style InfoNCE). Results were
  saved to GOOGLE DRIVE, not local disk — FIRST ACTION: check
  My Drive/wavlmLarge_results/experiment5_discriminative_softvq/ before
  reinventing.
  The key design question: what counts as a "similar" pair?
   (a) same utterance — teaches speaker/recording, wrong target;
   (b) same emotion different utterance — right target but many lie-pairs;
   (c) BOOTSTRAP: use current model to pick confident emotion-bearing frames,
       iterate. Version (c) is the smart one.
  Cheap modern test: train a small 2-layer projection network with the
  bootstrap pairing rule on frozen WavLM frames, then run the EXACT SAME
  GMM-BoW pipeline in projected space — isolates the geometry gain.
  Risk: IEMOCAP is tiny (7,433 utts) for neural training; fragile learned
  methods often lose to crude robust ones here.

  STATUS: [PARTIALLY VALIDATED] — implemented in July; outcomes unknown
  (results on Drive, unchecked).

================================================================================
H6. NON-LINEAR ALLOCATION — LET THE SYSTEM DECIDE WHICH FRAMES COUNT
================================================================================

COLUMN A — MY WORDS:
  "Or some probability distribution which gives a non-linear spread of
  allocation, or some way in which there is a greater incentive for
  happy utterance frames to stick with each other."

COLUMN B — WHAT IT MEANS:
  Two intertwined hypotheses:
  (1) Frame weighting should be non-uniform and learned, not equal —
      importance weighting / attention pooling over frames.
  (2) Temporal cohesion: frames of the same utterance (and neighbors in time)
      should be encouraged to land in the same or nearby clusters —
      smoothness prior over assignments.

COLUMN C — TECH SUGGESTION:
  (1) = multiple-instance learning (MIL) attention pooling: the utterance is
      a bag; only the bag carries the label; the model learns per-frame
      importance. CAUTION from own data: raw WavLM attention measures
      TYPICALITY (clear speech), not emotionality — attention rollout Aug 17
      work mostly failed for this reason. Learned importance (supervised by
      the bag label) is different from borrowed attention weights.
  (2) = temporal smoothness regularization / segment-level pooling. CAUTION:
      segmented encoding already FAILED in past experiments — the temporal
      average is itself the feature; hard segmentation destroys it.
      Soft neighbor smoothness (penalty, not hard segments) is untested.

  STATUS: [PARTIALLY VALIDATED — mostly negative evidence for naive versions]

================================================================================
H7. SPEAKER-STRIPPED ASSUMPTION
================================================================================

COLUMN A — MY WORDS:
  "Let's assume that the speaker info has been stripped off by WavLM itself..."

COLUMN B — WHAT IT MEANS:
  Working assumption (not belief): that WavLM-Large L18 embeddings are
  speaker-invariant, so downstream clustering need not worry about speaker
  confounding.

COLUMN C — TECH SUGGESTION:
  FALSE as stated — middle layers of WavLM carry MORE speaker texture than
  final layers; speaker information is present at L18. But the assumption is
  testable and partially correctable: (a) measure speaker-clustering of the
  K=4096 components (quick probe: speaker purity of clusters); (b) per-speaker
  normalization/baseline (Aug 8 project direction); (c) balance the GMM fit
  by speaker as well as emotion so no single voice dominates seat allocation.
  Keep this as an explicit caveat in ALL downstream experiments.

  STATUS: [REFUTED as an assumption — speaker info IS present; mitigation untested]

================================================================================
H8. THEATER RESERVATION — GUARANTEED CLUSTER SPACE PER EMOTION
================================================================================

COLUMN A — MY WORDS:
  "Setting up reserved cluster space so that the large number of
  neutral-coloured people don't randomly occupy the seats in the theater,
  leaving little scope for minority-numbered excitement-frames to find a
  cluster of their own. Feed angry frames first, then sad, ensure one-sixth
  free space when the next emotion comes."

COLUMN B — WHAT IT MEANS:
  Hypothesis: the GMM allocates components proportional to data mass
  (mechanism M1), so majority emotions (neu/fru) monopolize the codebook and
  minorities (hap/exc/sur) get diluted into shared components. A
  class-conditional balanced codebook — fitting K_e components per emotion
  separately and concatenating — guarantees representational capacity per
  class and should lift minority-class recall without hurting overall accuracy.

COLUMN C — TECH SUGGESTION:
  STRONG PRIOR EVIDENCE: surprise ×5 oversampling (forced allocation) created
  607 surprise-pure components, gave best 7-class WA (57.62%), best F1-macro,
  surprise precision 27%→60%, AND happy improved untouched (F1 21.1→27.0) —
  proving contamination is real and de-crowding helps bystanders.
  Refinement over equal sixths: emotions differ in intrinsic acoustic
  diversity (fru naturally sprawls, sad is compact). Rule: guaranteed MINIMUM
  per emotion + free-market remainder (e.g., 60% reserved equally, 40%
  competitive) — or allocate by the saturation table (see H11).
  Concrete build: per-emotion k-means init (K/6 each), concatenate into one
  [K,1024] codebook, shared tied covariance, then joint EM with free
  competition. Baseline to beat: 57.36% WA at K=4096/L18.

  STATUS: [PARTIALLY VALIDATED] — mechanism proven for one minority;
  full systematic version untested.

================================================================================
H9. DURATION IMBALANCE — LONG UTTERANCES SHOULDN'T VOTE MORE
================================================================================

COLUMN A — MY WORDS:
  "A longer length of neutral sequence is likely to get many more frames
  compared to short excitement speech — the crowded frames occupy the whole
  space so much that the weaker ones get no chance and get diluted."

COLUMN B — WHAT IT MEANS:
  Hypothesis: frame-count-weighted fitting confounds emotion representation
  with utterance length; longer utterances (and longer-duration emotions like
  neutral/sad) dominate the GMM fit and the occupancy statistics regardless
  of their per-frame informativeness.

COLUMN C — TECH SUGGESTION:
  This is a SAMPLE-WEIGHTING correction: weight each utterance's frames by
  1/(utterance frame count) in the GMM fit — every utterance casts the same
  total vote. Alternatively fixed-count frame sampling per utterance.
  NEVER RUN in any past experiment — genuinely novel, cheap to implement
  (weights vector in the E/M steps). Can be tested standalone at K=4096 in
  minutes. Worth isolating as its own arm in the experiment matrix because
  it is cleanly separable from the class-imbalance correction.

  STATUS: [UNTESTED] — no evidence either way; high value-to-cost ratio.

================================================================================
H10. COMPACT-CORE TRIMMING — REMOVE WIDELY SPREAD FRAMES
================================================================================

COLUMN A — MY WORDS:
  "Then remove the widely spread frames, leave the compactly packed frames —
  do some cleanup of distorted frames."

COLUMN B — WHAT IT MEANS:
  Hypothesis: outlier/scattered frames (noise, silence, breaths, artifacts)
  distort cluster placement and waste capacity; density-trimming before
  clustering yields cleaner, more emotion-pure clusters.

COLUMN C — TECH SUGGESTION:
  DOUBLE-EDGED: scattered frames are a mixture of (a) true junk —
  silence/noise/non-speech — and (b) rare but informative emotional events
  (pitch breaks, creak, strained laughter) whose very rarity makes them
  discriminative. Aggressive density trimming removes the evidence.
  Safe version: trim only NON-SPEECH frames (energy/VAD-based); never trim by
  neighborhood density alone. Safer still: DOWN-WEIGHT rather than delete
  (connects to H6 soft allocation). The existing singleton/garbage clusters
  already soak up much of this junk naturally — measure before cutting.

  STATUS: [UNTESTED — risk of harm assessed as real; only the VAD-safe
  variant is recommended]

================================================================================
H11. WITHIN-EMOTION SATURATION — COUNTING THE NATURAL TYPES
================================================================================

COLUMN A — MY WORDS:
  "First let's cluster the same emotions. This will give us valuable
  information of how densely or how scarcely the frames cluster within
  itself. Maybe a number will come — when we increase clustering but the
  clusters remain mostly empty and similar frames still group together?
  There could be 100 different types of sad but only 20 types of excitement."

COLUMN B — WHAT IT MEANS:
  Hypothesis: each emotion has an intrinsic number of acoustic sub-states;
  a within-emotion K-sweep exhibits saturation (new clusters empty or
  redundant beyond some K*); K* differs per emotion and SHOULD DRIVE the
  per-emotion codebook allocation (rather than equal sixths).

COLUMN C — TECH SUGGESTION:
  Valid design — this is model selection / intrinsic-dimensionality
  estimation per class. Two known traps:
   TRAP A: measured diversity mixes phonetic variety with emotional variety —
     fine for allocation purposes, wrong if interpreted as "types of sadness".
   TRAP B: duration confound — longer emotions cover more acoustic ground by
     talking more; use SATURATION (diminishing returns point), which is
     self-normalizing, not absolute scatter.
  Methodological upgrade: replace empty-cluster counting with the TWIN-STUDY
  test (split-half stability): cluster two independent halves of the emotion's
  frames separately; villages appearing in BOTH halves are real types;
  half-specific villages are noise/outliers.
  Output feeds directly into H8 as the seat-allocation table.
  This is the FIRST concrete experiment to run — small, fast, decisive.

  STATUS: [UNTESTED] — highest priority.

================================================================================
H12. GRADED AFFINITY — SOFT GRAVITATION INSTEAD OF HARD ALLEGIANCE
================================================================================

COLUMN A — MY WORDS:
  "We don't hardcode all clusters of the same emotion, but we gravitate a
  60-40 angry-sad frame towards the same direction as a 50-50 angry-sad frame
  but to a different degree — and hope that naturally within the cluster
  space different centroids and different clouds are formed. Use some affinity
  based on same-emotion clustering and some dis-affinity based on different
  emotions."

COLUMN B — WHAT IT MEANS:
  Hypothesis: supervision should be SOFT and continuous — similarity-weighted
  attraction within emotion, weighted repulsion across emotions — so that the
  embedding geometry self-organizes into graded emotion clouds rather than
  hard partitions; mixture-strength frames (60-40) receive proportionally
  weaker pull than pure ones.

COLUMN C — TECH SUGGESTION:
  This is soft/similarity-weighted contrastive learning (continuous-target
  metric learning). Central unresolved question: WHERE DO THE 60-40
  PROPORTIONS COME FROM? Frames carry no mixture labels. Options:
   (a) utterance label = 100-0 (the lie we are escaping — rejected);
   (b) BOOTSTRAP from current model posteriors — iterative self-distillation:
       rough guesses → better geometry → better guesses;
   (c) human mixture annotations — do not exist in IEMOCAP.
  Known failure mode to guard against: self-confirmation — the model
  reinforcing its own errors each iteration; needs anchoring (e.g., keep a
  fraction of loss tied to ground-truth utterance labels, monitor
  held-out accuracy each round, stop if it drifts).
  Emotion genuinely IS graded (anger blends into frustration), so the
  philosophy is right even though the engineering is the hardest of all
  hypotheses in this file.

  STATUS: [UNTESTED] — long-term research direction.

================================================================================
H13. PAIRWISE GEOMETRY ASSEMBLY — BUILDING THE MAP FROM PAIRS
================================================================================

COLUMN A — MY WORDS:
  "Then we mix two emotions, say happy and sad, together and see what
  direction the happy and sad clusters are relative to each other. Like this,
  with different combinations of two emotions, three emotions relativeness,
  we build an overall space."

COLUMN B — WHAT IT MEANS:
  Hypothesis: the global emotion geometry can be constructed (or measured)
  bottom-up from pairwise emotion contrasts — 15 pairs for 6 emotions — each
  yielding a discriminating direction; assembling them yields the affective
  space; multi-way interactions refine it.

COLUMN C — TECH SUGGESTION:
  Related to embedding-from-pairwise-measurements / MDS-like assembly and to
  pairwise LDA directions. Known catch: pairwise facts are not always jointly
  consistent — if happy is "north" of sad and angry is "north" of happy,
  transitivity demands angry be further north of sad; real measurements
  violate such constraints, and no flat map satisfies all pairs at once.
  POSITIVE SPIN: the inconsistencies are themselves diagnostic — they reveal
  where emotion space is genuinely TANGLED (e.g. hap/exc overlap) rather than
  poorly measured. With only 6 emotions (15 pairs) this is cheap and worth
  doing as an ANALYSIS layer on top of the final geometry — measure and
  report pairwise consistency — rather than as the primary construction
  method.

  STATUS: [UNTESTED] — recommended as analysis, not as construction.

================================================================================
H14. DIMENSION LIFTING — ADD DIMENSIONS TO MAKE SEPARATION POSSIBLE
================================================================================

COLUMN A — MY WORDS:
  "If need be, we can assign additional dimensions here so that the
  separation of the emotions based on this kind of concept becomes more
  geometrically possible?"

COLUMN B — WHAT IT MEANS:
  Hypothesis: emotional classes may not be separable in the existing
  representation space, but lifting into a higher-dimensional space (adding
  feature dimensions) can make separation geometrically realizable.

COLUMN C — TECH SUGGESTION:
  The INTUITION IS CORRECT MATHEMATICS — this is an independent reinvention
  of the lifting principle behind kernel methods / Cover's theorem
  (higher dimensions make linear separation more likely — a knot impossible
  to untangle in 2D is trivial in 3D). HOWEVER: the space ALREADY has 1024
  dimensions — separation of 6 classes is geometrically trivial there. The
  real problem is NOT capacity but identification: nobody knows WHICH
  directions of the 1024 carry emotion; most encode phonetics/speaker/noise.
  Adding dimensions adds haystack, not needle. The productive version of this
  instinct is not MORE dimensions but BETTER directions — i.e., learned
  projections (H5/H12) or covariance-corrected metrics (H3).
  Exception where lifting genuinely helps: if interactions matter (pitch ×
  energy × phonetic context), explicit feature crosses or a small learned
  expansion could expose them — but that is again learning directions,
  not just adding room.

  STATUS: [REFUTED as primary fix — correct mathematics, wrong bottleneck]

================================================================================
H15. CONTEXTUAL LEAKAGE — FRAMES ARE SECRETLY SHORT SEGMENTS
================================================================================

COLUMN A — MY WORDS (imagined coherent phrasing):
  "These frames are only 20ms — but maybe each frame is secretly carrying
  the shape of the speech around it, like a perfume of the neighboring
  syllables, and that is why the whole thing works."

COLUMN B — WHAT IT MEANS:
  Hypothesis: L18 embeddings encode emotion partly through contextual
  attention over hundreds of milliseconds (pitch contour shape, syllabic
  rhythm); therefore the "frame-level" occupancy model is implicitly a
  short-segment prosody model — which also explains why explicit dynamics
  features added nothing (dynamics already baked in).

COLUMN C — TECH SUGGESTION:
  Evidence already available: ~200ms damped oscillation in deviation-vector
  autocorrelation (syllable rate encoded); contextualization is architectural
  fact (18 transformer layers with attention). TESTABLE predictions:
   (a) lower layers (less contextualized) should rely MORE on explicit
       dynamics — compare marginal value of dynamics features at L6 vs L18;
   (b) shuffling frames within small windows should hurt less than
       cross-utterance shuffling;
   (c) clustering correlation between neighboring frames should exceed
       phonetic expectations.
  Low cost, mostly analysis on existing artifacts.

  STATUS: [PARTIALLY VALIDATED] — mechanism supported, causal role untested.

================================================================================
H16. ENSEMBLE/SEGMENTATION/AUGMENTATION IMPROVEMENTS
================================================================================

COLUMN A — MY WORDS (imagined coherent phrasing):
  "Maybe if we add dynamics, or segment the utterance smartly, or augment
  the data, or ensemble many variants, we push beyond 58.5%."

COLUMN B — WHAT IT MEANS:
  Bundle of incremental-improvement hypotheses tested across the v11–v16
  lineage: unlabeled augmentation (v11b), BPE ablation (v15), Fisher vectors
  (v16), segmented encoding, deep ensembles.

COLUMN C — TECH SUGGESTION:
  Mostly SETTLED NEGATIVE: unlabeled aug −1.91 WA; BPE +0.31 (noise);
  segmentation failed because the average IS the feature; deep blender
  flagged for test leakage; honest ensemble ceiling ≈ +0.1 WA over best
  single. Lesson encoded: the bottleneck is representational (what clusters
  capture), not statistical (how outputs are combined). These directions
  should stay closed unless the representation itself changes.

  STATUS: [REFUTED — closed avenues]

================================================================================
H17. SELF-SIMILARITY MATRIX MASSES — STRUCTURE DISCOVERY FIRST
================================================================================

COLUMN A — MY WORDS:
  "Think of each utterance having T frames of 20ms each. What if we make a
  [T,T] matrix for each utterance and assign affinity of each frame to
  another frame, and do row and column operations to build a mass of high
  correlated frames — maybe even [T,T,T] and volumes of correlation in
  higher dimensions? Then put two utterances together — same speaker,
  different emotion — into [T1+T2, T1+T2] and try to push the opposite two
  masses apart. Do something like this, keep building, maybe we see some
  patterns?"

COLUMN B — WHAT IT MEANS:
  (1) Per-utterance SELF-SIMILARITY MATRIX (SSM) over frame embeddings,
      with spectral seriation/reordering to expose block structure =
      acoustic-state segments (classic audio structure analysis).
  (2) Higher-order affinity tensors [T,T,T...] — mathematically well-defined
      but computationally explosive (10^9 entries at T=1000) and mostly
      redundant: pairwise matrices capture nearly all structure.
      VERDICT: skip; use multiple 2D similarity definitions instead
      (raw cosine, GMM-posterior fingerprint overlap, pitch-contour shape).
  (3) SAME-SPEAKER CROSS-EMOTION JOINT MATRIX: concatenate two utterances of
      one speaker in different emotions into [T1+T2, T1+T2]. The
      off-diagonal quadrants isolate emotion-specific vs shared acoustic
      material with the speaker confound PERFECTLY controlled. Frames with
      no cross-emotion friends = candidate emotion-carriers. This is the
      strongest experimental-design idea in the set — confound control by
      construction.
  (4) "Push opposite masses apart" = contrastive frame-level supervision,
      but crucially the joint SSM REVERSES the H12 bootstrap problem:
      structure discovery comes first, measured cross-emotion frame overlap
      provides the affinity labels, THEN push/pull learning uses them.
      No classifier-guess bootstrapping needed.

COLUMN C — TECH SUGGESTION:
  ANALYSIS-FIRST exploratory experiment — one notebook, CPU-only, minutes:
   Step 1: pick 2-3 speakers, one utterance per emotion each; compute SSMs
           with cosine similarity; reorder by spectral ordering or by GMM
           cluster labels; plot heatmaps.
   Step 2: repeat with posterior-overlap similarity (dot product of soft
           GMM assignments) — semantic state-space similarity rather than
           raw acoustic.
   Step 3: build same-speaker cross-emotion joint matrices for all
           available emotion pairs; inspect off-diagonal quadrants.
   Step 4: quantify: block fragmentation index, cross-emotion friendship
           rate per frame, silence-block share.
  FALSIFIABLE PREDICTIONS registered in advance:
   P1: silence/pause blocks dominate raw matrices — VAD-trim or they swamp
       everything (connects H10).
   P2: syllable-rate stripey texture along the diagonal (~200ms, the known
       autocorrelation).
   P3: neutral = large uniform blocks; angry/fru = fragmented small blocks;
       if true, block fragmentation is itself an unused emotion feature.
   P4: hap/exc joint matrices show heavy cross-friendship (known confusion
       pair); ang/sad cleaner separation.
  FEEDS: H4 (subtype structure visible per emotion), H10 (what the spread
  frames actually are), H12 (affinity supervision source), and possibly a
  new feature family (fragmentation statistics) for the classifier.

  STATUS: [UNTESTED] — cheap, high information yield, no downstream commitment.

================================================================================
H18. SPEAKER STITCHING — UNIVERSAL EMOTION GEOMETRY, PERSONAL COORDINATES
================================================================================

COLUMN A — MY WORDS:
  "We have 8 speakers [in the training sessions]. If we do some work and get
  8 different geometric models of how the emotional directions relate to
  each other, we might be able to do some rotation or rescaling to stitch
  the emotional directions of all speakers together."

COLUMN B — WHAT IT MEANS:
  Hypothesis: the RELATIONAL structure of emotion directions (the shape of
  the 6-emotion configuration) is speaker-invariant, even though raw
  coordinates are speaker-specific. Per-speaker emotion centroids can be
  aligned across speakers by rotation + scaling — orthogonal Procrustes
  alignment / hyperalignment — yielding a speaker-normalized shared affective
  space. If alignment succeeds, universality is confirmed and speaker
  normalization becomes possible; if it fails, that falsifies universality
  (itself a publishable discovery).

COLUMN C — TECH SUGGESTION:
  Cheap: per-speaker-per-emotion centroids are means; Procrustes alignment is
  one SVD. CAVEATS: (1) sparse emotions (surprise, sometimes happy) may lack
  enough utterances per speaker — stitch on the 4-5 well-populated emotions;
  (2) correction to the premise: 8 speakers are in TRAIN (S1-4), test S5 has
  only 2 speakers — stitching is learned on train speakers and must TRANSFER
  to unseen test speakers, which is exactly the right generalization test;
  (3) connects to the abandoned per-speaker-baseline project (Aug 8) — this
  is the geometric version of the same instinct. Natural synergy with H17:
  same-speaker joint matrices give the cleanest per-speaker centroid
  estimates.

  STATUS: [UNTESTED] — hours of compute, high diagnostic value either way.

================================================================================
H19. TRANSITION CONSTRAINTS — ORDER AS REGULARIZER, NOT FEATURE
================================================================================

COLUMN A — MY WORDS:
  "Until now the frames are still unsequenced, no temporal ordering. What if
  I add a component that says a successive frame can only be allocated a
  cluster in a limited number of directions going out from that cluster?
  Unless the attention mechanism makes some sudden jerks — does it?"

COLUMN B — WHAT IT MEANS:
  Hypothesis: acoustic continuity constrains cluster sequences — the vocal
  tract cannot teleport — so a sparse transition structure A[k,k'] over
  clusters exists and can regularize frame assignment. Answer to the jerk
  question: contextualized embeddings change smoothly; genuine acoustic
  boundaries produce real but SMEARED transitions (spread over a few frames),
  so the constraint should be soft (penalty), not hard (forbidden moves).

COLUMN C — TECH SUGGESTION:
  CRITICAL DISTINCTION: dynamics-as-FEATURE already failed (transition
  statistics added downstream gave nothing — the average is the feature);
  dynamics-as-CONSTRAINT (smoothing assignments BEFORE averaging) is untested
  and is a different question — the failure of one does not predict the
  other. Implementations: (a) HMM-style forward-backward posterior smoothing
  on existing soft assignments — zero retraining, ~100 lines; (b)
  topology-constrained quantization — NOTE: experiment2d_som_v1.py already
  implemented a topological codebook but evaluated it as a replacement
  encoder, not as a temporal constraint. First cheap probe: estimate the
  empirical transition matrix from existing K=4096 hard assignments and
  measure its sparsity/entropy — if transitions are already near-deterministic
  within utterances, smoothing has little to fix; if they are jittery,
  smoothing may clean real noise.

  STATUS: [UNTESTED] — probe costs hours; full version moderate.

================================================================================
H20. FISHER DIMENSIONS — VARIANCE IS NOT RELEVANCE
================================================================================

COLUMN A — MY WORDS:
  "Is there a way we see the variation of the [1024,T] matrix and rank
  dimensions — which change a lot, which change little, which change ONLY
  WHEN EMOTION CHANGES? Variance not necessarily means relevance. Put two
  successive sad utterances next to each other and the varying dimension
  actually HURTS; put a sad utterance next to an angry utterance and the
  varying dimension actually HELPS. Two utterances of the same emotion
  showing variance is basically noise; only different emotions showing
  variance is signal. The emotional dimension might be expressed as a linear
  combination of a subset of the 1024 dimensions."

COLUMN B — WHAT IT MEANS:
  Independent reinvention of Fisher's discriminant criterion (1936): rank
  dimensions by the ratio  between-emotion variance / within-emotion variance
  rather than raw variance. High-variance-within-emotion dimensions are noise
  (mostly phonetics/speaker texture); low-variance-but-emotion-contingent
  dimensions are signal even if small. The emotion direction is a LINEAR
  COMBINATION of dimensions, not axis-aligned — exactly what LDA computes in
  closed form.

COLUMN C — TECH SUGGESTION:
  KEY ROBUSTNESS PROPERTY: phonetic content inflates WITHIN-emotion variance
  (phonemes appear inside every emotion), so phonetic dimensions are
  automatically downweighted — the criterion is naturally resistant to the
  weak-label problem (H5) without needing to know which frames are emotional.
  KEY SYNERGY: computed WITHIN-speaker (H17 joint matrices), speaker identity
  cannot inflate either term — the cleanest possible version.
  CRITICAL DISCIPLINE: supervised — dimension weights must be fit on train
  sessions ONLY, or leakage enters the geometry itself.
  RELATIONSHIP TO EXISTING PIPELINE: logistic regression already finds
  discriminative directions in HISTOGRAM space; Fisher-in-embedding-space
  works UPSTREAM, reshaping the geometry before clustering — clusters would
  form along emotion-relevant boundaries for the first time.
  Concrete probe (CPU, hours): compute per-dimension Fisher ratio on train
  frames; plot the spectrum; reweight/whiten dimensions by score; recluster
  at K=4096 and compare vs 57.36% baseline. Possibly the highest-leverage
  upstream intervention in this file.

  STATUS: [VALIDATED — tested 18 Dec, results below]

--------------------------------------------------------------------------------
H20 RESULTS (first run, train S1-4, 1,330,143 frames, 5,810 utterances):
--------------------------------------------------------------------------------
  * H20 TEST PROPER: Spearman(total variance, F) = 0.259; top-20 overlap
    5/20 (25%), top-50 11/50, top-100 31/100.
    => VARIANCE IS NOT RELEVANCE — H20 SUPPORTED. A variance-based dimension
    ranking would miss most of the emotion signal.
  * DIFFUSION SURPRISE: 892/1024 dimensions exceed the max-statistic
    multiplicity-corrected permutation null (1021/1024 pointwise).
    Emotion signal is DIFFUSE across the representation, not concentrated
    in a few dimensions. CAVEAT: with N=1.33M frames even tiny consistent
    mean shifts are "significant" — effect sizes vary enormously
    (median F ~598, max F ~11,436; top dims ~7-19x median), so diffuse in
    detection does NOT mean uniform in importance. Follow-up: eta-squared
    effect-size distribution needed.
  * RELIABILITY: split-half Spearman 0.971 +/- 0.009 — the spectrum is
    reproducible signal, not estimation noise.
  * DURATION CONFOUND (H9): frame-level vs utterance-pooled Spearman 0.882,
    top-20 overlap 9/20 — the BULK of the spectrum is duration-robust, but
    half of the very top dims shift when duration weighting is removed.
    Duration confound is REAL BUT NOT DOMINANT; use utterance-level ranking
    for final dimension weighting decisions.
  * SPEAKER UNIVERSALITY (H18): observed cross-speaker consistency rho 0.656
    vs permutation null 0.247 +/- 0.053 (95% = 0.323) — EXCEEDS NULL.
    Emotion dimensions are genuinely speaker-independent — but 0.656 << 1.0,
    so a speaker-specific component also exists. Universal core + personal
    residue: stitching (H18) remains valuable, not unnecessary.
  * per_group coverage: 409/416 computable — the audit's "vestigial" claim
    empirically refuted.
  * runtime: 0.8 min total on 8 vCPUs — iteration is now cheap.

  ETA-SQUARED EFFECT SIZES (added same day):
    max eta2 = 0.0412 (dim 836) | median 0.00224 | mean 0.00355
    dims > 1%: 67 | dims > 0.5%: 236 | dims > 0.1%: 771
    cumulative: 178 dims for 50% of emotion-explained variance,
                445 dims for 80%, 742 dims for 95%
    top dims by eta2: 836, 240, 535, 916, 121, 600, 625, 354, 806, 805
  INTERPRETATION: even the BEST dimension is only 4.1% emotion — frames are
  dominated by non-emotional structure everywhere. Emotion is a weak,
  diffuse modulation: no dimension is emotional, but most dimensions are
  slightly emotional. This explains WHY occupancy statistics work (they
  aggregate hundreds of weak signals across frames) and confirms soft
  weighting is mandatory: 80% of the emotion mass needs 445/1024 dims.

  CONSEQUENCE FOR DESIGN: because signal is diffuse, SOFT Fisher-based
  dimension weighting is preferable to hard subset selection. Weighting
  exponent alpha in w_d = eta2^alpha should be swept {0, 0.5, 1, 2}
  (alpha=0 IS the unweighted baseline — built-in control). Note distance
  influence scales as w_d^2, so alpha=1 already gives top-vs-median dims
  ~400x relative influence in Euclidean geometry — strong but perhaps
  necessary given the 4% ceiling. Next experiment: Fisher-weighted
  re-clustering at K=4096 vs the 57.36% WA baseline.

================================================================================
H21. FISHER-WEIGHTED GEOMETRY IMPROVES CLUSTERING (the downstream test)
================================================================================

COLUMN A — MY WORDS (imagined coherent phrasing):
  "Now that we know which dimensions carry the emotion, let us stretch those
  dimensions and shrink the useless ones before clustering, so the clusters
  themselves form along emotion-relevant boundaries. Then the same GMM-BoW
  pipeline should give better accuracy than before."

COLUMN B — WHAT IT MEANS:
  Hypothesis: reweighting embedding dimensions x'_d = w_d * x_d with
  w_d = (eta2_d)^alpha BEFORE GMM fitting reshapes cluster geometry so that
  emotion-relevant directions dominate cluster formation, improving
  downstream classification accuracy vs the unweighted baseline
  (57.36% WA / 55.85% UA at K=4096/L18).
  Effect-size facts the design rests on (H20 results):
   - signal is diffuse (445/1024 dims needed for 80% of emotion mass)
     => soft continuous weighting, never hard selection
   - even the best dim is only 4.1% emotion => aggressive alpha may be
     NEEDED before emotion influences geometry at all — but too aggressive
     destroys the phonetic structure clusters need for coherence
  Distance influence scales as w_d^2, so alpha=1 already gives top-vs-median
  dims ~400x relative influence. alpha is therefore swept, not chosen:
  alpha in {0, 0.5, 1, 2}, where alpha=0 IS the unweighted baseline — a
  built-in control arm replicating the v11 pipeline.
  Weight source: utterance-level eta2 (duration-neutral) primary;
  frame-level alpha=1 as single comparison arm.

COLUMN C — TECH SUGGESTION:
  Experiment: reweight_experiment.py — verbatim TorchGMMv3/tied-covariance
  EM + TF-IDF + LR pipeline from experiment2c_soft_gmm_v11.py with the
  weighting injected at data load. K=4096, random init, EM 25 iters, all
  frames, train S1-4 / test S5 exactly as the baseline. 5 arms:
    A0: utt-weights alpha=0   (control — expect ~57.36% WA replication)
    A1: utt-weights alpha=0.5
    A2: utt-weights alpha=1
    A3: utt-weights alpha=2
    A4: frame-weights alpha=1 (weight-source comparison)
  FALSIFIABLE PREDICTIONS registered in advance:
    P1: if reweighting works, hap/exc recall improves first (the starved
        classes — emotion is weakest in their regions)
    P2: alpha=2 over-amplifies and hurts (phonetic coherence destroyed)
    P3: expected gain if positive: +1 to +3 WA at alpha 0.5-1
    P4: if NO alpha changes anything, geometry was never the bottleneck —
        aggregation already extracts everything (strong negative result)
  Anti-leakage: weights computed from train-only Fisher statistics.

  STATUS: [UNTESTED] — experiment built 18 Dec, awaiting GPU run.

================================================================================
SUMMARY TABLE — PRIORITY ORDER (cost vs expected value)
================================================================================

  Priority  Hypothesis   Cost          Expected value        First action
  --------  -----------  ------------  --------------------  --------------------------
  1         H20          hours (CPU)   HIGHEST leverage:    per-dimension Fisher ratio
            Fisher dims                first upstream       on train frames; reweight
                                         emotion-geometric   and recluster at K=4096
                                         intervention
  2         H17          hours         HIGH (analysis-      SSM heatmaps + same-speaker
            SSM matrices                 first, feeds        cross-emotion joint matrices
                                         all others)         (also feeds H18/H20 cleanly)
  3         H18          hours         HIGH diagnostic      per-speaker emotion centroids
            stitching                    either way;         + Procrustes alignment;
                                         speaker-norm        transfer test on S5 speakers
  4         H11          hours         HIGH (feeds H8)       within-emotion K-sweep +
            saturation                                         twin-study stability
  5         H9           hours         HIGH (novel, cheap)   utterance-normalized frame
            duration                                           weighting in GMM fit
  6         H8           1-2 days      HIGH (mechanism       class-conditional codebook
            theater                            proven)       at K=4096 vs 57.36% baseline
  7         H19          hours probe   MEDIUM                empirical transition-matrix
            transitions                                        sparsity probe; HMM smoothing
  8         H3           1 hour probe  MEDIUM                eval-only block-tied
            block-cov        (+ days                          re-encoding probe
                             if positive)
  9         H4           hours         MEDIUM (publishable   Level-0 anger-pure
            anger kinds                    either way)       component clustering
  10        H5           days          UNKNOWN — CHECK       retrieve experiment5/6
            contrastive                            Drive results first!      results from Drive
  11        H12          weeks        research-scale        bootstrap soft-contrastive,
            graded affinity                                   anti-self-confirmation guards
  12        H13          days          analysis value        pairwise-direction consistency
            pairwise map                                      map on final geometry
  13        H15          hours         understanding only    layer-wise dynamics-value
            context leak                                    comparison
  --        H7           assumption    mitigation in all     speaker-balanced fit weighting
            speaker           FALSE    experiments            + speaker purity probe
  --        H10          risk          low/negative          VAD-only trimming at most
            trimming
  --        H14          n/a           redirected to H3/H5   correct math, wrong bottleneck
            dimensions
  --        H2/H16       n/a           closed                deprioritized / refuted

================================================================================
END OF HYPOTHESIS MAP
================================================================================


======================================================================
H21 RESULT (Dec 19, single-seed sweep) — INCONCLUSIVE, seeds pending
======================================================================
Arm results (WA / UA / hap recall):
  A0 control      56.32 / 54.84 / 28   (baseline July: 57.36 / 55.85)
  A1 utt a0.5     56.62 / 55.08 / 28
  A2 utt a1.0     55.70 / 54.12 / 29
  A3 utt a2.0     57.05 / 56.16 / 33   <- best arm; canary moved as predicted
  A4 frame a1.0   56.44 / 55.22 / 31
Key observations:
  - hap recall monotone in alpha for utt arms (28/28/29/33): the P1 canary
    moved EXACTLY as pre-registered. UA best at a2.0 (+1.32 vs control).
  - WA flat overall: minority-class gains paid by tiny majority losses.
  - single fixed seed across all arms => cannot distinguish real effect
    from kmeans++ init lottery. reweight_seeds.py (3 paired seeds) is the
    decisive follow-up.
  - numerical strain at alpha 2.0: slightly negative pre-clamp eigenvalues,
    EM log-lik non-monotone once. Do not push alpha higher blindly.
  - NOTE: LR uses class_weight='balanced' in ALL arms (v11-faithful), so
    hap gains are geometry-driven, not classifier artifacts.
  - BUGFIX after the fact: TorchGMMv3 init hard-coded global SEED inside
    _random_init/_kmeans_init — now instance-level seed param.


======================================================================
RESEARCH PHILOSOPHY (principal investigator directive — Dec 19)
======================================================================
Neither the July experiment nor the assumptions we started with are the
north star. Past experiments are just a starting point. Planned experiments
are also just a starting point. The intent is to explore the way forward:
as we gain values, perform experiments with an open mind. When a hypothesis
fails a test, do NOT conclude the hypothesis is wrong — re-check the
underlying assumptions first. That is the way forward.

Exemplar: H21 v1 "failed" — first-principles audit showed the injection
channel (input rescaling) is a mathematical no-op in a shared-full-
covariance GMM because the covariance re-estimation absorbs any diagonal
scaling. The hypothesis was never tested. Correct injection: edit the
precision matrix (metric), not the input. sigma_inv' = sigma_inv +
lambda*diag(w) = blending the data-driven Mahalanobis metric with a
Fisher-weighted Euclidean metric.


======================================================================
H21 REDUX — metric-editing injection (experiment designed, Dec 19)
======================================================================
Injection: sigma_inv' = sigma_inv + lambda*diag(w) at ENCODING time only,
clusters frozen (baseline GMM, seed 42). lambda anchored: multiplier 1 =
additive precision trace equals sigma_inv trace. Sweep multipliers
{0.03,0.1,0.3,1,3} utt-source eta2^2 + {0.1,0.3,1} frame-source.
Pre-registered readings (open-minded, per PI directive):
  monotone improvement  -> Fisher geometry genuinely helps: scale up
  monotone degradation  -> whitening already extracts emotion info:
                           the geometry was NEVER the bottleneck (itself
                           a strong characterization result)
  flat                  -> geometry saturated; look at aggregation level
  inverted-U            -> optimal blend exists; theater design uses it


======================================================================
LAYERWISE FISHER RESULT (Dec 19) — the depth paradox + H22 designed
======================================================================
eta2_total per layer: L6 7.977 | L12 5.788 | L18 3.633 | L24 4.522
eta2_max:             L6 0.112 | L12 0.066 | L18 0.041 | L24 0.047
spk consistency:      L6 0.618 | L12 0.648 | L18 0.656 | L24 0.657
dims80 roughly constant (407-460). top-100 dim overlap between layers
only 12-29% — emotion migrates coordinates across depth, no fixed
emotion subspace.

THE PARADOX: emotion visibility DEcreases with depth but July ablation
says L18 wins accuracy. Two explanations, opposite strategies:
  (a) speaker-mixture confound inflates low-layer Fisher (low layers
      encode speaker/channel strongly) => illusory L6 advantage
  (b) visibility is not what accuracy needs: histograms exploit only
      emotion that moves frames ACROSS cluster boundaries (mediation)
H22 (layerwise_accuracy.py): fit frozen v11 pipeline per layer, compare
WA directly — decisive and cheap since all 4 layers are already extracted.
Confound control available free: compare mean WITHIN-speaker F per layer
(spk_spectra cached in layerwise_results.pkl) — within one speaker the
mixture artifact cannot exist.


======================================================================
CONFOUND-FREE DEPTH PROFILE (Dec 19) — within-speaker emotion visibility
======================================================================
mean within-speaker Fisher F per layer (speaker-mixture artifact impossible):
  layer   max     mean    median
  L 6     4546    330.5   219.0
  L12     2452    240.1   166.3
  L18     1450    157.5   112.2   <- MINIMUM of emotion visibility
  L24     1870    195.4   133.0   <- partial recovery

U-shaped depth profile, monotone decrease L6->L18 then uptick at L24.
KEY PARADOX (strongest form): if L18 wins downstream accuracy while being
the LEAST emotion-visible layer, raw visibility cannot be the currency —
two candidate mechanisms:
  M1 cluster geometry/mediation: histograms harvest emotion via cluster
     occupancy shifts; mid-layers tile acoustic space properly, and
     cluster boundaries may AMPLIFY small perturbations into discrete
     occupancy changes
  M2 nuisance ratio: what matters is emotion-vs-nuisance structure of
     what clusters organize around; low layers carry even MORE speaker/
     channel than emotion, so clusters organize by nuisance and emotion
     drowns. L18 wins by what it lacks, not what it has
Discriminator probe (cheap, uses saved per-layer histograms once
layerwise_accuracy finishes): measure cluster-occupancy predictability
by speaker vs by emotion per layer. M1/M2 both predict accuracy order;
they differ in WHAT the clusters encode.
Caveat for framing: within-speaker F still includes emotion-correlated
phonetic content, stronger in low layers. Impurity for science, still
harvestable signal for engineering.


======================================================================
RESULTS (Dec 19): speaker-mixture control + H21 redux metric-edit
======================================================================
1) SPEAKER-MIXTURE CONFOUND: CLOSED. Spearman(global F, mean within-
   speaker F) = 0.969, top-20 overlap 18/20. The Fisher ranking is real
   emotion structure, not speaker-mixture artifact.

2) METRIC-EDIT (encoding-time, frozen clusters) — first LIVE test of H21:
   control WA 56.44. utt-source eta2^2 weights, lambda multipliers:
     m0.03 +0.86 | m0.1 +0.49 | m0.3 +0.74 | m1.0 +0.80 | m3.0 +0.92 WA
   frame-source: m0.1 +0.49 | m0.3 +0.12 | m1.0 -1.54 WA
   UA moves +0.5..0.8 on utt arms. exc recall +4..7, hap -1..-9 (the
   hap/exc confusion boundary shifts), ang +1..4, sad +0..3.

   CRITICAL INTERPRETATION (do not misread):
   - unlike v1, all arms here share ONE fixed fitted model. Encoding is
     deterministic => deltas are EXACT effects for this model instance,
     not noise. The +/-1 WA noise floor applies across refits, not here.
   - 5/5 utt arms positive across 100x lambda range: systematic, real.
   - utt (duration-neutral) helps at all doses; frame (duration-confounded)
     HURTS at high dose: theory-consistent dissociation, strong evidence
     the effect is emotion geometry not arbitrary perturbation.
   - flat plateau shape explained by metric saturation: at high lambda
     assignments converge to pure Fisher-Euclidean ordering (scaling a
     metric does not reorder nearest-center assignments).
   - BUT effect size small (+~1 WA max): encoding-only editing is a WEAK
     intervention — cluster means were placed by unweighted geometry.
     Per PI directive: hypothesis not rejected — the intervention strength
     is the next assumption to relax. H21 v3 candidate: metric editing
     during TRAINING (cluster formation itself in weighted geometry).


======================================================================
H22 RESULT (Dec 19) — DECISIVE: visibility anti-predicts accuracy
======================================================================
layer   WA      UA     within-spk meanF    verdict
L 6     50.22   49.51   330.5             most visibility, WORST accuracy
L12     53.23   52.00   240.1
L18     56.32   54.84   157.5             LEAST visibility, BEST accuracy
L24     52.56   51.14   195.4

L18 wins by +3.1 WA over runner-up (noise floor +/-1: DECISIVE).
L6, triple the emotion signal, loses by -6 WA. Accuracy and raw Fisher
visibility are nearly perfectly ANTI-correlated across depth.
CONCLUSION: raw coordinate-level emotion visibility is not the currency
of harvestable emotion information — almost its inverse. The July layer
choice confirmed under exact modern replication. Program stays on L18.
Next probe: what do clusters organize around per layer (speaker vs
emotion occupancy probes) — distinguishes nuisance-crowding (M2) from
pure geometry-mediation (M1). Mechanism paper writing itself:
'emotion recognition succeeds despite, not because of, layer-wise
emotion visibility.'


======================================================================
H21 v3 DESIGNED (Dec 19) — train-time metric editing
======================================================================
precision_add hook added to TorchGMMv3 (None default = strict no-op,
backward compatible). Edit reapplied after EVERY covariance re-estimation
inside EM — cannot be absorbed because input never rescaled. Arms:
control + lambda {0.1,0.3,1.0} x trace-anchor, utt eta2^2 weights.
Pre-registered: noise floor +/-1 applies across refits again (unlike v2
shared-fit exactness). Positive beyond floor + coherent per-class =>
confirmed at full strength. Inside floor => geometry contribution small
either way; bottleneck is aggregation/nuisance. Negative => clusters must
serve phonetics first (theater design implication).


======================================================================
H21 v3 RESULT (Dec 19) — geometry is a small lever; bottleneck elsewhere
======================================================================
control   WA 56.32 | train-time metric edit:
  m0.1  -0.86 (inside floor) | m0.3 +0.12 (inside floor) | m1.0 -1.79 (BEYOND floor, negative)
Combined with v2 (encoding-time edit: all utt arms +0.5..+0.9):
  WEAK intervention helps slightly; STRONG intervention hurts at high dose.
CONCLUSION (hypothesis fully characterized, not merely rejected):
  cluster formation must serve acoustic/phonetic structure first —
  hijacking training geometry with emotion weights damages the tiling
  that makes histograms informative (hap 28->22 at m1.0). Once clusters
  exist, a mild emotion-weighted assignment bias adds ~+1 WA at most.
  Fisher-weighted geometry is a SMALL lever. The bottleneck is not
  geometry — redirects to nuisance structure / aggregation level.
  NEXT per pre-registration: speaker-centering causal test.


======================================================================
SPEAKER-CENTERING RESULT (Dec 19) — inconclusive by weak treatment
======================================================================
centered: WA 56.69 (+0.37) UA 55.56 (+0.72) | hap 28->33, fru +3
speaker probe: 75.5 -> 73.9% (BARELY moved) | emotion probe 56.7 -> 57.4
KEY INSIGHT: the intervention failed to penetrate — mean subtraction
removes only first-order speaker offset; speaker identity is encoded in
the full frame DISTRIBUTION, not a constant translation. Cannot confirm
or deny nuisance causality with a treatment that leaves the nuisance at
94% strength. Per PI directive: hypothesis untested, intervention
assumption ('speaker geometry = mean offset') falsified instead.
NOTE the recurring barometer across ALL experiments: hap/exc/fru recall
rises whenever geometry is nudged toward emotion or away from nuisance,
even when WA barely moves — starved-class recall is the most sensitive
readout of emotion-geometry health.
STRONGER intervention candidates (next):
  - excision of speaker-discriminative DIMENSIONS (zeroing is irreversible
    => survives covariance absorption, unlike reweighting)
  - cluster-level theater: profile per-cluster speaker-specificity vs
    emotion-specificity; weight allocation by emotion-relevance at the
    AGGREGATION level rather than geometry level


======================================================================
EXCISION VERDICT + THEATER PROFILER (Dec 19)
======================================================================
Speaker-F vs emotion-F dimension overlap: Spearman 0.474, top-100 overlap
39/100. Speaker and emotion substantially SHARE coordinates — excision
amputates emotion. GEOMETRY LEVEL NOW FULLY CLOSED: reweighting absorbed,
metric-edit small (+1 ceiling) or harmful (train-time), centering doesn't
penetrate, excision self-mutilating. Only AGGREGATION level remains.
Also notable: emotion Fmax (11436) nearly doubles speaker Fmax (5446) at
dimension level — yet occupancy is 75% speaker-determined: cluster FORMATION
follows total variance structure, not discriminant structure. The mismatch
IS the opportunity.
cluster_theater_profile.py: per-cluster emotion-F vs speaker-F at utterance
level + occupancy mass => theater census, capacity measure, top-20 emotion
cluster signatures, theater_map figure. CAUTION for reading: raw emotion-F
partly reflects speaker-emotion base-rate covariance; strict version would
residualize within speaker (future refinement).


======================================================================
THEATER CENSUS RESULT (Dec 19) — the seat shortage discovered
======================================================================
quadrants (top-10% thresholds): seats 261 clusters/9.7% mass | shared
149/7.5% | speaker-captured 261/9.4% | neutral 3425/73.5%
Spearman(emo-F, spk-F) across clusters: 0.525 — entanglement persists at
aggregate level.
CAPACITY: 9.7% of frames land in emotion-pure speaker-neutral seats.

*** THE KEY FINDING — top-20 emotion-specific clusters by dominant emotion:
  sad: 17 | ang: 3 | hap: 0 | exc: 0 | fru: 0 | neu: 0 ***
The starved classes are not starved by classifier weakness — they own
ZERO seats. Acoustically extreme emotions (sad: slow/low/breathy; ang:
loud/tense) carved natural territory; emotionally-distinct-but-
acoustically-mainstream classes (hap/exc/fru) got nothing — their frames
land in neutral/shared clusters where signal dilutes. Explains the
permanent recall pattern (sad 69/ang 66 vs hap 28) from first principles.
Predictions registered: (1) histogram theater-weighting will help mostly
sad/ang-discriminability, NOT hap/exc — seat shortage is structural;
(2) real gains for hap/exc require intervention in cluster FORMATION —
seats must be created, not reweighted.


======================================================================
THEATER WEIGHTING RESULT (Dec 19) — emotion is diffuse at EVERY level
======================================================================
alpha0.5 +0.18 | alpha1.0 -2.53 | alpha2.0 -7.15 | top500 -12.2 | top1000 -4.1
Amplifying or selecting emotion-specific clusters HURTS monotonically.
Even ang recall DROPS when ang seats are amplified. Reading: emotion
information is not concentrated in the seats — it is spread across the
ENTIRE occupancy vector including neutral clusters (same holographic
diffuseness as dimension-level: 892/1024 dims significant, max eta2 4%).
top500-only catastrophe (44%) proves seats alone are a small fraction
of total signal. The TF-IDF+LR linear readout is already near-optimal
for THIS representation — every readout-side intervention yields <=+1:
metric edit +0.9, centering +0.4, theater weighting +0.2.

*** META-CONCLUSION: the static bag-of-frames representation is at its
ceiling. The histogram is permutation-invariant — it CANNOT represent
pitch arcs, speaking-rate dynamics, rise/fall contours. Emotion is
fundamentally temporal-prosodic. The one structural dimension never
tested in this program: ORDER. Next probe: positional-split histograms
(first-half/second-half concatenation, 2x4096) — minimal order-sensitive
representation. If WA jumps: temporal structure is the frontier. If flat:
frozen-BoW ceiling is fundamental and only feature-level change helps.


======================================================================
TEMPORAL PROBE RESULT (Dec 19) — negative, with a design caveat
======================================================================
halves -2.09 WA | thirds -3.14 WA — monotone worse with resolution.
CAVEAT (self-audit): positional splitting DOUBLES/TRIPLES feature count
with unchanged training samples AND halves count-mass per bin — the
degradation mixes temporal-information value with estimation cost.
Negative but not airtight. Dimensionality-controlled follow-up probe:
difference vector (half2 - half1) ALONE, same 4096 dims — if temporal
change carries emotion, it performs above chance with no feature cost.


======================================================================
FUSION RESULT (Dec 19) — stacking works, modestly: +1.05 WA, UA flat
======================================================================
diff_alone 39.68 WA (chance ~20): temporal change IS a real channel.
concat c1.0 -2.90 | concat c0.05 -6.90 | late_mean -3.20: all naive
integrations FAIL. stack_bag_diff (meta-LR on 12 OOF logit features):
WA 57.36 (+1.05) — LARGEST zero-noise gain in program history, exactly
matching July v11 reference. BUT: below pre-registered +1.5 bar, UA flat
(54.83 vs 55.00), gains redistribute to big classes (neu 59->64, fru
55->60) while hap 31->25, ang 65->62. stack_all3 -0.18: thirds-level
trajectory adds nothing beyond halves. VERDICT: real but modest
independent signal. NEXT DECISIVE TEST: additivity with lever A
(metric-edit encoding, the other +1) — combine_experiment.py.


======================================================================
ADDITIVITY VERDICT + IDF AUDIT RESOLUTION (Dec 19) — turning point
======================================================================
IDF audit: both stacking numbers reproduce exactly — nonzero-idf 57.36,
v11-idf 55.76. No bug: discrepancy is idf flavor interacting with
stacking calibration. frac_nonzero only 0.1628 — nonzero-idf is a
WEAKER BUT GENUINE idf, not uniform. KEY MEASUREMENT: +-1.6 WA swing
from idf implementation detail — first concrete explanation of the
July noise floor. The pipeline is chaotically sensitive to trivial
feature-scaling choices.

TEMPORAL ARC CLOSED: stack_metric 56.69 < plain metric bag. Temporal
occupancy-change signal real (diff alone 39.68 WA) but redundant and
calibration-fragile — not exploitable within LR framework.

THE SURPRISE: metric bag nonzero-idf ALONE = WA 58.10 / UA 56.80 —
PROGRAM RECORD, balanced gains (hap:33 sad:69 neu:61 ang:66 exc:55
fru:56). Metric-edit effect +0.99 under v11-idf grows to +1.78 under
nonzero-idf — synergy. BUT discovered on test set => validation
experiment: speaker-grouped CV within train crowns the winner,
test reported only for CV-selected config. This determines whether
58.10 is the new canonical pipeline or selection luck.


======================================================================
VALIDATION RESULT (Dec 19) — 58.10 CROWNED, synergy genuine
======================================================================
Speaker-grouped 4-fold CV within train (blind to test) selects EXACTLY
the test-discovered config: utt_m0.03 + nonzero-idf. CV-WA 53.64 vs
52.74 v11-control (+0.9 CV margin, noisy 4-fold); test margin +1.66.
Dose-response in CV is a coherent inverted-U peaking at m0.03 under
BOTH idf variants (nz: 53.33/53.64/53.51/52.61/51.78/51.45 for doses
0/0.03/0.1/0.3/1/3) — noise does not produce aligned dose-response
curves; the metric-edit effect is real but small-dose-only. nz-idf
consistently beats v11-idf in CV across all arms (+0.5 avg).

CANONICAL PIPELINE (new program record, zero-noise validated):
  WavLM-Large L18 frozen -> GMM K=4096 full-cov (seed 42)
  -> encoding with precision edit sigma_inv + 0.0043*diag(utt-eta2^2)
  -> log1p TF x nonzero-presence IDF, L2 norm -> LR balanced C=1.0
  WA 58.10 | UA 56.80 | hap:33 sad:69 neu:61 ang:66 exc:55 fru:56
  (+1.78 WA / +1.96 UA over July v11 reference 56.32/54.84 measured
  in identical zero-noise conditions; honest magnitude estimate of
  the improvement +0.9 to +1.7 given CV noise)

Honest caveats: 4-fold CV high-variance (8 speakers); effect small
but coherent; idf sensitivity means all numbers carry +-1 band.


======================================================================
LAYER-NEIGHBORHOOD SCAN DESIGNED (Dec 19-20) — extraction pipeline
======================================================================
Coarse layerwise scan tested {6,12,18,24}; L18 won but neighborhood
never scanned. layerwise_neighborhood.py: per layer in {16,17,18x,19,20}
frozen v11 GMM, speaker-grouped CV + test under both idf variants,
CV-crowned selection. extract_layers.py: fresh-account self-contained
extraction — downloads iemocap_audio.tar.gz from Cloudflare R2, raw
waveform into WavLM (NO processor normalization — exact July fidelity),
one forward pass captures all five layers, dialogue-preserving npy
layout, zips uploaded adjacent to July layer data. RUNNING on separate
T4 instance; results pending.


======================================================================
JULY KT AUDIT (Dec 20) — K-scaling and init facts established
======================================================================
Layer-18 accuracy by K (July records): K1024 53.73 | K2048 55.95 |
K4096 57.36 | K8192 57.18 | K16384 58.16 | K32768 58.53 — scaling
NOT saturated, each doubling ~+1-1.5 WA. RANDOM INIT BEATS k-means++
(+1.17 WA at K8192) AND is <1s vs ~14min — no trade-off ever existed.
Tied full covariance essential; diagonal loses badly. All ~1.33M train
frames critical. EM converges ~20 iters. K-ensemble 58.63 (+0.10 for
4x compute — marginal). Deep Blender MLP 60.75 flagged as TEST LEAKAGE.
July independently found December results: segmented encoding hurt
(-0.74..-5.92), penalizing neutral components hurt (-0.98), speaker
stripping hurt, unlabeled augmentation hurt — convergent validation.
Compute: K32768 needs ~20.4GB GPU (L4 only, ~17min fit); K16384 ~12.8GB.
bestk_experiment.py (d8c03f8): crowned recipe vs control at K=32768,
CV-selected. RUNNING/pending on L4 instance.


======================================================================
LOSO RESULT (Dec 20) — THE CROWN SPLITS: nz-idf robust, metric NOT
======================================================================
loso_experiment.py + run_loso.py: strict 5-fold leave-one-session-out.
Per fold: GMM refit on fold-train only (tied full cov, seed 42, random
init, EM25, K4096), Fisher weights recomputed per fold from streaming
frame stats, IDF per fold, fold GMM states checkpointed (21-25MB each)
with Drive restore path for reuse. Fully portable via link-shared zips.

MEAN WA / UA across 5 folds:
  control/v11  54.20 / 54.61   <- honest literature-comparable baseline
  control/nz   55.02 / 56.05   <- best surviving configuration
  metric/v11   53.94 / 54.32
  metric/nz    54.80 / 55.43

nz-idf vs v11-idf: POSITIVE IN ALL 10 arm-x-fold comparisons
(+0.25..+1.91 per fold) => nonzero-idf is a genuine session-robust
improvement, mean +0.8 WA. THE one validated readout upgrade.

metric-edit vs control (nz-idf): per-fold deltas -0.29/+0.44/-0.19/
-0.33/-0.74 — negative/flat in 4 of 5 rotations, mean -0.22 WA.
Pre-registered reading fires: INCONSISTENT SIGN ACROSS FOLDS =>
SPLIT-SPECIFIC LUCK. The 58.10 crown was real on its split and
blind-CV-validated on its split — and does not transfer across
sessions. Magnitude of the metric-edit effect DEFLATES TO ~ZERO.
The December crown is hereby formally downgraded: surviving recipe =
control + nonzero-idf.

DOMINANT MEASUREMENT: session-difficulty variance ~7 WA points
(S1 ~51 vs S5 ~58) — an order of magnitude larger than every readout
effect ever measured. Split choice is the largest variable in the
pipeline; the sensitivity-band thesis PREDICTED the metric-edit
non-replication. Papers reporting single-split numbers are mostly
reporting split luck — quantified in-house.

REPRODUCTION GAP (open): fold-5 control/nz here reads 57.92 vs 56.32
in the December canonical experiment despite nominally identical data.
Candidate cause: smaller E-step chunk (25k vs 97k frames, memory
protection) is mathematically exact but numerically different in
float32 — EM trajectories can diverge chaotically over 25 iters, so
fold GMMs are genuinely different clusterings. If confirmed, yet
another +-1.6 sensitivity measurement (arithmetic ordering!).
Cheap check available: refit fold-5 with original chunk size.

Fold GMM states saved to Drive h33_loso/ (gmm_Session1..5.pt) —
reusable asset: any future LOSO work skips refits entirely.


======================================================================
BIGRAM PROBE RESULT (Dec 20) — order information is LARGE but REDUNDANT
======================================================================
Session-5 split, canonical control/nz readout, hard cluster IDs from
fold-5 GMM, RLE-collapsed sequences (median len 132 vs ~181 raw frames —
high cluster churn at 50fps). Train-only bigram vocab 33,401 (of 178,031
observed, min count 5).

  uni      WA 57.92 UA 57.34   (canonical reference — exactly reproduces
                                LOSO fold-5 control/nz, same GMM)
  bi       WA 50.28 UA 48.64   pure ORDER ALONE — far above chance,
                                far above diff-probe's 39.68
  uni+bi   WA 57.67 UA 55.88   delta -0.25 WA, UA -1.46

PRE-REGISTERED VERDICT FIRES: < +0.5 => no exploitable signal beyond
occupancy. INTERPRETATION: sequential-order statistics carry abundant
emotion information (50 WA!) but it is non-additive with occupancy —
cluster sequences behave as marginals-driven emissions, not ordered
syntax; there is no 'grammar' of emotion at this granularity visible
beyond what emission statistics already contain. CAVEAT (honest):
concat is a weak integrator (33k sparse vs 4k dense dims — UA -1.46
shows dilution), so a small complementary signal cannot be ruled out;
temporal-arc precedent says such signals do not survive validation.
CONSEQUENCE: transformer-over-cluster-sequences rationale severely
weakened — bigrams are the densest local-order measurement possible;
if they add nothing, longer-range learned order starts with heavy
prior against it. Frozen-representation frontier now closed in ALL
directions: static harvested, occupancy-temporal redundant, sequential
order present-but-redundant. Remaining roads: fine-tuning (feature-level
change) or scale/depth (K=32k, layer scan — both pending).


======================================================================
BALANCED-FIT LOSO RESULT (Dec 20) — NULL: codebook invariant to class mass
======================================================================
User hypothesis: GMM codebook dominated by majority-class frame mass
(hap frames ~110k vs fru ~350k per fold). Test: per-fold rebalanced fits,
method rep (exact random repetition as integer EM weights, max weight
11-14x for hap) and syn (average-of-two random same-class frames),
5-fold LOSO, control recipe (no metric edit), both idf variants.

MEAN WA/UA vs h33 unbalanced control (nz): 55.02/56.05
  rep/nz  55.11/55.79   per-fold WA deltas: +1.97/-0.74/-0.32/+0.46/-0.93
  syn/nz  54.96/55.75   per-fold WA deltas: +0.66/+0.30/+0.63/-0.14/-1.79

PRE-REGISTERED VERDICT: INCONSISTENT SIGN — NULL RESULT. rep positive in
2/5 folds, syn in 3/5 then strongly negative fold5. Means within +-0.1 WA
of control. NO UA improvement either (55.75-55.79 vs 56.05). The fold-1
+1.97 would have been a 'discovery' under single-split methodology —
LOSO killed it in four folds. Textbook demonstration of why rotation
validation is mandatory in this pipeline.

SCIENTIFIC CONTENT OF THE NULL: the codebook is nearly INVARIANT to
extreme class-mass reweighting (frames repeated up to 14x, effective
train distribution shifted by 2-3x per class) — because cluster
allocation is driven by acoustic/phonetic/speaker mass, not emotion
mass. Emotion holography extends to fit-mass: no concentration to
allocate. Synthetic averaging visibly contracts the covariance spectrum
(eigval max ~10000 vs ~12100) — averaged frames are variance-shrinking
off-manifold points; the method is geometrically impure even where it
doesn't hurt accuracy.

Class-wise postmortem: fold-1 redistribution (neu collapse, sad surge)
did NOT replicate in folds 2-5; hap recall NOT systematically improved
(rep/nz mean ~35.4 vs control ~38.75 on comparable folds) — the
minority-class benefit was fold-1 noise. Session fluctuation is
speaker/session difficulty, not class-mass artifact. Imbalance chapter
CLOSED at codebook level; classifier level was already balanced-weighted.


======================================================================
KNN LOCALITY PROBE RESULT (Dec 20) — SURPRISE: local structure is STRONG
======================================================================
Pure neighbor voting, zero training: test frame -> k nearest train
frames -> neighbor utterance-label votes -> mean-pool. Session-5 split.
Pre-registered prediction (30-45 WA, holography) VIOLATED:
  cosine/classcorr k=100:  WA 53.23 UA 52.95  — within ~4 of full pipeline!
  euclid/classcorr k=100:  WA 53.11 UA 52.86
  mahalanobis degenerates at k>=1000 (whitening amplifies noise dirs ->
    everything-sad collapse; k=100 still 51.14)
K-CURVE: monotone DECREASING from smallest k => local structure EXISTS.
REFINED HOLOGRAPHY: emotion is axis-diffuse yet GEOMETRICALLY LOCALIZED —
no single dimension carries it, but manifold regions do. First real
positive structural finding since the program began. Trained pipeline
still adds ~4 WA over naive voting — readout matters, less than believed.
Classcorr essential: raw votes leak majority base rates (fru 81-85%).


======================================================================
KNN TOP-2 / MLP READOUT / GATED FUSION RESULTS (Dec 21) — complementarity
======================================================================
TOP-2 of the pure kNN vote system (cosine/classcorr k=100): 76.46%
overall. Per-class top-2 recalls: exc 91.1, hap 86.5, fru 81.2, neu 79.3,
ang 57.6, sad 53.5. READING: kNN errors are NEAR-MISSES (true class almost
always second) except sad/ang whose errors are categorical — sad acoustics
form tight non-overlapping neighborhoods; when sad is wrong it is
confidently wrong. Ideal fusion error profile.

MLP READOUT PROBE: knn6 = 6-dim utterance feature of mean-pooled vote
shares. Small sklearn MLP on knn6 alone: WA 57.30 / UA 53.96 — SIX
NUMBERS match the entire 4096-dim GMM pipeline. LR on identical inputs:
53.60 — the +3.7 MLP gap is real nonlinear geometry in vote space
(class-interaction structure, e.g. fru-x-ang separating exc).
pooled1024 mean-frame features through same MLP: 53.23; concatenated
pooled1024+knn6: 57.49 (mean-pooling nearly redundant given votes).
LR pooled1024: 48.24 — mean-pooling is the weakest representation.

GATED LATE FUSION alpha*knn_votes + (1-alpha)*BoW-canonical (nz-idf),
fixed arithmetic mixing of utterance-level posteriors:
  a=0.0  56.25/54.95   a=0.1  56.56   a=0.2  56.62   a=0.3  56.93
  a=0.4  57.42/56.08   a=0.5  57.49/56.17   a=0.6  57.30/56.26
  a=0.8  56.44         a=1.0  53.23/52.95
THREE COMPLEMENTARITY PROOFS: (1) smooth unimodal interior peak across a
7-point grid — noise scatters, it does not arc; interior beats BOTH
endpoints rules out domination. (2) per-class redistribution is SYSTEMATIC:
sad 67->72, neu 59->65, ang 65->69 improve with alpha while exc erodes
54->48 — channels disagree about the STRUCTURE of emotion, not just noise.
(3) flat peak a in [0.4,0.6] — not fragile to mixing proportion.
Peak +1.24 WA over canonical a=0 (56.25). Fusion edge over knn6+MLP alone
is entirely UA (56.26 vs 53.96) — BoW channel carries minority-class
balance; both channels load-bearing for different metrics.
Crosscheck: a=0 reproduces December canonical 56.25/54.95 vs 56.32/55.00.
STATUS: SINGLE SPLIT, alpha grid partly test-influenced — PROVISIONAL.
Deciding experiment fusion_loso.py: 5-fold LOSO, fixed alpha grid
{0, 0.35, 0.5, 0.65, 1.0}, per-fold leakage-exact votes (same-utterance
exclusion), h33 fold-GMMs reused, knn6+MLP validated in passing.
Per-fold best-alpha table tests user's session-dependent-alpha hypothesis:
if best alpha jumps across folds the fusion is fragile even where it wins.


======================================================================
FISHER-PRUNING + K-MEDIAN PROBE RESULTS (Dec 20) — holography quantified
======================================================================
Per-dimension pruning at K=4096 (dimensions ranked by Fisher ratio,
re-fit per subset): full 1024 dims 55.87 | top-341 dims 56.88 |
top-170 56.58 | top-85 55.11. VERDICT: pruning null-to-harmful —
even the weakest half of dimensions carries usable signal; holography
quantified as roughly 1/3 of dimensions carrying independent-ish Fisher
bits, but no safe cut exists. Dimension selection is not a lever.
k-median emotion representatives (replace clusters by per-class median
positions, k medians per class): full vocab 55.31 | k=1 50.50 | k=4 54.22.
Class-central positions are LOSSY — clusters are acoustic clouds whose
shape matters, not points with class labels. Consistent with H1.


======================================================================
SCALE RESULT (Dec 21, partial: folds 1-3) — K=32768 is the biggest lever
======================================================================
balance32k control arms double as the K=32768 LOSO reference:
  control/nz per fold:  56.52 / 58.78 / 54.94
  K=4096 control/nz:    51.27 / 56.34 / 54.56   (h33 same folds)
  deltas:               +5.25 / +2.44 / +0.38   mean +2.7 so far
LARGEST single validated improvement in program history; consistent sign
across folds; concentrates in the hardest rotation (fold-1 +5.25).
Fold-2 control/v11 59.00 WA / 60.83 UA — highest LOSO fold numbers ever
recorded. July's leakage-clouded K-scaling curve VINDICATED under
rotation hygiene. H2 STATUS UPDATE: diminishing-returns curve confirmed
real but the 4k->32k step is worth +2-3 WA, not the +1-2 estimated.
Folds 4-5 pending; caveat: cross-experiment comparison, h33 fit at chunk
25k vs 8k here — magnitudes dwarf plausible numerics noise.

nz-idf INVERSION AT K=32768: v11 beats nz folds 1-2 (57.10 vs 56.52;
59.00 vs 58.78); nz wins fold 3 (54.94 vs 54.37). At K=4096 nz won all
10 comparisons. MECHANISTIC HYPOTHESIS: at 32k bins soft posterior mass
spreads so thinly that nearly every bin is nonzero in nearly every
utterance — nonzero-idf document frequencies degenerate toward uniform
(nz-idf quietly stops being an idf), while v11's >=0.5 presence threshold
retains discriminative document-frequency structure. IDF CHOICE IS
RESOLUTION-DEPENDENT — canonical recipe must re-derive at each scale.
Cheap decisive test pending (all count matrices cached in h36 outputs).

BALANCING AT K=32768 (partial): rep-control under nz per fold:
-0.95 / +1.54 / +0.06 — BUT fold-2's +1.54 nz-spike shows -0.22 under
v11 same fold: internally inconsistent (a mechanism cannot depend on
idf flavor). Noise pattern repeating at fine resolution. If folds 4-5
confirm: class-mass invariance is SCALE-INDEPENDENT — clustering is
acoustic at every resolution, answering the original user disagreement.


======================================================================
H23. GEOMETRIC LOCALITY OF EMOTION — [PARTIALLY VALIDATED, split-level]
======================================================================
COLUMN A: "use the neighbor frames voting with their source utterance
emotion label" (user, Dec 20).
COLUMN B: emotion information is locally concentrated on the embedding
manifold: nearest-neighbor frames (in cosine space) carry label evidence
without any trained machinery. Axis-diffuse (holographic per-dimension)
yet geometrically localized — the refinement of the holography doctrine.
EVIDENCE: 53.23 WA zero-training (k=100); monotone-decreasing k-curve;
top-2 76.46%; nonlinear vote-space structure (+3.7 MLP-over-LR).
OPEN: LOSO rotation (fusion_loso in flight); interaction with scale
(frame-level voting is K-independent — orthogonal to the scale lever).


======================================================================
H24. ORDER REDUNDANCY — [VALIDATED at split level, mechanistically firm]
======================================================================
Sequential order of cluster visits carries real information (bigrams
alone 50.28 WA) that is FULLY REDUNDANT with occupancy (uni+bi -0.25
vs uni). Emotion lives in WHERE frames sit, not the ORDER of visitation.
WavLM frames arrive pre-contextualized — temporal context was always
harvested implicitly. Transformer-over-cluster-IDs killed at this
granularity. See BIGRAM PROBE RESULT entry.


======================================================================
H25. OWNERSHIP-VS-MASS — the balancing nulls explained [HYPOTHESIS]
======================================================================
COLUMN A (user, Dec 21): "how do we get high quality frames for high
quality clusters, and how to balance classes — drop majority frames or
add minority frames."
MECHANISTIC HYPOTHESIS: minority-emotion frames live in acoustically
SHARED manifold regions (holography). Mass amplification (repetition)
spawns clusters in shared territory that serve whoever lives there —
mass cannot create OWNERSHIP. Hence rep/syn nulls at two resolutions.
Contrast H8/July: forced ALLOCATION (surprise-pure components by
construction) moved precision 27->60 — ownership worked where mass
failed, though July evaluation was leakage-clouded and needs redoing.
PREDICTION: only allocation-by-construction or information-weighting
can lift minority representation; any pure mass manipulation is null.
Falsifiable via H-Q2.


======================================================================
H-Q SERIES — DESIGNED (Dec 21), priority order, all on weighted-EM infra
======================================================================
H-Q1 INFORMATION-WEIGHTED FITTING: weight each train frame in the GMM
  fit by its per-frame emotion information — operationalized as the
  classcorr kNN vote confidence (max vote share), computed leakage-exact
  with same-utterance exclusion (machinery exists, votes cached).
  High-quality frames shape clusters; acoustic filler rides along.
  Direct test of "high-quality frames -> high-quality clusters".
  Nothing in the literature has run this iteration. PRIORITY 1.
H-Q2 GUARANTEED ALLOCATION (systematic H8): fit K/6 sub-codebooks per
  emotion class separately on train-only frames, concatenate into one
  codebook, encode as before. Ownership by construction — quantization
  becomes supervised, which is legitimate (train labels are legal input).
  H1 predicts what it buys: class-specific phonetic micro-states.
  Equal-sixths first; H11 saturation table can refine the split later.
H-Q3 DURATION NORMALIZATION (H9, never tested): weight frames by
  1/(utterance frame count) — every utterance casts equal vote.
  Corrects a real measured distortion (neu/sad are longer), cleanly
  separable from class balance, nearly free.
EXPERIMENT SHAPE: session-5 split probe first (~1h total on A100),
LOSO only for winners. All three replace MASS corrections with
INFORMATION corrections — the exact lesson of the nulls.
DEPRIORITIZED from the old list: H10 density trimming (garbage clusters
already absorb junk — measured; rare-event risk real); H3 block-tied
covariance (posterior-quality insensitivity measured twice); H5
contrastive reshaping (check July Drive results before building).


======================================================================
K=32768 COMPLETE LOSO RESULT (Dec 21) — both pre-registered questions close
======================================================================
Full grid, mean WA/UA across 5 folds:
  control/nz  57.26/57.43   control/v11  56.93/56.55
  rep/nz      57.37/57.10   rep/v11      56.48/55.29

SCALE — VALIDATED, largest lever in program history:
  control/nz per-fold deltas vs h33 K=4096: +5.25/+2.44/+0.38/+1.34/+1.78
  mean +2.24 WA, positive in ALL 5 folds. H2 RESOLVED: diminishing
  returns per doubling real, but cumulative 4k->32k = +2.2 WA (triple
  the estimate). Fold-5 control/nz 59.70/57.83 — strongest single
  measurement of the program, beats the K4096 fusion peak on the same
  split. Scale dominates every readout-side intervention.

nz-idf INVERSION — PARTIALLY RETRACTED: folds 1-2 favored v11
  (+0.58/+0.22) but folds 3-5 favor nz (+0.57/+0.33/+1.54); nz ahead
  on mean (+0.33 WA/+0.88 UA). No systematic inversion — the nz
  advantage NARROWS at fine resolution (+0.8 -> +0.3) but survives.
  Degeneration mechanism (thin soft mass -> uniform nz document
  frequencies) remains the plausible account of the narrowing.
  nz-idf stays canonical at both resolutions.

BALANCING — SCALE-INDEPENDENT NULL, chapter CLOSED:
  rep-control under nz:  -0.95/+1.54/+0.06/+0.33/-0.43  mean +0.11
  rep-control under v11: -1.38/-0.22/-1.09/-0.20/+0.62  mean -0.45
  Inconsistent across idf flavors within single folds (fold-2 +1.54 nz
  vs -0.22 v11 — impossible for a real mechanism). hap recall WORSE in
  all 5 folds at 32k (rep 25/34/18/42/19 vs control 36/37/22/46/26) —
  12-14x mass amplification cannot create minority ownership at any
  granularity. H25 ownership-vs-mass SURVIVES every test so far;
  H-Q1 (information weighting) and H-Q2 (allocation by construction)
  are the only live balancing mechanisms. H2/H8-mass-family closed.


======================================================================
FUSION LOSO RESULT (Dec 21) — COMPLEMENTARITY VALIDATED; knn6+MLP EMERGES
======================================================================
5-fold LOSO, fixed alpha grid, leakage-exact per-fold votes, K=4096 BoW.
Mean WA/UA: a0.0 54.62/55.49 | a0.35 55.36/55.93 | a0.5 55.82/56.15 |
a0.65 56.14/56.43 | a1.0 53.49/53.29.
PRE-REGISTERED VERDICT: interior alpha beats BOTH endpoints in 4/5 folds
=> complementarity session-robust — SECOND validated upgrade in program
history (after nz-idf; scale is the third). Per-fold a0.5-minus-a0:
+2.92/+1.10/+0.76/-0.66/+1.91 — positive in 4/5 even at the a-priori
center alpha; validation does not depend on tuning. Fold-4 is the honest
exception (best alpha 0.35, high-alpha negative) — user's session-
dependent-alpha hypothesis partially confirmed; complementarity is strong
in 4 rotations, absent in one.
CAVEATS: h33 fold-GMMs absent on run account, refit per fold — a0
absolute mean sits -0.4 below h33 canonical (fit jitter); within-fold
comparisons exact. Alpha grid was fixed a priori; selecting 0.65 post-hoc
inflates slightly — a0.5 numbers are the clean claim.
THE UNEXPECTED RESULT: knn6+MLP — 6-dim pooled vote shares through a tiny
MLP — mean WA 56.27/UA 54.17 across folds (57.17/57.23/54.24/55.42/57.30),
BEATING every BoW-fusion row on WA and nearly matching the K=32768 full
pipeline (57.26). Fold-1 hardest rotation: 57.17 vs best fusion 54.33.
The nonparametric locality channel with nonlinear readout is a first-class
system in its own right — its weakness is UA (54.17 vs fusion 56.43):
raw-vote fusion carries the minority-class balance. H23 geometric
locality upgraded to [VALIDATED — LOSO]. Open v2 questions: fuse BoW
with knn6+MLP posteriors instead of raw votes; composite endgame
K32k-BoW + knn channel (orthogonal levers — scale + locality).
WITHIN-PARADIGM CHAPTER CLOSED: the frozen representation is now
harvested by three validated levers (scale, nz-idf, locality fusion).
Next frontier per the error-budget decomposition: representation
ceiling (Q1), prosodic-scale temporal structure (Q2), acoustic-factor
decomposition (Q3) — measurements robust by construction.
