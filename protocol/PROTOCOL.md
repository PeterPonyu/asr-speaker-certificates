# Analysis protocol (fixed before any of its decodes was run)

Written 2026-11-04, before any of the re-decoded data listed below existed on disk.
Committed to the author's repository before any result file existed.

## Why a new protocol

An earlier version of the study chose its testing procedure after a pilot on the same
calibration pool, built its threshold grid from the calibration scores themselves,
and reported Whisper and Belle-whisper decodes whose detokenizer replaced the final
character of 31 to 52% of hypotheses with U+FFFD. Every result is therefore
recomputed from new decodes under the fixed procedure below; the earlier results are not used.

## Data

- Decodes: SeACo-Paraformer-large (`paraformer-zh`), SenseVoice-Small, Belle-whisper-large-v3-zh
  and Whisper-large-v3, decoded greedily on one RTX 5090 Laptop GPU by `decode/*_r1.py`.
  The decoders store per-token log-probability, Shannon entropy, the Tsallis sum (q = 1/3) and
  the second-largest posterior for the 1-best hypothesis. Any Whisper-family hypothesis that
  still contains U+FFFD is counted and reported.
- Loss: per-utterance CER after normalizer v2 (`asrr1/textnorm.py`), clipped to [0, 1].
- Corpora: AISHELL-1 dev (40 speakers) and test (20 speakers); THCHS-30 test (10 speakers);
  ST-CMDS utterances recovered from an archive prefix (random member order); AISHELL-1 test
  mixed with ESC-50 noise at -5, 0, 5, 15 and 25 dB SNR (paired: one noise excerpt per
  utterance, scaled to every SNR).

## Certificates

- Threshold grid: K = 200 quantiles of the TUNE-split scores, from 100% down to 10% tune
  acceptance, plus an accept-all point. The calibration data never enter the grid.
- Utterance-level statistic: Y_u = alpha + (l_u - alpha) 1{s_u >= lambda}.
- Speaker-level statistic: Y_j = alpha + mean over speaker j of (l_u - alpha) 1{s_u >= lambda}.
- Primary procedure: Bonferroni Learn-then-Test, the union of Hoeffding-Bentkus at delta/2 and
  empirical-Bernstein at delta/2 (valid whatever procedure an analyst would have preferred).
  Secondary (reported for power comparison only): HB, EB and the betting test (WSR) each at
  delta, under Bonferroni and fixed-sequence testing.
- delta = 0.1. Targets alpha in {1, 1.5, 2, 3, 5, 10}%.
- Primary score s1 (mean token log-probability). Comparison scores: s2, mean token probability,
  Gibbs entropy (linear and exponential normalization), Tsallis entropy (q = 1/3), top-2 margin,
  a logistic confidence-estimation module predicting P(CER = 0), and a gradient-boosted CER
  regressor. Both learned scores are trained on the tune split only.
- Uncertified baseline: the most permissive grid point whose calibration accepted macro-CER is
  at most alpha.
- Shift monitor: two-sample Kolmogorov-Smirnov distance between calibration and evaluation
  score distributions; warning above 0.15.

## Designs

- AISHELL-1 in-domain: 20 reseeds; seed r splits the 40 dev speakers 20/20 into tune and
  calibration; evaluation on the official 20-speaker test split.
- AISHELL-1 speaker repartition: 50 reseeds; the 60 dev+test speakers are split 20/20/20 into
  tune, calibration and evaluation.
- ST-CMDS speaker budget: speakers with at least 10 recovered utterances, each reduced to
  exactly 10 random utterances (so speaker-weighted and utterance-pooled risks coincide);
  50 reseeds; per reseed 100 tune speakers, 300 evaluation speakers, and nested calibration sets
  of J in {10, 20, 50, 100, 200, 300, all remaining} speakers.
- Stress tests (transfer, not certificates): the AISHELL-1-calibrated gate applied to the noisy
  AISHELL-1 test conditions, THCHS-30 and ST-CMDS; plus target-corpus recalibration where the
  target has disjoint speakers to calibrate on.

## Events

- Violation (empirical): accepted-set macro-CER on the evaluation set exceeds alpha
  (speaker-weighted for the speaker-level certificate). This is a finite-sample proxy for the
  population event in the guarantee; its speaker-bootstrap uncertainty is reported.
- Binding target: alpha below the evaluation set's full-set macro-CER, so accepting everything
  would violate.

## Amendment 1 (2026-11-04, still before any new decode exists)

Network bandwidth (about 0.6 MB/s) forces two data reductions, fixed here before decoding:
- AISHELL-1 dev: the first of the two lhotse shards of the public `yuekai/aishell` copy
  (10,000 of the 14,326 dev utterances, all 40 speakers). The test split is used in full
  (7,176 utterances, 20 speakers). Every utterance is cross-checked against the earlier
  decodes for identity of reference text and duration.
- Noise: ESC-50 fold 1 only (400 clips, eight per class for all 50 classes), extracted from
  a prefix of the official archive.
- ST-CMDS: a 1.25 GB prefix of the archive (random member order).
Nothing else in the protocol changes.

## Amendment 2 (2026-11-04, still before any new decode exists)

- Pre-filter (kept from the earlier design): a hypothesis whose normalized text is more than
  20% non-CJK characters is refused and removed from the tune, calibration and evaluation sets
  alike; counts are reported. Empty hypotheses carry no score and are deferred.
- Added comparison score: Tsallis entropy (q = 1/3) with minimum aggregation over tokens, the
  configuration recommended by Laptev and Ginsburg (rank-equivalent to their exponential
  normalization under minimum aggregation).

## Amendment 3 (2026-11-04, after a 96-utterance smoke decode, before any certificate was computed)

- Model identity: the `funasr/paraformer-zh` checkpoint on the Hugging Face hub is
  Paraformer-large (FunASR class `Paraformer`, sha256 5bba782a...), not SeACo-Paraformer, which the
  ModelScope alias of the earlier pipeline resolved to. Paraformer-large is used. In the smoke test
  92 of 96 THCHS-30 hypotheses were identical to the earlier SeACo decode.
- Feature extraction uses the kaldi-native-fbank backend of FunASR (torchaudio is not installed).

## Amendment 4 (2026-11-04, before any certificate on ST-CMDS was computed)

The ST-CMDS archive stores the audio file and the transcript file of an utterance as separate members at
independent random positions, so a prefix holding a fraction p of the archive yields complete utterances
for only about p^2 of them: the 1.25 GB prefix (p = 0.15) gave 2,342 complete utterances, too few for
ten utterances per speaker. (A first speaker-budget run on that manifest stopped with an error before
producing any result, because almost no speaker had ten complete utterances.) The prefix is extended to
3.0 GB (p = 0.36, about 16 complete utterances per speaker on average). Nothing else changes.

## Amendment 5 (2026-11-04, before any ST-CMDS certificate was computed)

The speaker-budget experiment also reports fixed-sequence testing with HB and with the betting test as
power comparisons (the primary procedure is unchanged). Reason: with K = 200 grid points the Bonferroni
level delta/K raises the speaker requirement above the universal bound of Proposition 1, which
fixed-sequence testing approaches.

## Amendment 6 (2026-11-04, before any ST-CMDS certificate was computed)

The 3.0 GB prefix yields complete utterances for 443 speakers, all of them with at least ten (13,720
utterances for Paraformer after the pre-filter). That is fewer than the 450 speakers the split above
requires; the speaker-budget runs on this manifest stopped at that size check before computing anything.
The split per reseed becomes 200 evaluation speakers, a calibration pool of 200 speakers with nested
calibration sets of J in {10, 20, 50, 100, 200}, and the remaining speakers (43 here; at least 30 required)
as the tune set that fixes the grid. Nothing else changes.

## Amendment 7 (2026-11-04, after the speaker-budget results, before any tune-ordered result)

The pre-specified fixed-sequence order starts at the strictest grid point. For the linearized selective
risk the margin there is pi(alpha - R), with pi about 0.1, so at the speaker level the first test already
fails (p = 0.22-0.97 at J = 200) and nothing is certified. Secondary procedures are added. Each is a
fixed-sequence test whose order is set on the tune split: start at the grid point with the largest
tune-split margin alpha - mean(Y) (same level and target), then move toward larger acceptance in grid
order, and stop at the first non-rejection. They are run with HB, EB, the betting test, and the HB/EB
union at delta/2 each. They are valid because the order depends only on the tune split, which is
disjoint from the calibration units. They run in every experiment and for every recognizer and are
reported whatever they show. The primary procedure is unchanged.

## Amendment 8 (2026-11-04, before any noisy development-set decode exists)

In-condition certificates under noise. The AISHELL-1 development utterances are mixed with ESC-50
fold 1 at 5 dB and 0 dB, with the same mixing procedure as for the test split (clip seed 20261105). Per
reseed the gate is tuned and calibrated on the noisy development speakers (same 20/20 speaker splits),
then evaluated on the test split at the same signal-to-noise ratio. Score s1, all procedures.

## Amendment 9 (2026-11-04, before it runs)

Utterances per speaker. The speaker-budget experiment is repeated with m = 5 and m = 20 utterances per
speaker; 414 speakers have at least 20. Each repeat uses 180 evaluation speakers, a pool of 200 and the
remaining speakers as tune, with J in {10, 20, 50, 100, 200}. This is a secondary analysis.
Also descriptive and not part of any certificate: error-detection AUROC (CER > 0) and the area under
the risk-coverage curve of every confidence measure on the AISHELL-1 test split.

## Amendment 10 (2026-11-04, before these analyses run)

- Utterance-exchangeable control: the 60 AISHELL-1 development and test speakers are pooled and their
  utterances split at random, by utterance, into equal tune, calibration and evaluation thirds (50 reseeds,
  score s1, all procedures). Here the utterance-level assumption holds by construction, so this checks the
  certificate under its own assumption.
- Cluster-aware uncertified baseline: the most permissive grid threshold whose speaker-bootstrap 90% upper
  bound on the calibration accepted-set macro-CER (500 resamples of calibration speakers) is at most alpha.
  It is reported beside the tuned threshold in every AISHELL-1 design.
- Descriptive: the intraclass correlation of utterance CER by speaker (one-way ANOVA estimator) with the
  implied design effect on AISHELL-1 and ST-CMDS, and the calibration-to-evaluation CER gap of the
  official test split compared with the 50 random held-out partitions.

## Amendment 11 (2026-11-04, after the author's audit of the draft, before these analyses run)

- Per-speaker spread, descriptive: for the primary certificate at each recognizer's lowest target met in every clean
  draw, the share of AISHELL-1 test speakers whose own accepted-set CER exceeds the target, and the largest
  per-speaker accepted-set CER, averaged over the 20 draws.
- Confidence level: the in-domain design rerun with delta = 0.05 and delta = 0.2 (score s1; primary union, its
  tune-ordered variant and the tune-ordered betting test), to report how much traffic each confidence level costs.

## Amendment 12 (2026-11-05, before any analysis below runs)

Written before the full ST-CMDS archive and the Common Voice files exist on disk, before any decode of them, and
before any result of the procedures, scores and baselines below has been computed on any data. Everything listed
here is reported whatever it shows. The primary procedure (HB/EB union, Bonferroni) and score s1 are unchanged.

New data.
- A1, full ST-CMDS. The complete archive (8,231,662,593 bytes, OpenSLR 38) replaces the prefix. Utterances already
  decoded keep their decodes; the others are decoded with the same decoders. Speaker budget per reseed (50 reseeds):
  100 tune speakers, 200 evaluation speakers, and a calibration pool of up to 400 of the remaining speakers with
  nested calibration sets J in {10, 20, 50, 100, 200, 400} (capped at the pool size); m in {5, 10, 20, 50}
  utterances per speaker, each speaker reduced to exactly m random utterances (speakers with fewer are dropped for
  that m). The full-corpus results replace the prefix results in the main text, whatever they show; the prefix
  results move to the supplement. The AISHELL-1-calibrated stress test on ST-CMDS keeps the prefix utterances.
- A2, Common Voice 17.0 zh-CN, dev and test splits (CC0-1.0; files from the Hugging Face mirror
  fsicoli/common_voice_17_0 at revision 8262c16b, sha256 checked against the mirror's LFS records). MP3 is decoded
  to 16 kHz mono; all four recognizers, the same decoders, normalizer and pre-filter. Speakers are the client ids.
  Designs, 50 reseeds each, score s1, all procedures, both levels:
  (i) official split: tune and calibration speakers drawn 50/50 from the dev speakers, evaluation on the test
  speakers (a transfer to new speakers for the utterance-level certificate); (ii) speaker budget: dev and test
  speakers pooled, 20% of the speakers as tune, 1,000 evaluation speakers (fewer if the pool is smaller, then half
  of the non-tune speakers), nested calibration sets J in {20, 50, 100, 200, 400, 800, all remaining}, every
  utterance of a speaker kept (the speaker-level risk is then the ratio of means of eq. (8)); (iii) the
  utterance-exchangeable control: utterances of all speakers split at random into thirds.
- A3, held-out noise. ESC-50 fold 2 is mixed into the AISHELL-1 development split at 5 and 0 dB (procedure of
  Amendment 8, clip seed 20261106); the gate is tuned and calibrated on these and evaluated on the test split mixed
  with fold 1 at the same SNR, so that calibration and evaluation noise clips are disjoint. Score s1, all procedures.

New procedures (secondary; on A1 and A2 they are pre-specified, since those data do not exist yet).
- Peak test: a single hypothesis at the grid point with the largest tune-split margin alpha - mean(Y), tested at
  level delta with HB, EB, betting, and the HB/EB union at delta/2 each. It certifies that threshold or nothing. It
  is the first step of the tune-ordered tests of Amendment 7 without the later steps toward larger acceptance.
- Fallback test (Wiens 2003): ordered hypotheses as in Amendment 7 (tune-margin peak first, then toward larger
  acceptance). Weights: 1/2 on the peak and 1/2 spread equally over the eight grid points nearest to it on the
  stricter side, ordered from the peak outward and tested before the steps toward larger acceptance; the steps
  toward larger acceptance carry weight zero and inherit the level of a rejected predecessor. Level of hypothesis i:
  delta*w_i plus the level of hypothesis i-1 if that was rejected. The certificate is the most permissive rejected
  grid point. HB, EB, betting, and the HB/EB union at delta/2 each.
- SGR (Geifman and El-Yaniv 2017): binary search over the sorted grid with ceil(log2 K) tests, each at level
  delta/ceil(log2 K), with HB p-values on Y; move to the more permissive half after a rejection and to the stricter
  half otherwise; the certificate is the most permissive rejected point. Utterance and speaker level.
- Validity check before any real-data run: each new procedure is applied to 2,000 simulated calibration samples
  from a known population at every target; its family-wise error must not exceed delta plus three Monte Carlo
  standard errors. A procedure that fails is not run on real data, and the failure is reported.

New scores and baselines (in-domain AISHELL-1 design and A2 (i); all targets; primary union and tune-ordered union).
- Neural estimator: per token the log-probability, entropy, Tsallis confidence, second-largest posterior,
  log-probability minus log second posterior, and relative position; a two-layer bidirectional GRU (hidden size 32),
  mean and minimum pooling, a linear output with sigmoid predicting the clipped utterance CER, trained with binary
  cross-entropy on the fractional target (Adam, learning rate 1e-3, batch 64, at most 30 epochs, early stopping with
  patience 3 on a random 20% of the tune speakers). Trained per recognizer and reseed on the tune split only; score =
  minus the predicted CER. Its AUROC and AURC are reported with the other measures.
- Hidden-state estimator (Whisper and Belle-whisper only, decided after the neural estimator has run, and reported
  whatever it shows if run): the same model with the decoder's last-layer hidden state per generated token added to
  the inputs, from a re-decode of the AISHELL-1 development and test splits.
- Agreement score: for Paraformer and SenseVoice, one minus the CER between the two recognizers' normalized
  hypotheses of the same utterance, used as a score for each of them.
- CLT threshold (uncertified): the most permissive grid point whose calibration accepted macro-CER plus 1.2816
  standard errors (normal approximation, utterances treated as independent) is at most alpha.
- Oracle acceptance (descriptive, not a procedure): the largest acceptance on the evaluation set whose accepted-set
  macro-CER is at most alpha, the price of certification.

Reporting, descriptive, from existing results.
- Shift monitor counted per recognizer and condition as well as per target; KS distances to three decimals.
- Accepted traffic also in reference characters and in audio minutes; the number of accepted utterances whose loss
  is clipped at 1; refused utterances in every denominator; the Whisper decoding settings.
- Wilson 95% intervals for every violation rate, with the note that draws re-split the same speakers.
- The exact Bonferroni budget (delta/K) sum_k (1 - rho_k)^(-n) on the actual grid for an error-free recognizer.
- A speaker-level table for the AISHELL-1 in-domain design.

## Amendment 13 (2026-11-05, after the full ST-CMDS manifest was built, before any full-corpus result exists)

Correction of the ST-CMDS speaker key. Speakers were keyed by the participant number in the file name (characters
9-14 of the stem, e.g. P00001). The full manifest has 102,600 utterances but only 443 such numbers, whereas the
corpus documents 855 speakers with 120 utterances each. The letter after the number (A or I) marks the recording
platform (Android or iOS; field DIR of the per-utterance .metadata files in the archive), and the number is a
separate counter on each platform: number plus letter gives exactly 855 sessions of exactly 120 utterances
(indices 1-120), with speaker metadata (sex, age, device) constant within every session. For the 412 numbers that
occur on both platforms the two sessions belong to different people: their recorded sex differs in 221 of the
412 pairs and sex and age agree in only 29 (session table in manifests/stcmds_source/stcmds_sessions.tsv). The old
key therefore merged two speakers for 412 of the 443 numbers. From now on the speaker is number plus letter
(characters 9-15), for the prefix and for the full archive (decode/fix_stcmds_speaker_key.py rewrites the
speaker_id field of the manifests and decode files; nothing else in a record changes).

Consequences, fixed before any of the analyses below is rerun:
- A1 runs exactly as specified in Amendment 12 with 855 speakers (100 tune, 200 evaluation, a pool of 400 and nested
  J in {10, 20, 50, 100, 200, 400}); with the old key its pool would have been capped at 143.
- Every ST-CMDS result that groups utterances by speaker is recomputed with the corrected key: the prefix speaker
  budgets of Amendments 6, 7, 9 and 12, the speaker ICC, and the speaker-level rows of the AISHELL-1-calibrated
  transfer to ST-CMDS (the in-domain result files are rerun as they were produced). Utterance-level results do not
  depend on the key; the reruns must reproduce every other row exactly, and this is checked. With the corrected key
  the prefix holds 855 speakers with 6-30 utterances each (median 16): 813 with at least ten and 159 with at least
  twenty. The prefix budgets therefore run for m = 10 (Amendment 6 split) and m = 5 (Amendment 9); m = 20 is not
  possible on the prefix and is covered by the full archive (m = 5, 10, 20, 50). The prefix results go to the
  supplement as Amendment 12 specifies.
- The results computed with the old key are kept in results/superseded_speaker_key/ for the record and are not
  reported as speaker-level results. The per-utterance table of the code release 1.0.0 carries the old key; the
  next release corrects it and states the correction.

## Amendment 14 (2026-11-05, before it runs)

The speaker-level validity configurations of Amendment 12 (60 and 300 simulated speakers) certify a binding target
in almost no sample (at most 0.1% of the samples at 3%), so their family-wise error check cannot fail at the targets
that matter. One more speaker-level configuration is added, with the same population model and code: 2,000
calibration speakers of ten utterances each and 300 tune speakers, 2,000 samples, every procedure and target. It is
a validity check only; the same pass rule applies (family-wise error at most delta plus three Monte Carlo standard
errors), and it is reported whatever it shows. The existing configurations are rerun unchanged (their seeds do not
depend on the new one).
