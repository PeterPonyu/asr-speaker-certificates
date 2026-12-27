"""Analysis library for speaker-level error-rate certificates in ASR accept/defer triage.

Modules
-------
textnorm  CER text normalization (v2: NFKC, OpenCC t2s, punctuation strip,
          Latin upper-casing, digit-for-digit numerals) and CER.
pvalues   Valid p-values for H0: E[Y] >= alpha, Y in [0, 1]:
          Hoeffding-Bentkus, empirical-Bernstein, and a betting (WSR) test.
ltt       Learn-then-Test over a pre-specified threshold grid, with
          utterance-level or speaker-level (cluster) statistics.
budget    Information-theoretic lower bound on the number of exchangeable
          calibration units (utterances or speakers) any distribution-free
          certificate needs.
scores    Utterance confidence scores from per-token posterior statistics.
"""
