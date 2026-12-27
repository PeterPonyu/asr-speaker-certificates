# Speaker-level error-rate certificates for ASR accept/defer triage

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23968095.svg)](https://doi.org/10.5281/zenodo.23968095)

Code and data for the paper *Accept/Defer Triage for Mandarin ASR with Speaker-Level Error-Rate Certificates*.
Every version is archived at Zenodo with its per-draw results; [doi:10.5281/zenodo.23968095](https://doi.org/10.5281/zenodo.23968095)
resolves to the latest one.

An accept/defer gate accepts a transcription when its confidence score clears a threshold and sends the rest to a
person. This repository computes Learn-then-Test certificates for the character error rate (CER) of the accepted
transcriptions, at the utterance level and at the speaker level. It also contains the unit-budget bound and the
complete experiments of the paper, for four recognizers (Paraformer-large, SenseVoice-Small, Whisper-large-v3 and
Belle-whisper-large-v3-zh) on AISHELL-1, THCHS-30, ST-CMDS (a partial download and the full archive), Common Voice
17.0 zh-CN and ESC-50 noise.

In ST-CMDS, a speaker is the participant number together with the recording platform letter in the file name, which gives
the 855 speakers of 120 utterances that the corpus documents (protocol, Amendment 13).

## Contents

| Path | What it holds |
|---|---|
| `asrr1/` | library: text normalizer and CER, p-values (Hoeffding–Bentkus, empirical Bernstein, betting), Learn-then-Test procedures, unit budget, confidence scores, data loading |
| `decode/` | manifest builders, noise mixing, decoders that store per-token posterior statistics, and the decode runner |
| `experiments/` | in-domain, held-out-speaker, utterance-control, noise-recalibration and speaker-budget designs, and the runner |
| `analysis/` | aggregation into tables and numbers, figures with an automated layout check, descriptive analyses |
| `protocol/PROTOCOL.md` | the analysis protocol, written before any decode, with every later amendment |
| `data/per_utterance_scores*.csv.gz` | per utterance: recognizer, set, speaker, CER, edit counts, all confidence scores and the features of the learned estimators; no transcript text (two files, `_a12` for Common Voice and the full ST-CMDS archive; in the Zenodo record, to be placed in `data/`) |
| `data/stcmds_sessions.tsv` | the 855 ST-CMDS sessions with participant number, platform, sex, age and device, from the archive's metadata files |
| `remote/` | environment, checkpoint revisions with checksums, and the job that decoded the full ST-CMDS archive on a GPU server |
| `results/` | aggregated results; the full per-draw results are in the archived release |

## Reproducing the results

Python 3.11+, see `requirements.txt`. Without any audio or recognizer, every certificate, table and figure can be
recomputed from the per-utterance table. The `decoded/` paths in the commands name decode files; when a file is absent,
the loader reads the same arrays from the table.

```bash
pip install -r requirements.txt
# one design for one recognizer, about 30 s
python experiments/exp_aishell.py --backbone paraformer --dev decoded/paraformer_aishell_dev.jsonl \
    --test decoded/paraformer_aishell_test.jsonl --design indomain --scores s1
# every design for every recognizer, several hours on a CPU; RUN_PAR sets the number of parallel jobs
RUN_PAR=4 python experiments/run_experiments.py
# tables, numbers and figures from the per-draw results
python analysis/aggregate.py && python analysis/fig_results.py all
```

The reruns at other confidence levels set `ASRR1_DELTA` and a result tag, for example `ASRR1_DELTA=0.05` with
`--design indomain --scores s1 --tag _d0.05`. The descriptive analyses are `analysis/selective_metrics.py`,
`analysis/speaker_icc.py` and `analysis/per_speaker.py`; run them before the aggregation.

To skip the experiments, extract `asr-speaker-certificates-results-1.0.1.tar.gz` from the Zenodo record into the
repository root; it fills `results/` with the per-draw results of the paper. The aggregation writes the tables and a
file of every reported number to `article/generated/`, and the figures to `article/figures/`; each figure passes
an automated check for overlapping text and marks. To decode from audio, download the corpora and the released
checkpoints, set `ASR_CORPORA` and `ASR_MODELS`, and run `decode/run_decodes.py`. The corpora are not redistributed
here.

## Citation

If you use this code or the per-utterance table, please cite the archived version, [doi:10.5281/zenodo.23968095](https://doi.org/10.5281/zenodo.23968095);
`CITATION.cff` holds the same reference.

## License

MIT for the code. The per-utterance table contains only numbers derived from the public corpora; their own licenses
apply to the audio and transcripts.
