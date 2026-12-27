#!/usr/bin/env bash
# Amendment 12 A1 on the GPU server: manifest of the full ST-CMDS archive and decodes of EVERY utterance with the
# four recognizers (two lanes on the GPU). The laptop keeps its own decodes for the 13,723 utterances it already
# has; the server's decodes of those utterances serve as the consistency check (compared on the laptop). Ends with
# a compressed bundle and its sha256, which the laptop fetches.
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
MOD=${ASR_MODELS:-$W/data/models}
PY=$MOD/venv-asrgate/bin/python
cd "$W"
exec > >(tee -a logs/job.log) 2>&1
t0=$(date +%s); stamp() { echo "[$(( $(date +%s) - t0 ))s] $*"; }
[ -f manifests/stcmds_full.jsonl ] || "$PY" decode/build_manifests_a12.py stcmds_full
stamp "manifest: $(wc -l < manifests/stcmds_full.jsonl) utterances"
dec() {  # recognizer, manifest, output: the commands of decode/run_decodes.py
  case "$1" in
    paraformer) "$PY" decode/decode_funasr_r1.py --backbone paraformer --model "$MOD/paraformer-zh" --manifest "$2" --out "$3" --batch 32 ;;
    sensevoice) "$PY" decode/decode_funasr_r1.py --backbone sensevoice --model "$MOD/SenseVoiceSmall" --manifest "$2" --out "$3" --batch 32 ;;
    whisper)    "$PY" decode/decode_whisper_r1.py --model "$MOD/whisper-large-v3" --manifest "$2" --out "$3" --batch 24 ;;
    belle)      "$PY" decode/decode_whisper_r1.py --model "$MOD/Belle-whisper-large-v3-zh" --manifest "$2" --out "$3" --batch 24 ;;
  esac
}
NG=$(nvidia-smi -L | wc -l)
lane() {  # GPU index, recognizers...
  local g=$1; shift
  for bb in "$@"; do
    CUDA_VISIBLE_DEVICES=$g dec "$bb" manifests/stcmds_full.jsonl "decoded/box_${bb}_stcmds_full.jsonl" > "logs/decode_$bb.log" 2>&1
    stamp "$bb done: $(wc -l < "decoded/box_${bb}_stcmds_full.jsonl") records"
  done
}
if [ "$NG" -ge 2 ]; then lane 0 whisper paraformer & p1=$!; lane 1 belle sensevoice & p2=$!
else lane 0 paraformer sensevoice & p1=$!; lane 0 whisper belle & p2=$!
fi
# wait for the two lanes only: a bare `wait` also waits for the tee process substitution above, which never exits
# while this script runs (a first run deadlocked here after all decodes had finished)
wait "$p1" "$p2"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > logs/gpu.txt
"$PY" -c "import torch, transformers, funasr; print(torch.__version__, transformers.__version__, funasr.__version__)" > logs/versions.txt
tar -cf - manifests/stcmds_full.jsonl manifests/stcmds_full_integrity.json decoded/box_*_stcmds_full.jsonl logs \
  | pigz -6 > $HOME/stcmds_full_bundle.tar.gz
sha256sum $HOME/stcmds_full_bundle.tar.gz > $HOME/stcmds_full_bundle.sha256
stamp "bundle $(du -h $HOME/stcmds_full_bundle.tar.gz | cut -f1)"
echo "JOB DONE"
