#!/usr/bin/env bash
# One-time setup of the GPU server for the Amendment 12 ST-CMDS decodes (protocol/PROTOCOL.md).
# Everything large is fetched by the server itself from the original sources; the laptop sends only the code.
#   * recreates the laptop's paths, so the code runs unchanged;
#   * Python 3.13.7 with the laptop's exact packages: torch 2.12.1+cu130 from the PyTorch index with its own CUDA
#     libraries, then the 88 resolved packages of remote/requirements_box_notorch.lock with --no-deps (torchaudio
#     stays absent, as on the laptop, so FunASR uses the same feature back-end);
#   * the four checkpoints at pinned hub revisions, exactly the laptop's file set, sha256-verified;
#   * the full ST-CMDS archive from the OpenSLR mirrors, size- and gzip-verified.
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
MOD=${ASR_MODELS:-$W/data/models}
CORP=${ASR_CORPORA:-$W/data/corpora}
VENV=$MOD/venv-asrgate
LOG=$W/logs/setup.log
mkdir -p "$MOD" "$CORP/downloads" "$CORP/stcmds" "$W/decoded" "$W/manifests" "$W/logs"
exec > >(tee -a "$LOG") 2>&1
t0=$(date +%s); stamp() { echo "[$(( $(date +%s) - t0 ))s] $*"; }
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq aria2 pigz rsync curl ca-certificates > /dev/null
stamp "system packages ready"

# ST-CMDS archive in the background while the environment is installed
ARC="$CORP/downloads/ST-CMDS-20170001_1-OS.tar.gz"
( if [ ! -f "$ARC.ok" ]; then
    aria2c -q -c -x 16 -s 16 -k 64M --file-allocation=none -d "$CORP/downloads" -o ST-CMDS-20170001_1-OS.tar.gz \
      https://www.openslr.org/resources/38/ST-CMDS-20170001_1-OS.tar.gz \
      https://openslr.elda.org/resources/38/ST-CMDS-20170001_1-OS.tar.gz \
      https://openslr.trmal.net/resources/38/ST-CMDS-20170001_1-OS.tar.gz
    [ "$(stat -c %s "$ARC")" -eq 8231662593 ] && pigz -t "$ARC" && touch "$ARC.ok"
  fi ) > "$W/logs/stcmds_download.log" 2>&1 &
DL_PID=$!

command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.13.7
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.13.7
uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu130 "torch==2.12.1+cu130"
uv pip install --python "$VENV/bin/python" --no-deps -r "$W/remote/requirements_box_notorch.lock"
if "$VENV/bin/python" -c "import torchaudio" 2> /dev/null; then echo "torchaudio present: removing"; uv pip uninstall --python "$VENV/bin/python" torchaudio; fi
"$VENV/bin/python" - <<'EOF'
import torch, transformers, funasr, numpy, librosa, soundfile
assert torch.__version__ == "2.12.1+cu130", torch.__version__
assert transformers.__version__ == "5.12.1" and funasr.__version__ == "1.4.21" and numpy.__version__ == "2.2.6"
assert torch.cuda.is_available()
print("environment OK:", torch.__version__, torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
EOF
stamp "python environment verified"

# checkpoints at pinned revisions, the laptop's file set, sha256-verified
declare -A REPO=([paraformer-zh]=funasr/paraformer-zh [SenseVoiceSmall]=FunAudioLLM/SenseVoiceSmall
                 [Belle-whisper-large-v3-zh]=BELLE-2/Belle-whisper-large-v3-zh [whisper-large-v3]=openai/whisper-large-v3)
for d in "${!REPO[@]}"; do
  rev=$("$VENV/bin/python" -c "import json; print(json.load(open('$W/remote/model_revisions.json'))['$d'])")
  files=$(awk -v d="$d" '{split($2, p, "/"); if (p[1] == d) print p[2]}' "$W/remote/model_sha256.txt")
  "$VENV/bin/hf" download "${REPO[$d]}" $files --revision "$rev" --local-dir "$MOD/$d" > /dev/null
done
( cd "$MOD" && sha256sum -c "$W/remote/model_sha256.txt" ) > "$W/logs/model_check.txt"
if grep -q -v ": OK$" "$W/logs/model_check.txt"; then echo "MODEL CHECKSUM MISMATCH"; exit 3; fi
stamp "32 model files verified"

wait "$DL_PID" || true
[ -f "$ARC.ok" ] || { echo "ST-CMDS DOWNLOAD FAILED (see logs/stcmds_download.log)"; exit 4; }
stamp "ST-CMDS archive verified (8,231,662,593 bytes, gzip OK)"
echo "SETUP DONE"
