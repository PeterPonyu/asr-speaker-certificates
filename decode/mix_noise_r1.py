"""Paired additive-noise mixtures of a test manifest with ESC-50 clips.

For every utterance (processed in sorted utt_id order with one seeded RNG)
one noise excerpt is drawn ONCE: a random ESC-50 clip (resampled to 16 kHz),
tiled when shorter than the utterance and cropped at a random offset. The
same excerpt is then scaled to every requested SNR, so SNR is the only
factor that varies across conditions. SNR = 20 log10(rms(s)/rms(n)).
If a mixture would clip, the whole mixture is scaled down (SNR preserved).
Outputs FLAC files and one manifest per SNR (manifest fields are copied
from the input manifest; 'wav' and 'condition' are replaced).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def load16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return x.astype(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--esc50-audio", required=True)
    ap.add_argument("--snrs", default="-5,0,5,15,25")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261104)
    a = ap.parse_args(argv)
    snrs = [float(s) for s in a.snrs.split(",")]
    items = sorted((json.loads(l) for l in open(a.manifest)), key=lambda r: r["utt_id"])
    clips = sorted(str(p) for p in Path(a.esc50_audio).glob("*.wav"))
    # ESC-50 fold 1: 400 clips, eight per class for all 50 classes
    assert len(clips) == 400, f"expected the 400 ESC-50 fold-1 clips, found {len(clips)}"
    cache = {}
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    mans = {}
    for snr in snrs:
        d = out / f"snr{int(snr):+d}"
        d.mkdir(parents=True, exist_ok=True)
        mans[snr] = open(out / f"manifest_snr{int(snr):+d}.jsonl", "w")
    log = open(out / "noise_assignment.jsonl", "w")
    for it in items:
        s = load16k(it["wav"])
        k = int(rng.integers(0, len(clips)))
        if k not in cache:
            cache[k] = load16k(clips[k])
        nz = cache[k]
        if nz.size < s.size:
            nz = np.tile(nz, int(np.ceil(s.size / nz.size)))
        start = int(rng.integers(0, nz.size - s.size + 1))
        nz = nz[start:start + s.size]
        rs = np.sqrt(np.mean(s ** 2)) + 1e-12
        rn = np.sqrt(np.mean(nz ** 2)) + 1e-12
        log.write(json.dumps({"utt_id": it["utt_id"], "clip": Path(clips[k]).name,
                              "offset": start, "clip_rms": float(rn)}) + "\n")
        for snr in snrs:
            g = rs / (rn * 10 ** (snr / 20.0))
            m = s + g * nz
            peak = np.max(np.abs(m))
            if peak > 0.999:
                m = m * (0.999 / peak)
            p = out / f"snr{int(snr):+d}" / f"{it['utt_id']}.flac"
            sf.write(str(p), m.astype(np.float32), 16000, subtype="PCM_16")
            rec = dict(it)
            rec["wav"] = str(p)
            rec["condition"] = f"esc50_snr{int(snr):+d}"
            mans[snr].write(json.dumps(rec, ensure_ascii=False) + "\n")
    for f in mans.values():
        f.close()
    log.close()


if __name__ == "__main__":
    main()
