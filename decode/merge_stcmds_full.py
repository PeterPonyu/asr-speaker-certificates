"""Merge the full ST-CMDS decodes (protocol/PROTOCOL.md, Amendment 12, A1).

For each recognizer, decoded/<bb>_stcmds_full.jsonl = the laptop's decodes of the 13,723 prefix utterances (kept,
as the amendment requires) + the GPU server's decodes of every other utterance of the full archive. The server also
decoded the prefix utterances; comparing them with the laptop's decodes is the consistency check, written to
results/stcmds_box_consistency.json. The manifest is copied from the server (its wav paths refer to the server).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

W = Path(__file__).resolve().parents[1]
BOX = W / "remote" / "box_run"
BBS = ["paraformer", "sensevoice", "whisper", "belle"]


def s1(r):
    lp = r.get("logp") or []
    return sum(lp) / len(lp) if lp else float("nan")


def main():
    man = [json.loads(l) for l in open(BOX / "manifests" / "stcmds_full.jsonl")]
    ids = {m["utt_id"] for m in man}
    report: dict = {"manifest_utterances": len(man)}
    for bb in BBS:
        lap = [json.loads(l) for l in open(W / "decoded" / f"{bb}_stcmds.jsonl")]
        box = {json.loads(l)["utt_id"]: json.loads(l) for l in open(BOX / "decoded" / f"box_{bb}_stcmds_full.jsonl")}
        lap_ids = {r["utt_id"] for r in lap}
        assert lap_ids <= ids, f"{bb}: prefix utterances missing from the full manifest"
        assert set(box) == ids, f"{bb}: box decodes do not cover the manifest ({len(box)} of {len(ids)})"
        same = [box[r["utt_id"]]["hyp_text"] == r["hyp_text"] for r in lap]
        ds = [abs(s1(box[r["utt_id"]]) - s1(r)) for r, sm in zip(lap, same) if sm]
        report[bb] = {"prefix_utterances": len(lap), "identical_hypotheses": int(sum(same)),
                      "identical_pct": round(100 * sum(same) / len(lap), 2),
                      "mean_abs_delta_s1_identical": float(sum(ds) / len(ds)) if ds else None,
                      "max_abs_delta_s1_identical": float(max(ds)) if ds else None,
                      "box_only_utterances": len(ids - lap_ids)}
        with open(W / "decoded" / f"{bb}_stcmds_full.jsonl", "w") as fo:
            for r in lap:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            for u, r in box.items():
                if u not in lap_ids:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    # the box built its manifest with the old speaker key; decode/fix_stcmds_speaker_key.py (Amendment 13) is run
    # on the merged files and the copied manifest afterwards
        print(bb, report[bb])
    shutil.copy(BOX / "manifests" / "stcmds_full.jsonl", W / "manifests" / "stcmds_full.jsonl")
    shutil.copy(BOX / "manifests" / "stcmds_full_integrity.json", W / "manifests" / "stcmds_full_integrity.json")
    for f in ("gpu.txt", "versions.txt", "model_check.txt"):
        p = BOX / "logs" / f
        if p.exists():
            report[f.split(".")[0]] = p.read_text().strip().splitlines()[-1] if f != "model_check.txt" else \
                f"{sum(l.endswith(': OK') for l in p.read_text().splitlines())} files OK"
    json.dump(report, open(W / "results" / "stcmds_box_consistency.json", "w"), indent=1)


if __name__ == "__main__":
    main()
