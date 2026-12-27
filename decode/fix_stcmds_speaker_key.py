"""Correct the ST-CMDS speaker key (protocol/PROTOCOL.md, Amendment 13).

ST-CMDS file names are <8-digit corpus id>P<5-digit participant number><platform letter><4-digit index>, e.g.
20170001P00001A0005. The participant number is a separate counter on each recording platform (A: Android, I: iOS;
field DIR of the per-utterance .metadata files), so number + letter identifies a speaker: 855 sessions of exactly
120 utterances, as the corpus documents. The earlier key used the number alone (characters 9-14 of the stem) and
merged two speakers for 412 of the 443 numbers.

This script rewrites the speaker_id field of the ST-CMDS manifests and decode files from the utterance id (stem
characters 9-15). Nothing else in a record changes. It is idempotent and writes a record of what it changed to
results/stcmds_speaker_key.json.
"""
from __future__ import annotations

import collections
import json
import os
import tempfile
from pathlib import Path

W = Path(__file__).resolve().parents[1]
BBS = ["paraformer", "sensevoice", "whisper", "belle"]


def key(utt_id: str) -> str:
    stem = utt_id.split("_", 1)[1]           # STCMDS_20170001P00001A0005 -> 20170001P00001A0005
    assert stem[8] == "P" and stem[14] in "AI" and stem[15:].isdigit(), utt_id
    return stem[8:15]


def fix(path: Path) -> dict | None:
    if not path.exists():
        return None
    old, new, n, changed = set(), collections.Counter(), 0, 0
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w") as fo, open(path) as fi:
        for line in fi:
            r = json.loads(line)
            k = key(r["utt_id"])
            old.add(r["speaker_id"])
            if r["speaker_id"] != k:
                assert r["speaker_id"] == k[:6], (path, r["utt_id"], r["speaker_id"])
                r["speaker_id"] = k
                changed += 1
            new[k] += 1
            n += 1
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    if changed:
        os.replace(tmp, path)
    else:
        os.unlink(tmp)
    cnt = collections.Counter(new.values())
    return {"records": n, "changed": changed, "keys_before": len(old), "speakers": len(new),
            "utterances_per_speaker": {"min": min(new.values()), "median": sorted(new.values())[len(new) // 2],
                                       "max": max(new.values())},
            "most_common_counts": cnt.most_common(3)}


def sessions_summary() -> dict | None:
    """Speaker metadata of the 855 sessions (manifests/stcmds_source/stcmds_sessions.tsv, read from the archive's
    .metadata files): sex of the two sessions that share a participant number."""
    p = W / "manifests" / "stcmds_source" / "stcmds_sessions.tsv"
    if not p.exists():
        return None
    rows = [dict(zip(*(l.rstrip("\n").split("\t") for l in (open(p).readline(), line))))
            for line in list(open(p))[1:]]
    by = {r["session"]: r for r in rows}
    pairs = [(by[k], by[k[:6] + "I"]) for k in by if k.endswith("A") and k[:6] + "I" in by]
    return {"sessions": len(rows), "sex": dict(collections.Counter(r["sex"] for r in rows)),
            "numbers_with_two_sessions": len(pairs),
            "pairs_differing_in_sex": sum(a["sex"] != b["sex"] for a, b in pairs),
            "pairs_same_sex_and_age": sum(a["sex"] == b["sex"] and a["age"] == b["age"] for a, b in pairs)}


def main():
    files = [W / "manifests" / "stcmds.jsonl", W / "manifests" / "stcmds_full.jsonl"] + \
            [W / "decoded" / f"{bb}_{c}.jsonl" for c in ("stcmds", "stcmds_full") for bb in BBS]
    out_p = W / "results" / "stcmds_speaker_key.json"
    report = json.load(open(out_p)) if out_p.exists() else {}
    for f in files:
        r = fix(f)
        if r is not None:
            prev = report.get(f.name, {})
            r["changed"] = max(r["changed"], prev.get("changed", 0))   # idempotent re-runs keep the first count
            r["keys_before"] = max(r["keys_before"], prev.get("keys_before", 0))
            report[f.name] = r
            print(f.name, r)
    s = sessions_summary()
    if s:
        report["sessions"] = s
        print("sessions", s)
    json.dump(report, open(out_p, "w"), indent=1)


if __name__ == "__main__":
    main()
