"""Amendment 13 regression check: the in-domain result files rerun with the corrected ST-CMDS speaker key must
reproduce the earlier files exactly, except fields that group ST-CMDS utterances by speaker: every field of a
speaker-level row evaluated on ST-CMDS, the speaker-weighted accepted CER (acc_spk_cer) of an utterance-level row
evaluated on ST-CMDS, and the ST-CMDS speaker count in the summary. Writes results/a13_regression.json and exits
non-zero if anything else differs."""
import json
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[1]
RES, SUP = W / "results", W / "results" / "superseded_speaker_key"
BBS = ["paraformer", "sensevoice", "whisper", "belle"]
SPK_FIELDS = {"acc_spk_cer"}


def key(r):
    return tuple(r.get(k) for k in ("score", "level", "proc", "eval", "alpha", "reseed"))


def strip_summary(sm):
    sm = json.loads(json.dumps(sm))
    sm.get("full_set", {}).get("stcmds", {}).pop("n_speakers", None)
    return sm


def main():
    report, bad = {}, 0
    for bb in BBS:
        for name in (f"aishell_indomain_{bb}.json", f"aishell_indomain_{bb}_a12.json"):
            old, new = json.load(open(SUP / name)), json.load(open(RES / name))
            o = {key(r): r for r in old["rows"]}
            n = {key(r): r for r in new["rows"]}
            c = {"identical": 0, "stcmds_spk_rows_changed": 0, "stcmds_utt_rows_spkfield_changed": 0, "other_changed": 0}
            for k in o.keys() | n.keys():
                a, b = o.get(k), n.get(k)
                if a == b:
                    c["identical"] += 1
                elif a is None or b is None:
                    c["other_changed"] += 1
                elif k[3] == "stcmds" and k[1] == "spk":
                    c["stcmds_spk_rows_changed"] += 1
                elif k[3] == "stcmds" and {f for f in a.keys() | b.keys() if a.get(f) != b.get(f)} <= SPK_FIELDS:
                    c["stcmds_utt_rows_spkfield_changed"] += 1
                else:
                    c["other_changed"] += 1
            c["summary_identical_except_stcmds_speakers"] = strip_summary(old["summary"]) == strip_summary(new["summary"])
            c["stcmds_speakers"] = [old["summary"]["full_set"].get("stcmds", {}).get("n_speakers"),
                                    new["summary"]["full_set"].get("stcmds", {}).get("n_speakers")]
            report[name] = c
            bad += c["other_changed"] + (not c["summary_identical_except_stcmds_speakers"])
            print(name, c)
    json.dump(report, open(RES / "a13_regression.json", "w"), indent=1)
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
