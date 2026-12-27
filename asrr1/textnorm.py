"""CER text normalization, version 2 (protocol/PROTOCOL.md).

Pipeline, applied identically to hypothesis and reference:
  1. Unicode NFKC.
  2. Traditional -> simplified Chinese (OpenCC 't2s').
  3. Arabic digits -> CJK digits, digit for digit (0->〇 ... 9->九).
     Multi-digit readings such as 二百三十四 are not parsed; Aishell-style
     references never contain Arabic digits, so this only equates
     digit-for-digit spellings in hypotheses.
  4. Latin letters upper-cased.
  5. Whitespace and every character that is neither a CJK ideograph nor an
     alphanumeric removed (drops ASCII and full-width punctuation).

CER = Levenshtein(norm(hyp), norm(ref)) / len(norm(ref)), clipped to [0, 1].
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache

NORMALIZER_VERSION = "asrr1-cer-normalizer-v2"

_DIGIT_TO_CJK = str.maketrans({
    "0": "〇", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九",
})


@lru_cache(maxsize=1)
def _opencc():
    try:
        import opencc  # opencc-python-reimplemented
        return opencc.OpenCC("t2s")
    except Exception as exc:  # pragma: no cover - environment guard
        raise RuntimeError("OpenCC (t2s) is required for normalizer v2") from exc


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF)


def normalize(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _opencc().convert(t)
    t = t.translate(_DIGIT_TO_CJK)
    out = []
    for ch in t:
        if ch.isspace():
            continue
        if _is_cjk(ch):
            out.append(ch)
        elif ch.isalnum():
            out.append(ch.upper())
    return "".join(out)


def edit_distance(a: str, b: str) -> int:
    try:
        import editdistance
        return int(editdistance.eval(a, b))
    except ImportError:  # pragma: no cover
        n, m = len(a), len(b)
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            cur = [i] + [0] * m
            for j in range(1, m + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                             prev[j - 1] + (a[i - 1] != b[j - 1]))
            prev = cur
        return prev[m]


def cer(hyp: str, ref: str):
    """Return (clipped_cer, edits, ref_len, hyp_norm, ref_norm)."""
    h, r = normalize(hyp), normalize(ref)
    e = edit_distance(h, r)
    if len(r) == 0:
        return (0.0 if len(h) == 0 else 1.0), e, 0, h, r
    return min(1.0, e / len(r)), e, len(r), h, r
