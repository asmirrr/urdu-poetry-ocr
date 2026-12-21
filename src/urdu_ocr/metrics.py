"""CTC decoding, error metrics and character alignment."""

from __future__ import annotations

import re
from collections import Counter

import Levenshtein
import numpy as np
import torch

MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    return MULTI_SPACE_RE.sub(" ", str(text)).strip()


def greedy_decode(logits: torch.Tensor, idx_to_char: list[str], blank: int = 0) -> list[str]:
    """Collapse repeats and remove blanks from argmax predictions."""
    preds = logits.detach().cpu().numpy().argmax(axis=-1)
    decoded = []
    for seq in preds:
        chars = []
        prev = None
        for idx in seq:
            idx = int(idx)
            if idx != prev and idx != blank:
                chars.append(idx_to_char[idx])
            prev = idx
        decoded.append("".join(chars))
    return decoded


def _seq_edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two token lists."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def line_metrics(reference: str, hypothesis: str) -> dict:
    """Character edits, word edits and CER for one line."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    ref_chars = max(1, len(ref))
    char_edits = Levenshtein.distance(ref, hyp)
    ref_words = ref.split()
    hyp_words = hyp.split()
    word_edits = _seq_edit_distance(ref_words, hyp_words)
    return {
        "char_edits": int(char_edits),
        "ref_chars": len(ref),
        "word_edits": int(word_edits),
        "ref_words": len(ref_words),
        "cer": char_edits / ref_chars,
        "wer": word_edits / max(1, len(ref_words)),
        "exact": ref == hyp,
        "reference": ref,
        "prediction": hyp,
    }


def corpus_metrics(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level CER, WER and exact line match (whitespace-normalized)."""
    rows = [line_metrics(r, h) for r, h in zip(refs, hyps)]
    ref_chars = sum(r["ref_chars"] for r in rows)
    ref_words = sum(r["ref_words"] for r in rows)
    char_edits = sum(r["char_edits"] for r in rows)
    word_edits = sum(r["word_edits"] for r in rows)
    return {
        "n": len(rows),
        "cer": char_edits / max(1, ref_chars),
        "wer": word_edits / max(1, ref_words),
        "exact_match": float(np.mean([r["exact"] for r in rows])) if rows else 0.0,
        "char_edits": int(char_edits),
        "ref_chars": int(ref_chars),
        "word_edits": int(word_edits),
        "ref_words": int(ref_words),
    }


def bootstrap_cer_ci(
    refs: list[str], hyps: list[str], n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """95% bootstrap confidence interval for corpus CER."""
    rows = [line_metrics(r, h) for r, h in zip(refs, hyps)]
    if not rows:
        return (float("nan"), float("nan"))
    edits = np.array([r["char_edits"] for r in rows], dtype=np.float64)
    lengths = np.array([r["ref_chars"] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    cers = edits[idx].sum(axis=1) / np.maximum(1.0, lengths[idx].sum(axis=1))
    lo, hi = np.percentile(cers, [2.5, 97.5])
    return float(lo), float(hi)


def align_characters(reference: str, hypothesis: str) -> list[tuple[str, str, str]]:
    """Levenshtein alignment of two strings.

    Returns a list of operations: ("match"|"sub"|"del"|"ins", ref_char, hyp_char).
    Deletions use "∅" for the missing hypothesis character and insertions use
    "∅" for the missing reference character.
    """
    a, b = reference, hypothesis
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            kind = "match" if a[i - 1] == b[j - 1] else "sub"
            ops.append((kind, a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", a[i - 1], "∅"))
            i -= 1
        else:
            ops.append(("ins", "∅", b[j - 1]))
            j -= 1
    return ops[::-1]


def confusion_counts(refs: list[str], hyps: list[str]) -> tuple[Counter, Counter, Counter]:
    """Count substitutions, deletions and insertions over a set of lines."""
    subs: Counter = Counter()
    dels: Counter = Counter()
    ins: Counter = Counter()
    for ref, hyp in zip(refs, hyps):
        for kind, rc, hc in align_characters(normalize_text(ref), normalize_text(hyp)):
            if kind == "sub":
                subs[(rc, hc)] += 1
            elif kind == "del":
                dels[rc] += 1
            elif kind == "ins":
                ins[hc] += 1
    return subs, dels, ins
