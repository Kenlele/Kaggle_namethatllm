"""Rich stylometric & typographic feature extraction for Name That LLM."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd

# Regex patterns (case-sensitive & unicode-exact!)
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
RE_WORD = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")
RE_CONTRACTION_STRAIGHT = re.compile(r"\b[A-Za-z]+'[a-z]{1,2}\b")
RE_CONTRACTION_CURLY = re.compile(r"\b[A-Za-z]+\u2019[a-z]{1,2}\b")
RE_POSSESSIVE_STRAIGHT = re.compile(r"\b[A-Za-z]+(?:'s|s')\b")
RE_POSSESSIVE_CURLY = re.compile(r"\b[A-Za-z]+(?:\u2019s|s\u2019)\b")
RE_LATEX = re.compile(r"\$|\\\[|\\\(|\\[a-zA-Z]+")
RE_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")
RE_HYPHEN_WORD = re.compile(r"\b[A-Za-z]+-[A-Za-z]+(?:-[A-Za-z]+)*\b")
RE_OXFORD_COMMA = re.compile(r",\s+(?:and|or)\b")
RE_NON_OXFORD = re.compile(r"\b[a-z]+,\s+[a-z]+\s+(?:and|or)\b")

# High-signal discourse markers / LLM favorite words & connectors
DISCOURSE_WORDS = [
    "yet", "however", "moreover", "furthermore", "thus", "therefore", "ultimately",
    "essentially", "indeed", "rather", "instead", "merely", "simply", "quietly",
    "silently", "profoundly", "profound", "vast", "delicate", "intricate",
    "tapestry", "crucible", "symphony", "whisper", "whispers", "whispering",
    "echo", "echoes", "dance", "dancing", "woven", "weaves", "blueprint",
    "architecture", "machinery", "landscape", "frontier", "realm", "abyss",
    "paradox", "illusion", "not merely", "not just", "far from", "in practice",
    "in essence", "at bottom", "it turns out", "whether", "whereas", "while",
    "though", "although", "perhaps", "arguably", "roughly", "precisely",
    "literally", "virtually", "seamlessly", "effortlessly", "relentlessly",
    "triumphantly", "savagely", "ferocious", "immortal", "primordial",
    "sovereign", "cosmic", "eternal", "silent", "quiet", "hidden", "ancient",
    "beneath", "across", "within", "beyond", "toward", "towards",
]

FUNCTION_WORDS = [
    "the", "a", "an", "of", "to", "in", "and", "that", "is", "it", "for", "as",
    "with", "on", "by", "from", "at", "this", "not", "but", "or", "are", "be",
    "its", "their", "our", "we", "you", "they", "which", "who", "when", "where",
    "what", "how", "into", "through", "over", "under", "between", "each", "every",
    "all", "no", "one", "more", "than", "only", "even", "still", "just", "so",
    "can", "could", "would", "may", "might", "must", "will", "does", "do",
]


def _safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


def extract_single_text_features(text: str) -> dict[str, float]:
    n_chars = len(text)
    words_raw = text.split()
    n_words = len(words_raw)
    words = RE_WORD.findall(text)
    words_lower = [w.lower() for w in words]
    n_alpha_words = len(words_lower)

    sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()]
    n_sents = max(len(sents), 1)
    sent_word_lens = [len(s.split()) for s in sents]
    sent_char_lens = [len(s) for s in sents]
    word_lens = [len(w) for w in words] or [0]

    # Typographic & Unicode punctuation fingerprints (CRITICAL!)
    n_emdash = text.count("\u2014")
    n_emdash_spaced = text.count(" \u2014 ")
    n_emdash_unspaced = n_emdash - n_emdash_spaced
    n_endash = text.count("\u2013")
    n_double_hyphen = text.count("--")
    n_hyphen = text.count("-")
    n_curly_single_r = text.count("\u2019")
    n_curly_single_l = text.count("\u2018")
    n_curly_double_l = text.count("\u201c")
    n_curly_double_r = text.count("\u201d")
    n_curly_total = n_curly_single_r + n_curly_single_l + n_curly_double_l + n_curly_double_r
    n_straight_single = text.count("'")
    n_straight_double = text.count('"')
    n_straight_total = n_straight_single + n_straight_double
    n_colon = text.count(":")
    n_semicolon = text.count(";")
    n_comma = text.count(",")
    n_period = text.count(".")
    n_question = text.count("?")
    n_exclam = text.count("!")
    n_paren_l = text.count("(")
    n_ellipsis = text.count("\u2026") + text.count("...")
    n_non_ascii = sum(1 for c in text if ord(c) > 127)
    n_non_ascii_non_punct = sum(
        1 for c in text if ord(c) > 127 and c not in "\u2014\u2013\u2018\u2019\u201c\u201d\u2026"
    )
    n_digits = sum(1 for c in text if c.isdigit())
    n_upper = sum(1 for c in text if c.isupper())

    n_contr_straight = len(RE_CONTRACTION_STRAIGHT.findall(text))
    n_contr_curly = len(RE_CONTRACTION_CURLY.findall(text))
    n_poss_straight = len(RE_POSSESSIVE_STRAIGHT.findall(text))
    n_poss_curly = len(RE_POSSESSIVE_CURLY.findall(text))
    n_latex = len(RE_LATEX.findall(text))
    n_nums = len(RE_NUM.findall(text))
    n_hyphen_words = len(RE_HYPHEN_WORD.findall(text))
    n_oxford = len(RE_OXFORD_COMMA.findall(text))
    n_non_oxford = len(RE_NON_OXFORD.findall(text))

    # Lexical diversity & distribution
    wc = Counter(words_lower)
    n_unique = len(wc)
    hapax = sum(1 for v in wc.values() if v == 1)
    # Shannon entropy of word distribution
    if n_alpha_words > 0:
        probs = [v / n_alpha_words for v in wc.values()]
        word_entropy = -sum(p * math.log2(p) for p in probs)
    else:
        word_entropy = 0.0

    # Character entropy
    cc = Counter(text)
    if n_chars > 0:
        cprobs = [v / n_chars for v in cc.values()]
        char_entropy = -sum(p * math.log2(p) for p in cprobs)
    else:
        char_entropy = 0.0

    # Capitalized non-sentence-initial words (proper nouns / emphasis)
    mid_caps = 0
    for s in sents:
        sw = s.split()
        for w in sw[1:]:
            if w and w[0].isupper() and w not in ("I", "I'm", "I've", "I'd", "I'll"):
                mid_caps += 1

    # Sentence starter diversity
    starters = [s.split()[0].lower() for s in sents if s.split()]
    starter_the = sum(1 for x in starters if x == "the")
    starter_in = sum(1 for x in starters if x == "in")
    starter_this = sum(1 for x in starters if x == "this")
    starter_yet_but = sum(1 for x in starters if x in ("yet", "but", "however"))
    starter_unique_ratio = _safe_div(len(set(starters)), len(starters))

    # Long/short word ratios
    n_long_words_8 = sum(1 for l in word_lens if l >= 8)
    n_long_words_10 = sum(1 for l in word_lens if l >= 10)
    n_short_words_3 = sum(1 for l in word_lens if l <= 3)

    # Suffix ratios (academic / poetic style)
    n_ly = sum(1 for w in words_lower if len(w) > 4 and w.endswith("ly"))
    n_ing = sum(1 for w in words_lower if len(w) > 5 and w.endswith("ing"))
    n_tion = sum(1 for w in words_lower if len(w) > 5 and (w.endswith("tion") or w.endswith("sion")))
    n_ity = sum(1 for w in words_lower if len(w) > 5 and w.endswith("ity"))
    n_ness = sum(1 for w in words_lower if len(w) > 5 and w.endswith("ness"))
    n_ed = sum(1 for w in words_lower if len(w) > 4 and w.endswith("ed"))

    feats: dict[str, float] = {
        "n_chars": float(n_chars),
        "n_words": float(n_words),
        "n_sents": float(n_sents),
        "mean_word_len": float(np.mean(word_lens)),
        "std_word_len": float(np.std(word_lens)),
        "max_word_len": float(np.max(word_lens)),
        "mean_sent_words": float(np.mean(sent_word_lens)),
        "std_sent_words": float(np.std(sent_word_lens)),
        "min_sent_words": float(np.min(sent_word_lens)),
        "max_sent_words": float(np.max(sent_word_lens)),
        "first_sent_words": float(sent_word_lens[0]),
        "last_sent_words": float(sent_word_lens[-1]),
        "last_to_mean_sent_ratio": _safe_div(sent_word_lens[-1], float(np.mean(sent_word_lens))),
        "mean_sent_chars": float(np.mean(sent_char_lens)),
        # Raw counts & normalized rates per 100 words
        "n_emdash": float(n_emdash),
        "has_emdash": float(n_emdash > 0),
        "rate_emdash": 100.0 * _safe_div(n_emdash, n_words),
        "n_emdash_spaced": float(n_emdash_spaced),
        "n_emdash_unspaced": float(n_emdash_unspaced),
        "emdash_spaced_ratio": _safe_div(n_emdash_spaced, n_emdash),
        "n_endash": float(n_endash),
        "n_double_hyphen": float(n_double_hyphen),
        "n_hyphen": float(n_hyphen),
        "rate_hyphen": 100.0 * _safe_div(n_hyphen, n_words),
        "n_hyphen_words": float(n_hyphen_words),
        "rate_hyphen_words": 100.0 * _safe_div(n_hyphen_words, n_words),
        "n_curly_single_r": float(n_curly_single_r),
        "n_curly_double": float(n_curly_double_l + n_curly_double_r),
        "n_curly_total": float(n_curly_total),
        "has_curly": float(n_curly_total > 0),
        "n_straight_single": float(n_straight_single),
        "n_straight_double": float(n_straight_double),
        "n_straight_total": float(n_straight_total),
        "has_straight": float(n_straight_total > 0),
        "curly_vs_all_quotes": _safe_div(n_curly_total, n_curly_total + n_straight_total),
        "curly_single_vs_all_single": _safe_div(n_curly_single_r, n_curly_single_r + n_straight_single),
        "n_contr_straight": float(n_contr_straight),
        "n_contr_curly": float(n_contr_curly),
        "n_poss_straight": float(n_poss_straight),
        "n_poss_curly": float(n_poss_curly),
        "rate_contractions": 100.0 * _safe_div(n_contr_straight + n_contr_curly, n_words),
        "n_colon": float(n_colon),
        "has_colon": float(n_colon > 0),
        "rate_colon": 100.0 * _safe_div(n_colon, n_words),
        "n_semicolon": float(n_semicolon),
        "has_semicolon": float(n_semicolon > 0),
        "rate_semicolon": 100.0 * _safe_div(n_semicolon, n_words),
        "n_comma": float(n_comma),
        "rate_comma": 100.0 * _safe_div(n_comma, n_words),
        "commas_per_sent": _safe_div(n_comma, n_sents),
        "n_question": float(n_question),
        "n_exclam": float(n_exclam),
        "n_paren": float(n_paren_l),
        "n_ellipsis": float(n_ellipsis),
        "n_latex": float(n_latex),
        "has_latex": float(n_latex > 0),
        "n_nums": float(n_nums),
        "n_digits": float(n_digits),
        "n_non_ascii": float(n_non_ascii),
        "n_non_ascii_non_punct": float(n_non_ascii_non_punct),
        "rate_upper": 100.0 * _safe_div(n_upper, n_chars),
        "rate_mid_caps": 100.0 * _safe_div(mid_caps, n_words),
        "oxford_comma_ratio": _safe_div(n_oxford, n_oxford + n_non_oxford),
        # Lexical richness
        "ttr": _safe_div(n_unique, n_alpha_words),
        "root_ttr": _safe_div(n_unique, math.sqrt(max(n_alpha_words, 1))),
        "hapax_ratio": _safe_div(hapax, n_alpha_words),
        "word_entropy": word_entropy,
        "char_entropy": char_entropy,
        "rate_long_8": _safe_div(n_long_words_8, n_alpha_words),
        "rate_long_10": _safe_div(n_long_words_10, n_alpha_words),
        "rate_short_3": _safe_div(n_short_words_3, n_alpha_words),
        "rate_ly": 100.0 * _safe_div(n_ly, n_alpha_words),
        "rate_ing": 100.0 * _safe_div(n_ing, n_alpha_words),
        "rate_tion": 100.0 * _safe_div(n_tion, n_alpha_words),
        "rate_ity": 100.0 * _safe_div(n_ity, n_alpha_words),
        "rate_ness": 100.0 * _safe_div(n_ness, n_alpha_words),
        "rate_ed": 100.0 * _safe_div(n_ed, n_alpha_words),
        "starter_the_ratio": _safe_div(starter_the, n_sents),
        "starter_in_ratio": _safe_div(starter_in, n_sents),
        "starter_this_ratio": _safe_div(starter_this, n_sents),
        "starter_yet_but_ratio": _safe_div(starter_yet_but, n_sents),
        "starter_unique_ratio": starter_unique_ratio,
        # Punctuation ratios
        "punct_per_100w": 100.0 * _safe_div(n_comma + n_period + n_colon + n_semicolon + n_emdash, n_words),
        "semi_plus_colon_rate": 100.0 * _safe_div(n_semicolon + n_colon, n_words),
        "emdash_vs_colon": _safe_div(n_emdash, n_emdash + n_colon),
    }

    # Discourse markers (substring/phrase rates)
    text_lower = text.lower()
    for dw in DISCOURSE_WORDS:
        if " " in dw:
            cnt = text_lower.count(dw)
        else:
            cnt = wc.get(dw, 0)
        feats[f"dw_{dw.replace(' ', '_')}"] = 100.0 * _safe_div(cnt, n_words)

    # Function word frequencies
    for fw in FUNCTION_WORDS:
        feats[f"fw_{fw}"] = 100.0 * _safe_div(wc.get(fw, 0), n_alpha_words)

    return feats


def extract_stylometry_df(texts: Iterable[str]) -> pd.DataFrame:
    rows = [extract_single_text_features(t) for t in texts]
    return pd.DataFrame(rows).fillna(0.0)
