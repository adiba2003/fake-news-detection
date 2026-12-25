"""Text preprocessing and stylistic feature extraction utilities."""

from __future__ import annotations

import html
import re
from typing import Dict, List

# Lightweight offline English stopword set (avoids runtime NLTK corpus downloads).
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
        "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
        "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't",
        "having", "he", "he'd", "he'll", "he's", "her", "here", "here's",
        "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd",
        "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
        "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
        "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
        "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
        "same", "shan't", "she", "she'd", "she'll", "she's", "should",
        "shouldn't", "so", "some", "such", "than", "that", "that's", "the",
        "their", "theirs", "them", "themselves", "then", "there", "there's",
        "these", "they", "they'd", "they'll", "they're", "they've", "this",
        "those", "through", "to", "too", "under", "until", "up", "very", "was",
        "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't",
        "what", "what's", "when", "when's", "where", "where's", "which",
        "while", "who", "who's", "whom", "why", "why's", "with", "won't",
        "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
        "your", "yours", "yourself", "yourselves",
    }
)

CLICKBAIT_PATTERNS: List[str] = [
    r"\bshocking\b",
    r"\bbreaking\b",
    r"\bbombshell\b",
    r"\byou won'?t believe\b",
    r"\bwhat happened next\b",
    r"\bmiracle cure\b",
    r"\bsecret(?:ly)?\b",
    r"\bthey don'?t want you to know\b",
    r"\bexposed\b",
    r"\bmainstream media\b",
    r"\bwake up\b",
    r"\bshare before (?:it'?s|this is) deleted\b",
    r"\b100%\s*(?:proven|guaranteed|true)\b",
    r"\bdoctors hate\b",
    r"\bcover[- ]?up\b",
    r"\bhoax\b",
    r"\bexplosive\b",
    r"\bunbelievable\b",
    r"\bmust read\b",
    r"\bmust watch\b",
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z]+")
_CLICKBAIT_RE = re.compile("|".join(CLICKBAIT_PATTERNS), flags=re.IGNORECASE)


def combine_title_and_text(title: str | None, text: str | None) -> str:
    """Safely combine optional title and article body into one string."""
    safe_title = "" if title is None else str(title).strip()
    safe_text = "" if text is None else str(text).strip()
    if safe_title and safe_text:
        return f"{safe_title}. {safe_text}"
    return safe_title or safe_text


def clean_text(text: str | None, remove_stopwords: bool = True) -> str:
    """Normalize article text for TF-IDF vectorization.

    Steps:
    1. Unescape HTML entities and strip tags / URLs.
    2. Lowercase and retain alphabetic tokens.
    3. Optionally drop common stopwords and single-character tokens.
    """
    if text is None:
        return ""
    value = html.unescape(str(text))
    value = _URL_RE.sub(" ", value)
    value = _HTML_TAG_RE.sub(" ", value)
    value = value.lower()
    value = _NON_ALPHA_RE.sub(" ", value)
    tokens = value.split()
    if remove_stopwords:
        tokens = [t for t in tokens if len(t) > 2 and t not in STOPWORDS]
    else:
        tokens = [t for t in tokens if len(t) > 1]
    return _MULTI_SPACE_RE.sub(" ", " ".join(tokens)).strip()


def extract_style_features(title: str | None, text: str | None) -> Dict[str, float | int | List[str]]:
    """Compute human-readable stylistic indicators for UI diagnostics.

    These are informational cues only — the ML verdict comes from the
    trained TF-IDF + linear classification pipeline.
    """
    raw_title = "" if title is None else str(title)
    raw_text = "" if text is None else str(text)
    combined = f"{raw_title} {raw_text}".strip()

    words = _WORD_RE.findall(combined)
    word_count = len(words)
    char_count = len(combined)
    alpha_chars = sum(1 for c in combined if c.isalpha())
    upper_chars = sum(1 for c in combined if c.isupper())
    caps_ratio = (upper_chars / alpha_chars) if alpha_chars > 0 else 0.0

    all_caps_words = [w for w in words if len(w) >= 3 and w.isupper()]
    all_caps_word_ratio = (len(all_caps_words) / word_count) if word_count > 0 else 0.0

    exclamation_count = combined.count("!")
    question_count = combined.count("?")
    quote_count = combined.count('"') + combined.count("“") + combined.count("”")
    avg_word_length = (sum(len(w) for w in words) / word_count) if word_count > 0 else 0.0
    sentence_count = max(1, len(re.findall(r"[.!?]+", combined)))

    clickbait_matches = sorted({m.group(0).lower() for m in _CLICKBAIT_RE.finditer(combined)})

    # Lightweight heuristic sensationalism index (0–100) for display only.
    sensational_score = min(
        100,
        round(
            min(35, exclamation_count * 10)
            + min(30, all_caps_word_ratio * 250)
            + min(35, len(clickbait_matches) * 14)
        ),
    )

    return {
        "word_count": word_count,
        "char_count": char_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_word_length, 2),
        "caps_ratio": round(caps_ratio, 4),
        "all_caps_words": len(all_caps_words),
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "quote_count": quote_count,
        "clickbait_cues": clickbait_matches,
        "sensationalism_score": int(sensational_score),
    }
