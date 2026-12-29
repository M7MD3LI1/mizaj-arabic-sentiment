"""Arabic text normalization for sentiment analysis.

The goal is to collapse the many surface spellings of the same Arabic word
(diacritics, alef variants, elongation, ta-marbuta/ha, ya/alef-maqsura) into
one form so that TF-IDF features are not fragmented across spelling variants.
Negation words (لا، ما، مش، لم، لن، ليس) are deliberately *not* treated as
stopwords: in sentiment text they flip polarity and must stay as features.
"""

from __future__ import annotations

import re

# Arabic diacritics (fatha, damma, kasra, shadda, sukun, tanwin, ...) and
# the superscript alef.
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")  # incl. tatweel ـ
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\S+)")
# Keep Arabic letters, Latin letters and digits; drop punctuation/emoji.
_NON_WORD = re.compile(r"[^\u0621-\u064a\u066e-\u06d3a-zA-Z0-9\s]")
_ELONGATION = re.compile(r"(.)\1{2,}")
_WHITESPACE = re.compile(r"\s+")

_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",  # alef with hamza above
        "إ": "ا",  # alef with hamza below
        "آ": "ا",  # alef with madda
        "ٱ": "ا",  # alef wasla
        "ى": "ي",  # alef maqsura -> ya
        "ة": "ه",  # ta marbuta -> ha
        "ؤ": "و",  # waw with hamza -> waw
        "ئ": "ي",  # ya with hamza -> ya
        # Arabic-Indic digits -> Western digits
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    }
)

# Small built-in stopword list (function words with no polarity of their own).
# Negations are intentionally absent; see module docstring.
ARABIC_STOPWORDS = frozenset(
    """
    في من الى علي عن ان إن أن ما هو هي كان كانت يكون تكون هذا هذه ذلك تلك
    الذي التي الذين مع عند لدى بين غير كل أي ايضا أيضا قد لقد ثم أو او و
    يا له لها به بها فيه فيها منه منها عليه عليها إليه اليه
    """.split()
)
# Note: "ما" above is the relative pronoun; because it is also a negation in
# dialect, stopword removal is off by default in the model pipeline.
ARABIC_STOPWORDS = ARABIC_STOPWORDS - {"ما", "لا", "مش", "لم", "لن", "ليس"}


def normalize_text(text: str, remove_stopwords: bool = False) -> str:
    """Normalize one Arabic (or mixed Arabic/Latin) text.

    >>> normalize_text("أنا سعييييد جدًّااا!!! #فرحة @user https://x.co")
    'انا سعيد جدا فرحه'
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    # Keep the hashtag word itself (it often carries the sentiment),
    # splitting snake_case hashtags into words.
    text = _HASHTAG.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_CHAR_MAP)
    text = _NON_WORD.sub(" ", text)
    text = text.lower()
    # Collapse elongation: سعييييد -> سعيد, جميييل -> جميل, جدااا -> جدا.
    # Only runs of 3+ are collapsed, so words like الله keep their double letter.
    text = _ELONGATION.sub(r"\1", text)
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ARABIC_STOPWORDS]
    return _WHITESPACE.sub(" ", " ".join(tokens)).strip()


def tokenize(text: str) -> list[str]:
    """Normalize and split into tokens."""
    normalized = normalize_text(text)
    return normalized.split() if normalized else []
