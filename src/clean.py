"""Loading and cleaning of Inside Airbnb review data."""
from __future__ import annotations

import html
import re

import pandas as pd

# A small set of very common English function words. A review is treated as
# English when enough of its tokens are in this set. This is much faster than a
# full language-ID model and is good enough for filtering guest reviews.
ENGLISH_STOPWORDS = frozenset(
    """a about after all also an and are as at be been but by can could did do
    for from had has have he her here him his i if in into is it its just me
    more my no not of on or our out place so stay stayed that the their them
    there they this to too up us very was we were what when which will with
    would you your great host clean""".split()
)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z']+")
# Inside Airbnb includes system messages for cancelled stays.
_AUTOMATED_RE = re.compile(r"^the (host|reservation) .*(canceled|cancelled)", re.I)


def normalise_text(text: object) -> str:
    """Unescape HTML entities, strip tags such as <br/>, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def looks_english(text: str, min_tokens: int = 3, min_ratio: float = 0.2) -> bool:
    """Light heuristic: mostly ASCII letters and a share of common English words."""
    if not text:
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_share = sum(c.isascii() for c in letters) / len(letters)
    if ascii_share < 0.9:
        return False
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < min_tokens:
        return False
    hits = sum(t in ENGLISH_STOPWORDS for t in tokens)
    return hits / len(tokens) >= min_ratio


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Return English, non-empty, non-automated, de-duplicated reviews.

    Keeps only the columns the pipeline needs (no reviewer names or ids).
    """
    out = df[["id", "listing_id", "date", "comments"]].copy()
    out["text"] = out["comments"].map(normalise_text)
    out = out[out["text"].str.len() > 0]
    out = out[~out["text"].str.match(_AUTOMATED_RE)]
    out = out.drop_duplicates(subset="id")
    out = out[out["text"].map(looks_english)]
    return out.drop(columns="comments").reset_index(drop=True)


def load_reviews(path: str) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["listing_id", "id", "date", "comments"])


def load_listings(path: str) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["id", "neighbourhood_cleansed"]).rename(
        columns={"id": "listing_id", "neighbourhood_cleansed": "neighbourhood"}
    )
