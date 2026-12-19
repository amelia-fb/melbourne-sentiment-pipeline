"""Join scored reviews to neighbourhoods and aggregate."""
from __future__ import annotations

import pandas as pd

POSITIVE_THRESHOLD = 0.05  # standard VADER cut-off for "positive"


def join_neighbourhood(reviews: pd.DataFrame, listings: pd.DataFrame) -> pd.DataFrame:
    """Attach each review's neighbourhood via its listing. Unmatched reviews are dropped."""
    return reviews.merge(listings, on="listing_id", how="inner")


def aggregate_by_neighbourhood(df: pd.DataFrame, min_reviews: int = 200) -> pd.DataFrame:
    """Mean compound score, % positive and review count per neighbourhood.

    Neighbourhoods with fewer than `min_reviews` reviews are dropped.
    """
    g = df.groupby("neighbourhood")
    out = pd.DataFrame(
        {
            "reviews": g.size(),
            "listings": g["listing_id"].nunique(),
            "mean_sentiment": g["compound"].mean(),
            "pct_positive": g["compound"].apply(lambda s: (s >= POSITIVE_THRESHOLD).mean() * 100),
        }
    )
    out = out[out["reviews"] >= min_reviews]
    return out.sort_values("mean_sentiment", ascending=False).reset_index()
