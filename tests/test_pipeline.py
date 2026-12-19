import pandas as pd
import pytest

from src.aggregate import aggregate_by_neighbourhood, join_neighbourhood
from src.clean import clean_reviews, looks_english, normalise_text
from src.sentiment import chunked, score_texts


def test_normalise_text_strips_html_and_whitespace():
    assert normalise_text("Great&amp;cosy<br/>place  \n here") == "Great&cosy place here"
    assert normalise_text(None) == ""
    assert normalise_text(float("nan")) == ""


@pytest.mark.parametrize("text,expected", [
    ("The place was clean and the host was very helpful.", True),
    ("Sehr schöne Wohnung, alles war perfekt und sauber.", False),
    ("非常好的房子，推荐！", False),
    ("Great!", False),  # too short to judge
    ("", False),
])
def test_looks_english(text, expected):
    assert looks_english(text) is expected


def test_clean_reviews_filters_and_dedupes():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 4, 5],
        "listing_id": [10, 10, 11, 11, 11, 12],
        "date": ["2024-01-01"] * 6,
        "comments": [
            "Lovely stay, the host was great and it was very clean.",
            "The host canceled this reservation 5 days before arrival. This is an automated posting.",
            "Tolle Lage, sehr freundlicher Gastgeber und alles sauber.",
            "We had a great time, would stay here again for sure.",
            "We had a great time, would stay here again for sure.",
            None,
        ],
    })
    out = clean_reviews(df)
    assert out["id"].tolist() == [1, 4]
    assert "comments" not in out.columns


def test_chunked_keeps_order_and_length():
    items = list(range(10))
    parts = chunked(items, 3)
    assert len(parts) == 3
    assert [x for p in parts for x in p] == items


def test_parallel_matches_serial():
    texts = ["Amazing stay!", "Terrible, dirty and noisy.", "It was ok."] * 20
    serial = score_texts(texts, workers=1)
    parallel = score_texts(texts, workers=2)
    assert serial.tolist() == parallel.tolist()
    assert serial[0] > 0.05 and serial[1] < -0.05


def test_join_and_aggregate():
    reviews = pd.DataFrame({
        "listing_id": [1, 1, 2, 2, 3, 99],
        "compound": [0.9, 0.5, -0.5, 0.1, 0.8, 0.0],
    })
    listings = pd.DataFrame({"listing_id": [1, 2, 3], "neighbourhood": ["A", "B", "B"]})
    joined = join_neighbourhood(reviews, listings)
    assert len(joined) == 5  # listing 99 has no neighbourhood
    agg = aggregate_by_neighbourhood(joined, min_reviews=2).set_index("neighbourhood")
    assert agg.loc["A", "reviews"] == 2
    assert agg.loc["A", "mean_sentiment"] == pytest.approx(0.7)
    assert agg.loc["B", "listings"] == 2
    assert agg.loc["B", "pct_positive"] == pytest.approx(200 / 3)
    assert list(agg.index) == ["A", "B"]  # sorted by mean sentiment
    assert aggregate_by_neighbourhood(joined, min_reviews=3).neighbourhood.tolist() == ["B"]
