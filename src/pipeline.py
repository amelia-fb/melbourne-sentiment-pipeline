"""End-to-end pipeline: load -> clean -> score (parallel) -> join -> aggregate -> figures.

Usage: python -m src.pipeline [--workers 8] [--bench-sample 100000]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from src.aggregate import aggregate_by_neighbourhood, join_neighbourhood
from src.clean import clean_reviews, load_listings, load_reviews
from src.plots import plot_choropleth, plot_speedup, plot_top_bottom
from src.sentiment import score_texts

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"


def benchmark(texts: list[str], worker_counts=(1, 2, 4, 8), repeats: int = 1) -> pd.DataFrame:
    rows = []
    for w in worker_counts:
        best = min(_time(texts, w) for _ in range(repeats))
        rows.append({"workers": w, "seconds": round(best, 2)})
    df = pd.DataFrame(rows)
    df["speedup"] = (df["seconds"].iloc[0] / df["seconds"]).round(2)
    df["efficiency"] = (df["speedup"] / df["workers"]).round(2)
    return df


def _time(texts: list[str], workers: int) -> float:
    t0 = time.perf_counter()
    score_texts(texts, workers=workers)
    return time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--bench-sample", type=int, default=100_000)
    p.add_argument("--min-reviews", type=int, default=200)
    p.add_argument("--skip-bench", action="store_true")
    args = p.parse_args()
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    summary: dict = {}

    t0 = time.perf_counter()
    raw = load_reviews(DATA / "reviews.csv.gz")
    reviews = clean_reviews(raw)
    listings = load_listings(DATA / "listings.csv.gz")
    summary.update(raw_reviews=len(raw), clean_english_reviews=len(reviews))
    print(f"loaded {len(raw):,} reviews, kept {len(reviews):,} English reviews "
          f"({time.perf_counter() - t0:.1f}s)")

    if not args.skip_bench:
        sample = reviews["text"].sample(min(args.bench_sample, len(reviews)), random_state=0).tolist()
        bench = benchmark(sample)
        bench.to_csv(RES / "speedup.csv", index=False)
        print(bench.to_string(index=False))
        plot_speedup(bench, FIG / "speedup.png", n_texts=len(sample), cpus=os.cpu_count())
        summary["bench_sample"] = len(sample)

    t0 = time.perf_counter()
    reviews["compound"] = score_texts(reviews["text"].tolist(), workers=args.workers)
    summary["full_scoring_seconds"] = round(time.perf_counter() - t0, 1)
    summary["full_scoring_workers"] = args.workers
    print(f"scored {len(reviews):,} reviews with {args.workers} workers in {summary['full_scoring_seconds']}s")

    joined = join_neighbourhood(reviews, listings)
    agg = aggregate_by_neighbourhood(joined, min_reviews=args.min_reviews)
    agg.round(4).to_csv(RES / "neighbourhood_sentiment.csv", index=False)
    summary.update(
        reviews_matched_to_listing=len(joined),
        neighbourhoods_reported=len(agg),
        overall_mean_sentiment=round(float(joined["compound"].mean()), 4),
        overall_pct_positive=round(float((joined["compound"] >= 0.05).mean() * 100), 2),
        overall_pct_negative=round(float((joined["compound"] <= -0.05).mean() * 100), 2),
        date_min=str(joined["date"].min()),
        date_max=str(joined["date"].max()),
    )
    plot_choropleth(agg, DATA / "neighbourhoods.geojson", FIG / "sentiment_map.png")
    plot_top_bottom(agg, FIG / "top_bottom_neighbourhoods.png")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
