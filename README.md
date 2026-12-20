# Melbourne Airbnb review sentiment pipeline

A small, reproducible data pipeline that scores about one million Airbnb guest reviews for sentiment and maps the result across Melbourne's 30 council areas. It loads and cleans the raw review text, filters to English, scores each review with VADER across multiple CPU processes, joins reviews to listings and council areas, and produces a map, a ranking chart and a parallel-speedup benchmark.

![Mean review sentiment by Melbourne council area](figures/sentiment_map.png)

## Results

Snapshot: Inside Airbnb Melbourne, scraped 16 September 2026 (reviews dated August 2010 to September 2026).

| | |
|---|---|
| Raw reviews | 1,042,226 |
| English reviews kept after cleaning | 944,033 (90.6%) |
| Council areas reported (min. 200 reviews) | 30 of 30 |
| Mean VADER compound score | 0.836 |
| Reviews scored positive (≥ 0.05) | 97.7% |
| Reviews scored negative (≤ -0.05) | 1.3% |
| Full scoring time, 8 worker processes | 12.5 s |

- **Highest:** Nillumbik (0.883), Yarra Ranges (0.882), Cardinia (0.873), Yarra (0.867), Port Phillip (0.852).
- **Lowest:** Monash (0.778), Greater Dandenong (0.780), Hume (0.786), Wyndham (0.787), Brimbank (0.788).
- The City of Melbourne alone has 379,903 reviews (40% of the total) and sits just below the middle at 0.821.
- Guests are overwhelmingly positive everywhere, so the spread is narrow (0.78 to 0.88). Semi-rural "getaway" areas on the eastern fringe score highest, and outer suburban areas in the west and south-east score lowest. One plausible reason, not tested here, is trip type: holiday stays tend to produce more enthusiastic reviews than work or transit stays. This is a difference in tone and enthusiasm, not a sign that those areas get bad reviews: even the lowest area is 95.8% positive.

![Highest and lowest 10 council areas](figures/top_bottom_neighbourhoods.png)

Full per-area table: [`results/neighbourhood_sentiment.csv`](results/neighbourhood_sentiment.csv). Run summary: [`results/summary.json`](results/summary.json).

### Parallel scoring benchmark

VADER is pure Python and CPU-bound, so the pipeline splits reviews into ordered chunks and scores them with a `multiprocessing` pool. Benchmark on a random sample of 100,000 reviews (Apple M4 Pro, 8 performance + 4 efficiency cores):

| Workers | Seconds | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 7.77 | 1.00x | 100% |
| 2 | 4.50 | 1.73x | 86% |
| 4 | 2.51 | 3.10x | 78% |
| 8 | 1.78 | 4.37x | 55% |

![Speedup chart](figures/speedup.png)

Scaling is good up to 4 workers and flattens after that. At 8 workers the fixed costs (starting processes, sending text to them, collecting results) become a larger share of a run that only takes under 2 seconds. On the full 944k reviews, 8 workers take 12.5 s.

## How to run

Needs Python 3.10+ and about 150 MB of disk for the data.

```bash
make setup   # create .venv and install pinned requirements
make data    # download the Inside Airbnb files into data/
make test    # run the unit tests
make run     # run the pipeline; writes figures/ and results/
```

`python -m src.pipeline --help` lists the options (`--workers`, `--bench-sample`, `--min-reviews`, `--skip-bench`). To use a newer snapshot, set `SNAPSHOT=YYYY-MM-DD` when running `scripts/download_data.sh`.

## Method

1. **Load** `reviews.csv.gz` and `listings.csv.gz`. Reviewer names and IDs are never loaded.
2. **Clean** (`src/clean.py`): unescape HTML and strip tags such as `<br/>`, drop empty reviews, drop Airbnb's automated "the host cancelled this reservation" posts, and de-duplicate by review ID.
3. **English filter**: a fast heuristic instead of a language-ID model. A review is kept if at least 90% of its letters are ASCII and at least 20% of its words are common English function words. This keeps the run fast on a million rows; it can drop very short English reviews such as "Great!".
4. **Score** (`src/sentiment.py`): VADER compound score from -1 to 1, computed in parallel. The order of results is preserved and a test checks that parallel and serial scores are identical.
5. **Join and aggregate** (`src/aggregate.py`): review → listing → council area (`neighbourhood_cleansed`), then mean score, % positive (compound ≥ 0.05), review count and listing count per area. Areas with fewer than 200 reviews are excluded.
6. **Plot** (`src/plots.py`): choropleth with geopandas, ranking bar chart and speedup chart.

## Limitations

- **VADER is a lexicon-based model** built for short social media text. It cannot read sarcasm or mixed reviews well ("great location but the bathroom was filthy" can still score positive), and it is not tuned to accommodation language.
- **Airbnb reviews are strongly positive by design.** Guests and hosts review each other, so people tend to soften criticism. Absolute scores are inflated; only the relative differences between areas mean much.
- **Selection bias.** Only stays that got a review are counted, and areas differ in what kind of trips they attract (holidays vs work trips), which affects tone independently of quality.
- **Neighbourhood = listing's current council area.** Older reviews are attributed to wherever the listing is today, and listings that were removed are not in the data.
- **No confidence intervals.** Differences of 0.01 between small areas may be noise.

## Overlapping Application for other businesses

The same pipeline works for any business that collects free-text feedback: product reviews, support tickets, post-visit surveys or Google reviews for a chain of venues. Swap the loader for the client's export, keep the cleaning, scoring and aggregation steps, and group by store, product line, region or month instead of council area. For a production version I would compare VADER against a transformer model on a hand-labelled sample, add topic extraction to explain *why* sentiment is low in a given group, and deliver the results as a dashboard that refreshes on a schedule.

## Data and licence

Review, listing and boundary data from [Inside Airbnb](https://insideairbnb.com/get-the-data/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Raw data is not included in this repository; `scripts/download_data.sh` fetches it.

Code in this repository is MIT licensed (see `LICENSE`).
