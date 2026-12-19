#!/usr/bin/env bash
# Fetch Inside Airbnb Melbourne data (CC BY 4.0) into data/.
# Snapshot date can be overridden: SNAPSHOT=2026-09-16 ./scripts/download_data.sh
set -euo pipefail
SNAPSHOT="${SNAPSHOT:-2026-09-16}"
BASE="https://data.insideairbnb.com/australia/vic/melbourne/${SNAPSHOT}"
DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DIR"
for f in data/reviews.csv.gz data/listings.csv.gz visualisations/neighbourhoods.geojson; do
  out="$DIR/$(basename "$f")"
  if [ -s "$out" ]; then echo "exists: $out"; continue; fi
  echo "downloading $BASE/$f"
  curl -fsSL "$BASE/$f" -o "$out"
done
