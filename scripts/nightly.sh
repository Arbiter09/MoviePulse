#!/usr/bin/env bash
#
# Nightly refresh: re-run the ETL, retrain, and cut Redis over to the new
# model version.
#
# The version is derived from the date, so each run writes to its own
# keyspace and the previous version's keys survive until they expire —
# which is what makes a rollback a single pointer write rather than a
# rebuild (see jobs/batch_score.py).
#
# Any step failing aborts the run *before* the cutover, so a broken
# retrain leaves the currently published version serving.
#
# Install (runs at 03:15 daily):
#   crontab -e
#   15 3 * * * /Users/jas/Projects/MoviePulse/scripts/nightly.sh >> /tmp/moviepulse-nightly.log 2>&1
#
# Usage:
#   ./scripts/nightly.sh                 # full refresh + publish
#   ./scripts/nightly.sh --no-publish    # stage only, leave traffic alone

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
MODEL_VERSION="${MODEL_VERSION:-als-$(date +%Y%m%d)}"
TOP_N="${TOP_N:-10}"

echo "=== MoviePulse nightly $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "    model version: $MODEL_VERSION"

echo "--- 1/3 ETL: MongoDB -> Iceberg"
"$PYTHON" jobs/etl_to_iceberg.py

echo "--- 2/3 Train + evaluate"
"$PYTHON" jobs/train_als.py

echo "--- 3/3 Batch score -> Redis (cutover last)"
"$PYTHON" jobs/batch_score.py --model-version "$MODEL_VERSION" --top-n "$TOP_N" "$@"

echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
