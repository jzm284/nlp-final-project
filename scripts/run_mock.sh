#!/usr/bin/env bash
set -euo pipefail
python -m imposter.cli run --mock --games 2 --run-id "${1:-mock-test}" --concurrency 8
python -m imposter.cli analyze --run-id "${1:-mock-test}"
python -m imposter.cli transcripts --run-id "${1:-mock-test}"
