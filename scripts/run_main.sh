#!/usr/bin/env bash
set -euo pipefail
# Explicit invocation performs paid inference after a matching author review receipt.
python -m imposter.cli run --live --config "${1:?usage: run_main.sh PINNED_CONFIG FREEZE_RECEIPT RUN_ID}" --freeze "${2:?review receipt required}" --split evaluation --games 100 --run-id "${3:?run ID required}"
python -m imposter.cli analyze --run-id "$3"
python -m imposter.cli transcripts --run-id "$3"
