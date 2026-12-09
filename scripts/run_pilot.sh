#!/usr/bin/env bash
set -euo pipefail
# Explicit invocation performs paid inference, using your pinned configuration.
python -m imposter.cli run --live --config "${1:?usage: run_pilot.sh PINNED_CONFIG RUN_ID [GAMES]}" --split pilot --games "${3:-1}" --run-id "${2:?run ID required}"
python -m imposter.cli analyze --run-id "$2"
python -m imposter.cli estimate --run-id "$2" --games 100
