#!/bin/bash
# Builds the self-play and match engines for this machine's GPU into build-worker/.
# Usage: deploy/worker/setup.sh       (then see deploy/worker/README.md to start the worker)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
generator=()
command -v ninja >/dev/null && generator=(-G Ninja)
cmake -S "$ROOT" -B "$ROOT/build-worker" "${generator[@]}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build-worker" --target selfplay match
echo "Built $ROOT/build-worker/selfplay and match."
echo "Start the worker with:"
echo "  python3 $ROOT/python/tools/selfplay_worker.py --server http://SERVER:8790 --token-file TOKEN_FILE --engine-dir $ROOT/build-worker"
