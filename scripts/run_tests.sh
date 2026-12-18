#!/bin/sh
# Jalankan seluruh test suite repo di container runtime.
# tenacity adalah dependensi binance-adapter (requirements.txt adapter)
# yang tidak ada di image freqtrade-runtime; pytest juga tidak dibundel.
set -eu
cd "$(dirname "$0")/.."
exec sudo -n docker run --rm -v "$PWD:/repo:ro" -w /repo -e PYTHONPATH=/repo \
  --entrypoint sh freqtrade-trading-bot-freqtrade-runtime:latest -c \
  "pip install -q pytest tenacity==9.0.0 >/dev/null 2>&1; python3 -m pytest tests/ -q -p no:cacheprovider"
