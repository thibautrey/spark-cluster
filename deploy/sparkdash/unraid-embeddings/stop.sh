#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec docker exec -i \
  -e SPARK_LAUNCHER_ACTION=stop \
  spark-cluster-controller python - < launcher.py
