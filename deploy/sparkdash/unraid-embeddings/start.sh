#!/usr/bin/env bash
# Runs inside the controller container: Tower's host rootfs has no Python.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec docker exec -i \
  -e SPARK_LAUNCHER_ACTION=start \
  -e SETTINGS_JSON="$(cat settings.json)" \
  spark-cluster-controller python - < launcher.py
