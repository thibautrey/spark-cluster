#!/usr/bin/env bash
set -euo pipefail
# Build sparkDash from the current tip of public main, then apply the Tower overlay.
# Thin wrapper over build-pinned.sh (which owns the source fetch, the review pin and the
# overlay build). No local shim is injected any more: v2.90.0 ships the module that
# da20ac5..e89f8d1 imported but never committed.
exec env SPARKDASH_REF=main "$(cd -- "$(dirname -- "$0")" && pwd)/build-pinned.sh" "$@"
