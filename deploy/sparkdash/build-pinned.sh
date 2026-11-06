#!/usr/bin/env bash
set -euo pipefail
ref="${SPARKDASH_REF:-da20ac5b4940bd9ff349fdb020e32252dd71fa21}"
image="${SPARKDASH_IMAGE:-sparkdash-operator:da20ac5}"
base_image="${SPARKDASH_BASE_IMAGE:-sparkdash-upstream:${ref:0:7}}"
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
work="${SPARKDASH_BUILD_DIR:-/mnt/cache/appdata/sparkdash-build}"
mkdir -p "$work/source"
curl -fsSL "https://codeload.github.com/MiaAI-Lab/sparkDash/tar.gz/$ref" -o "$work/source.tar.gz"
rm -rf "$work/source.new"
mkdir -p "$work/source.new"
tar -xzf "$work/source.tar.gz" --strip-components=1 -C "$work/source.new"
rm -rf "$work/source"
mv "$work/source.new" "$work/source"
docker build --label "org.opencontainers.image.revision=$ref" -t "$base_image" "$work/source"
docker build --build-arg "SPARKDASH_BASE=$base_image" \
  -f "$script_dir/Dockerfile.resident-models" -t "$image" "$script_dir"
