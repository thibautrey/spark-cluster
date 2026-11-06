#!/usr/bin/env bash
set -euo pipefail
ref="${SPARKDASH_REF:-da20ac5b4940bd9ff349fdb020e32252dd71fa21}"
image="${SPARKDASH_IMAGE:-sparkdash-operator:da20ac5}"
work="${SPARKDASH_BUILD_DIR:-/mnt/cache/appdata/sparkdash-build}"
mkdir -p "$work/source"
curl -fsSL "https://codeload.github.com/MiaAI-Lab/sparkDash/tar.gz/$ref" -o "$work/source.tar.gz"
rm -rf "$work/source.new"
mkdir -p "$work/source.new"
tar -xzf "$work/source.tar.gz" --strip-components=1 -C "$work/source.new"
rm -rf "$work/source"
mv "$work/source.new" "$work/source"
docker build --label "org.opencontainers.image.revision=$ref" -t "$image" "$work/source"
