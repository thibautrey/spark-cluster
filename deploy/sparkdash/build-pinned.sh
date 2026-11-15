#!/usr/bin/env bash
set -euo pipefail
# Build sparkDash from a reviewed upstream revision (MiaAI-Lab/sparkDash) and layer the
# Tower overlay on top. Set SPARKDASH_REF=main to build whatever main is at right now;
# the default pin is the revision this deployment was reviewed against.
#
# v2.90.0 (24daeb5) ships src/shared/mainFilesystem.js, the module e89f8d1 imported but
# never committed. The old local shim is gone: if a future revision breaks that import
# again, its own `npm run build` fails and the build must not paper over it.
ref="${SPARKDASH_REF:-24daeb57390a33b414cec214200625b0a3dcb736}"
if [ "$ref" = "main" ]; then
  ref="$(git ls-remote https://github.com/MiaAI-Lab/sparkDash.git refs/heads/main | cut -f1)"
fi
short="${ref:0:7}"
image="${SPARKDASH_IMAGE:-sparkdash-operator:$short-voice-runtimes}"
base_image="${SPARKDASH_BASE_IMAGE:-sparkdash-upstream:$short}"
here="$(cd -- "$(dirname -- "$0")" && pwd)"
work="${SPARKDASH_BUILD_DIR:-/mnt/cache/appdata/sparkdash-build}"
mkdir -p "$work"
curl -fsSL "https://codeload.github.com/MiaAI-Lab/sparkDash/tar.gz/$ref" -o "$work/source-$short.tar.gz"
rm -rf "$work/source-$short.new"
mkdir -p "$work/source-$short.new"
tar -xzf "$work/source-$short.tar.gz" --strip-components=1 -C "$work/source-$short.new"
rm -rf "$work/source-$short"
mv "$work/source-$short.new" "$work/source-$short"
docker build --label "org.opencontainers.image.revision=$ref" -t "$base_image" "$work/source-$short"
docker build --build-arg "SPARKDASH_BASE=$base_image" \
  -f "$here/Dockerfile.resident-models" -t "$image" "$here"
echo "built $image (rev $ref)"
