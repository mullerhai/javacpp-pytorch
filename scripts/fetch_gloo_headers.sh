#!/bin/bash
# Fetch the gloo public headers for the exact commit pytorch v2.15.0 pins.
#
# The JNI glue layer only needs gloo's declarations (gloo/algorithm.h,
# gloo/context.h, gloo/rendezvous/store.h, gloo/transport/device.h, …);
# the implementation is already inside libtorch_cpu. Downloading just the
# headers keeps this at a couple of megabytes instead of a full clone.
#
# Usage: bash scripts/fetch_gloo_headers.sh <dest-dir>
set -euo pipefail

REPO="pytorch/gloo"
REF="74cc005ae13f69c11d8a41e50b42025b6730e796"
DEST="${1:-/tmp/gloo_inc}"
API="https://api.github.com/repos/${REPO}/contents"

mkdir -p "$DEST"

fetch_dir() {
    local path="$1"
    local listing
    listing="$(curl -sSL --max-time 40 --retry 5 --retry-delay 3 \
        -H "Accept: application/vnd.github+json" \
        "${API}/${path}?ref=${REF}")"
    if [[ "$listing" == *"\"message\""* ]]; then
        echo "  ERROR ${path}: $(echo "$listing" | head -c 200)"
        return 0
    fi
    echo "$listing" | python3 -c '
import json,sys,os,base64,subprocess,sys
DEST=sys.argv[1]; REPO=sys.argv[2]; REF=sys.argv[3]
for e in json.load(sys.stdin):
    if e["type"]=="dir":
        print("DIR",e["path"])
    elif e["name"].endswith((".h",".hpp")):
        print("FILE",e["path"],e["sha"])
' "$DEST" "$REPO" "$REF" | while read -r kind path sha; do
        if [[ "$kind" == "DIR" ]]; then
            fetch_dir "$path"
        else
            target="$DEST/$path"
            mkdir -p "$(dirname "$target")"
            if [[ -s "$target" ]]; then continue; fi
            blob="$(curl -sSL --max-time 40 --retry 5 --retry-delay 3 \
                -H "Accept: application/vnd.github+json" \
                "https://api.github.com/repos/${REPO}/git/blobs/${sha}")"
            echo "$blob" | python3 -c '
import json,sys,base64
d=json.load(sys.stdin)
if "content" in d:
    sys.stdout.buffer.write(base64.b64decode(d["content"]))
' > "$target"
            echo "  ✓ $path"
        fi
    done
}

fetch_dir "gloo"

echo "✅ gloo headers in $DEST ($(find "$DEST" -type f | wc -l | tr -d ' ') files)"
