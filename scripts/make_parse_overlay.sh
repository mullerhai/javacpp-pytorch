#!/usr/bin/env bash
#
# JavaCPP's parser (1.5.14) cannot parse C++20 default member initializers on
# bit-fields, e.g.
#
#     bool requires_grad_ : 1 = false;
#
# It bails out with "Unexpected token '='". The same construct is perfectly
# valid C++ and is used by libtorch 2.15 in exactly three headers.
#
# Rather than rewriting the real (prebuilt) libtorch headers -- which would
# change runtime semantics -- we build a small *parse-only* overlay that
# contains just those three headers with the initializers stripped. The overlay
# directory is placed first on the include path of the `javacpp-parser`
# execution only, so the parser sees parseable headers while the native
# compiler keeps using the untouched originals.
#
# Usage: make_parse_overlay.sh <libtorch-include-dir> <overlay-dir>
#
set -euo pipefail

IN="${1:?usage: make_parse_overlay.sh <libtorch-include-dir> <overlay-dir>}"
OUT="${2:?usage: make_parse_overlay.sh <libtorch-include-dir> <overlay-dir>}"

# Headers that use C++20 bit-field default member initializers.
FILES=(
    "c10/core/TensorOptions.h"
    "c10/core/AutogradState.h"
    "c10/core/TensorImpl.h"
)

for f in "${FILES[@]}"; do
    if [ ! -f "$IN/$f" ]; then
        echo "WARNING: $IN/$f not found, skipping" >&2
        continue
    fi
    mkdir -p "$OUT/$(dirname "$f")"
    # `bool x : 1 = false;` -> `bool x : 1;`
    perl -0777 -pe 's/(:\s*\d+\s*)=\s*[^;]*;/$1;/gs' "$IN/$f" > "$OUT/$f"
    echo "parse overlay: $f"
done

echo "Parse overlay written to $OUT"
