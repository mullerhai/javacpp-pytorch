#!/bin/bash
# Fast check: recompile the preset, re-parse a few headers, and report the
# Java syntax errors that the generated glue would contain.
#
# Usage: scripts/check_glue.sh [header ...]
set -e
ROOT="/Users/muller/Downloads/javacpp-mini-torch-master/pytorch"
M2="$HOME/.m2/repository"
OUT="/tmp/ptparse"
INC="$ROOT/cppbuild/macosx-arm64/pytorch/torch/include"

CP="$M2/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/openblas/0.3.34-1.5.14/openblas-0.3.34-1.5.14-macosx-arm64.jar"
CP="$CP:$M2/org/bytedeco/openblas/0.3.34-1.5.14/openblas-0.3.34-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/cuda/13.3-9.25-1.5.14/cuda-13.3-9.25-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/tensorrt/11.2-1.5.14/tensorrt-11.2-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/tritonserver/2.71.0-1.5.14/tritonserver-2.71.0-1.5.14.jar"

mkdir -p "$OUT/classes"
find "$ROOT/src/main/java/org/bytedeco/pytorch/presets" -name "*.java" > "$OUT/presets.txt"
javac -nowarn -proc:none -d "$OUT/classes" -cp "$CP" @"$OUT/presets.txt" 2>&1 | head -20

java -cp "$CP:$OUT/classes:$OUT" -Dtorch.include="$INC" MiniDriver "$@" > "$OUT/mini.txt" 2>"$OUT/mini.err"
if [[ -s "$OUT/mini.err" ]]; then
    grep -v "^Info: Parsing" "$OUT/mini.err" | head -20
fi
grep -nE "iter_move<|iter_swap<|operator <=>|strong_ordering|c10::complex<|c10::SmallVector<|std::variant<|LIFETIMEBOUND|enable_borrowed_range|canDispatchToMaskedFill" "$OUT/mini.txt" | head -40
echo "--- done (no output above = clean)"
