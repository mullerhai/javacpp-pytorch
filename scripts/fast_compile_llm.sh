#!/usr/bin/env bash
# Fast incremental compile of the LLM/RL training sources.
#
# `mvn compile` re-runs the JavaCPP preset generators and takes ~7 minutes,
# which makes iteration on the training kernels impractical. This script
# compiles ONLY the files under llm/ and rl/ against the already-generated
# classes in target/classes, which takes a few seconds.
#
# Usage: fast_compile_llm.sh [file1.java file2.java ...]
set -euo pipefail

ROOT="/Users/muller/Downloads/javacpp-mini-torch-master/pytorch"
MAIN="$ROOT/src/main/java"
OUT="$ROOT/target/classes"
CP_FILE="$ROOT/target/cp.txt"

if [ ! -f "$CP_FILE" ]; then
  echo "generating classpath..."
  cd "$ROOT"
  mvn -B -o -q dependency:build-classpath -Dmdep.outputFile=target/cp.txt -Djavacpp.cppbuild.skip=true
fi
CP="$(cat "$CP_FILE")"

if [ "$#" -gt 0 ]; then
  SOURCES=("$@")
else
  SOURCES=()
  while IFS= read -r line; do
    SOURCES+=("$line")
  done < <(find "$MAIN/org/bytedeco/pytorch/llm" "$MAIN/org/bytedeco/pytorch/rl" "$MAIN/org/bytedeco/pytorch/nn" -name '*.java')
fi

mkdir -p "$OUT"
javac -nowarn -d "$OUT" -cp "$OUT:$CP" "${SOURCES[@]}" 2>&1 | grep -v '^Note:' | head -80

echo "fast compile OK (${#SOURCES[@]} files)"
