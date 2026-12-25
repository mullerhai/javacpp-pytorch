#!/usr/bin/env bash
# Runs a sample class on N ranks over a Gloo FileStore.
set -euo pipefail
CLASS="$1"; shift
N="$1"; shift
cd "$(dirname "$0")/.."
CP="target/classes:target/samples-classes"
for d in target/dependency/*.jar; do CP="$CP:$d"; done
JAVA="$HOME/Library/Java/JavaVirtualMachines/openjdk-27.0.1.0.3/Contents/Home/bin/java"
STORE="$(mktemp -d)/store"
pids=()
for ((r=0; r<N; r++)); do
  "$JAVA" -cp "$CP" "$CLASS" "$r" "$N" "$STORE" "$@" > "/tmp/${CLASS##*.}_r$r.log" 2>&1 &
  pids+=($!)
done
fail=0
for ((r=0; r<N; r++)); do
  if ! wait "${pids[$r]}"; then fail=1; fi
  echo "----- rank $r -----"
  grep -v "^WARNING" "/tmp/${CLASS##*.}_r$r.log" | grep -v "^Warning: Version" | grep -v "^$" || true
done
exit $fail
