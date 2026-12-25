#!/usr/bin/env bash
# 快速增量编译：只编译 src/main/java 下的少量文件到 target/classes，
# 避免每次都跑完整的 mvn compile（3 分钟）。
#
#   usage: scripts/fast_compile.sh <相对路径...>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

JAVA_HOME="${JAVA_HOME:-$HOME/Library/Java/JavaVirtualMachines/openjdk-27.0.1.0.3/Contents/Home}"
JAVAC="$JAVA_HOME/bin/javac"

CP="target/classes"
for d in target/dependency/*.jar; do CP="$CP:$d"; done

javac -nowarn -proc:none -encoding UTF-8 \
    -d target/classes \
    -cp "$CP" \
    -sourcepath "src/main/java:src/gen/java" \
    "$@" 2>&1 | grep -vE "^Note:" | head -40
