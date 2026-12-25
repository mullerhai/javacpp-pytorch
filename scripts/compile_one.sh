#!/bin/bash
# Compile one file from the generated tree together with everything it needs,
# so that a single error can be inspected in isolation.
#   usage: compile_one.sh <file.java> [<more.java> ...]
set -e
ROOT="/Users/muller/Downloads/javacpp-mini-torch-master/pytorch"
M2="$HOME/.m2/repository"
CP="$M2/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar"
for j in "$ROOT"/target/dependency/*.jar; do
    [[ -f "$j" ]] && CP="$CP:$j"
done
SRCS=("$@")
rm -rf /tmp/one && mkdir -p /tmp/one
javac -nowarn -proc:none -Xmaxerrs 100 -d /tmp/one -cp "$CP" \
    -sourcepath "$ROOT/src/gen/java:$ROOT/src/main/java" "${SRCS[@]}" 2>&1 | head -40
