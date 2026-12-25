#!/usr/bin/env bash
# Fast iteration loop for native changes:
#   1) copy the modified headers from src/main/resources into target/classes
#   2) rebuild libjnitorch.dylib via the javacpp maven plugin (all classes)
#   3) (optionally) recompile the Java sources
#
# Usage:
#   bash scripts/rebuild_native_fast.sh          # headers + native
#   bash scripts/rebuild_native_fast.sh --java   # also recompile Java
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export JAVA_HOME="${JAVA_HOME:-$HOME/Library/Java/JavaVirtualMachines/openjdk-27.0.1.0.3/Contents/Home}"
export PATH="$JAVA_HOME/bin:/Applications/IntelliJ IDEA.app/Contents/plugins/maven-plugin/lib/maven3/bin:$PATH"

echo "==> syncing headers to target/classes"
mkdir -p "target/classes/org/bytedeco/pytorch/include"
cp -f src/main/resources/org/bytedeco/pytorch/include/*.h \
      "target/classes/org/bytedeco/pytorch/include/"

if [[ "${1:-}" == "--java" ]]; then
  echo "==> recompiling Java"
  mvn -q -o compile -Djavacpp.cppbuild.skip=true -Djavacpp.parser.skip=true
fi

echo "==> rebuilding libjnitorch (javacpp plugin, all classes)"
mvn -o process-classes \
    -Djavacpp.parser.skip=true \
    -Djavacpp.cppbuild.skip=true \
    -Dpytorch.relocate.skip=true \
    -Dpytorch.ide.natives.skip=true

# javacpp 插件把新 dylib 写到 target/native/，而运行期 classpath 用的是
# target/classes/（两者不在同一个 resources 根下）。不把新产物拷回去的话，
# 跑测试时加载的还是旧 dylib，改了 C++ 头文件也看不出效果。
echo "==> syncing native libs into target/classes"
for plat in target/native/org/bytedeco/pytorch/*/; do
  [[ -d "$plat" ]] || continue
  name="$(basename "$plat")"
  mkdir -p "target/classes/org/bytedeco/pytorch/$name"
  for lib in "$plat"*.dylib "$plat"*.so "$plat"*.jnilib; do
    [[ -f "$lib" ]] || continue
    cp -f "$lib" "target/classes/org/bytedeco/pytorch/$name/"
  done
done

echo "==> done"
