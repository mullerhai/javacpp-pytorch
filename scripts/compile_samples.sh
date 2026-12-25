#!/bin/bash
# 编译 samples/samples/*.java 到 target/samples-compile
#
# ★ 关键点 ★
# -sourcepath 里<b>不能</b>包含 src/main/java。
# 原因：javac 会把 sourcepath 里找到的 .java 源码<b>顺手编译</b>到 -d 目录，
# 于是 target/samples-compile 里会多出一份 src/main/java 的 class 副本。
# 运行期 classpath 是 "target/samples-compile:target/classes"，
# 样本目录排在前面 → 加载的是这份<b>过期副本</b>，
# 表现为「改了 src/main/java 的代码但运行时行为没变」（踩过两次）。
#
# 正确做法：src/main/java 的类由 maven 编译进 target/classes，
# 这里只把 samples/samples 放进 sourcepath。
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CP="target/classes"
for j in target/dependency/*.jar; do CP="$CP:$j"; done
mkdir -p target/samples-compile

# 清掉历史残留的重复 class，避免旧副本继续生效
find target/samples-compile -path '*/org/bytedeco/pytorch/*' -name '*.class' \
     ! -path '*/samples/*' -delete 2>/dev/null || true

javac -nowarn -proc:none -Xmaxerrs 60 -encoding UTF-8 \
  -d target/samples-compile -cp "$CP" \
  -sourcepath "src/gen/java:samples/samples" \
  "$@"
