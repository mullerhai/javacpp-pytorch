#!/bin/bash
# Fast iteration loop for the pytorch preset's JavaCPP glue layer.
#
#   1. recompile the preset sources (src/main/java/.../presets/*.java)
#   2. re-parse the libtorch headers into a scratch directory
#   3. compile the generated Java and report syntax errors
#
# This reproduces what `mvn generate-sources` + `javac` does, but in ~15 s
# instead of ~5 min, because it skips the Maven reactor and the native build.
set -e

ROOT="/Users/muller/Downloads/javacpp-mini-torch-master/pytorch"
M2="$HOME/.m2/repository"
OUT="/tmp/ptparse"
INC="$ROOT/cppbuild/macosx-arm64/pytorch/torch/include"
GEN="$OUT/gen"

# libtorch's public API headers (torch/torch.h, torch/types.h, …) live in
# torch/csrc/api/include, NOT directly under torch/include. Without that
# directory on the include path the parser fails with
#   "Could not parse \"torch/torch.h\": File does not exist"
# when it follows an #include from one of the distributed/rpc headers.
INC="$INC:$ROOT/cppbuild/macosx-arm64/pytorch/torch/include/torch/csrc/api/include"

# The presets inherit from openblas, so the parser needs the openblas
# headers (cblas.h, lapack.h, …) on the include path, exactly like the
# Maven build's <includePaths>.
for d in \
    "$ROOT/../openblas/src/main/resources/org/bytedeco/openblas/include" \
    "$ROOT/../openblas/target/classes/org/bytedeco/openblas/include" \
    "$ROOT/../openblas/cppbuild/macosx-arm64/include" \
    "$ROOT/../numpy/cppbuild/macosx-arm64/include" \
    "$ROOT/../cpython/cppbuild/macosx-arm64/include"
do
    [[ -d "$d" ]] && INC="$INC:$d"
done
INC="$INC:$ROOT/target/classes/org/bytedeco/pytorch/include"

CP="$M2/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/openblas/0.3.34-1.5.14/openblas-0.3.34-1.5.14-macosx-arm64.jar"
CP="$CP:$M2/org/bytedeco/openblas/0.3.34-1.5.14/openblas-0.3.34-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/cuda/13.3-9.25-1.5.14/cuda-13.3-9.25-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/tensorrt/11.2-1.5.14/tensorrt-11.2-1.5.14.jar"
CP="$CP:$M2/org/bytedeco/tritonserver/2.71.0-1.5.14/tritonserver-2.71.0-1.5.14.jar"
# The manual helpers under src/main/java use parquet / iceberg / minio /
# ffmpeg / opencv / gloo, so the compile needs the same third-party jars
# that Maven resolves into target/dependency.
if [[ -d "$ROOT/target/dependency" ]]; then
    for j in "$ROOT/target/dependency"/*.jar; do
        [[ -f "$j" ]] && CP="$CP:$j"
    done
fi

echo "== re-installing libtorch 2.15 shims =="
bash "$ROOT/scripts/install_libtorch215_shims.sh"

echo "== syncing include headers into target/classes =="
# The parser's include path points at target/classes (the Maven-copied
# resources), NOT src/main/resources. If the two drift apart the parser
# silently reads stale headers and the freshly added natives never show up
# in the generated Java.
mkdir -p "$ROOT/target/classes/org/bytedeco/pytorch/include"
cp -R "$ROOT/src/main/resources/org/bytedeco/pytorch/include/." \
      "$ROOT/target/classes/org/bytedeco/pytorch/include/"

echo "== compiling preset sources =="
mkdir -p "$OUT/classes"
find "$ROOT/src/main/java/org/bytedeco/pytorch/presets" -name "*.java" > "$OUT/presets.txt"
javac -nowarn -proc:none -d "$OUT/classes" -cp "$CP" @"$OUT/presets.txt"
# the preset resolves its parse list from a classpath resource
cp "$ROOT/src/main/resources/org/bytedeco/pytorch/presets/"*_include.h "$OUT/classes/org/bytedeco/pytorch/presets/" 2>/dev/null || true
cp "$ROOT/src/main/resources/org/bytedeco/pytorch/presets/"*.txt "$OUT/classes/org/bytedeco/pytorch/presets/" 2>/dev/null || true
# the standalone parse driver lives outside the source tree
javac -nowarn -proc:none -d "$OUT" -cp "$CP:$OUT/classes" "$OUT/ParseDriver.java"

echo "== parsing libtorch headers =="
rm -rf "$GEN"
mkdir -p "$GEN"
# The maven plugin parses all the pytorch presets in one pass, and the peers
# they generate refer to each other (torch_cuda needs the DeviceStats peer
# from c10/core/CachingDeviceAllocator.h, torch_gloo provides the
# org.bytedeco.pytorch.gloo package, …), so they all have to be parsed here
# as well.
java -cp "$CP:$OUT/classes:$OUT" -Dtorch.include="$INC" ParseDriver "$GEN" \
    org.bytedeco.pytorch.presets.torch \
    org.bytedeco.pytorch.presets.torch_cuda \
    org.bytedeco.pytorch.presets.torch_gloo \
    org.bytedeco.pytorch.presets.torch_mpi \
    org.bytedeco.pytorch.presets.torch_nccl \
    org.bytedeco.pytorch.presets.torch_rpc \
    2>&1 | grep -vE "^Info: Parsing|^Info: Targeting" | tail -30

echo "== relocating peer classes into subpackages =="
# The Maven build runs relocate_packages.py at process-sources, right after
# the parse and before javac. Without it the generated tree still has all
# peers in the root package, so the `import org.bytedeco.pytorch.nn.*`
# lines that the parser emits do not resolve and javac reports thousands
# of bogus "package does not exist" errors.
#
# The script also rewrites src/main/java (manual helpers). We point it at a
# throwaway copy so the fast loop never mutates the real source tree.
rm -rf "$OUT/main-copy"
mkdir -p "$OUT/main-copy"
cp -R "$ROOT/src/main/java/." "$OUT/main-copy/"
python3 "$ROOT/scripts/relocate_packages.py" --gen-dir "$GEN" --main-dir "$OUT/main-copy" > "$OUT/relocate.log" 2>&1 || {
    echo "relocate_packages.py failed:"; tail -20 "$OUT/relocate.log"; exit 1; }

echo "== running post-parse generators =="
# These three run at process-sources in the Maven build, after the parse and
# after the relocation. They add the TORCH_ARG fluent setters, inject the
# state_dict/load_state_dict natives into nn/Module and strip the
# multi-argument @Virtual(method="forward") annotations.
java -cp "$CP:$OUT/classes" "$ROOT/src/main/java/org/bytedeco/pytorch/presets/NNOptionsFluentSetterGenerator.java" "$GEN" > "$OUT/nnopts.log" 2>&1 || {
    echo "NNOptionsFluentSetterGenerator failed:"; tail -20 "$OUT/nnopts.log"; exit 1; }
java -cp "$CP:$OUT/classes" "$ROOT/src/main/java/org/bytedeco/pytorch/presets/ModuleMethodGenerator.java" "$GEN" > "$OUT/modmeth.log" 2>&1 || {
    echo "ModuleMethodGenerator failed:"; tail -20 "$OUT/modmeth.log"; exit 1; }
/bin/sh "$ROOT/src/main/java/org/bytedeco/pytorch/presets/strip_module_forward.sh" "$GEN" > "$OUT/stripfwd.log" 2>&1 || {
    echo "strip_module_forward.sh failed:"; tail -20 "$OUT/stripfwd.log"; exit 1; }

echo "== compiling generated Java =="
# Maven compiles src/main/java and src/gen/java together in the same
# javac invocation, so the fast loop does the same: the generated peers
# reference the manual helpers (org.bytedeco.pytorch.nn.Module etc.) and
# vice versa.
rm -rf "$OUT/classes-gen"
mkdir -p "$OUT/classes-gen"
find "$GEN" "$OUT/main-copy" -name "*.java" > "$OUT/gen.txt"
set +e
javac -nowarn -proc:none -Xmaxerrs 10000 --add-modules jdk.incubator.vector -d "$OUT/classes-gen" -cp "$CP:$OUT/classes" @"$OUT/gen.txt" \
    2> "$OUT/javac.log"
set -e
grep -E "error:" "$OUT/javac.log" | sed 's/:[0-9]*: error:.*//' | sort -u
echo "-- total errors: $(grep -c 'error:' "$OUT/javac.log" || true)"
