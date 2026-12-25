#!/bin/bash
# Build a PARSE-ONLY copy of the libtorch include tree.
#
# Why: JavaCPP's Parser ignores C++ bit-fields (`bool x : 1;`) but cannot
# parse a default member initializer on them (`bool x : 1 = false;`), a
# construct that libtorch >= 2.15 uses in c10/core/TensorOptions.h,
# c10/core/AutogradState.h and c10/core/TensorImpl.h.
#
# The stripped initializer only affects how the *parser* sees the header.
# The bit-fields themselves are not exposed to Java (the Parser marks them
# @NoOffset), and the real headers used for the actual C++/JNI compilation
# stay untouched, so runtime semantics are unchanged.
#
# Usage:
#   scripts/make_parse_include.sh <include-root> <output-dir>
set -euo pipefail
ROOT="${1:?include root required}"
OUT="${2:?output dir required}"

rm -rf "$OUT"
mkdir -p "$OUT"

# Copy only the headers (and any adjacent non-header files needed by the
# parser such as .hpp/.inc); keep it small and fast.
( cd "$ROOT" && find . \( -name '*.h' -o -name '*.hpp' -o -name '*.inc' -o -name '*.ipp' \) -print0 ) \
  | while IFS= read -r -d '' f; do
      mkdir -p "$OUT/$(dirname "$f")"
      cp "$ROOT/$f" "$OUT/$f"
    done

# Strip default member initializers from bit-fields:
#   `bool requires_grad_ : 1 = false;`  ->  `bool requires_grad_ : 1;`
# The pattern `: <digits> =` only occurs on bit-field declarations.
# Walk the tree with perl directly: `find -exec {} +` and `xargs` both hit
# ARG_MAX limits (or are blocked by the sandbox) with 10k+ headers.
OUT_ABS="$(cd "$OUT" && pwd -P)"
perl -e '
    use File::Find;
    # no_chdir keeps $File::Find::name relative to the original cwd, so the
    # in-place rewrite below targets the right file.
    find({ no_chdir => 1, wanted => sub {
        return unless -f $_ && /\.h$/;
        my $f = $File::Find::name;
        open(my $in, "<", $f) or return;
        local $/; my $t = <$in>; close($in);
        my $n = ($t =~ s/(:\s*\d+\s*)=\s*[^;]*;/$1;/gs);
        if ($n) {
            open(my $out, ">", $f) or return;
            print $out $t; close($out);
        }
    }}, $ARGV[0]);
' "$OUT_ABS"
echo "Patched bit-field initializers in $OUT"

# The c10/util/complex_utils.h -> torch/headeronly/... rename (libtorch 2.15)
# and the removal of the deprecated torch.cholesky()/torch.qr() overloads are
# handled by the "shim" directory, which is added to the parse include paths
# separately by the POM.
