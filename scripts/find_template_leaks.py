#!/usr/bin/env python3
"""Report C++ template syntax that leaked into the generated Java.

JavaCPP emits the C++ type name verbatim whenever it has no Info mapping for
it, which produces illegal Java identifiers such as:

    public native @ByVal c10::complex<c10::BFloat16> toBComplex32();
    public native @ByRef std::variant<std::unordered_set<std::string>,...> handles();

Anything of the form `name<...>` that survives *outside* of a string literal
(in particular outside of @Name("...") / @Cast("...") annotations) is therefore
a bug. Java generics never appear in JavaCPP's generated code, so every hit is
a real problem.

Usage: find_template_leaks.py <generated .java file or dir> [...]
"""
import re
import sys
import os

STRING = re.compile(r'"(?:\\.|[^"\\])*"')
# identifier immediately followed by a template argument list
TEMPLATE = re.compile(r'\b([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*<[^<>]*(?:<[^<>]*>[^<>]*)*>')


def strip_strings(text):
    """Blank out string literals so matches inside @Name("...") are ignored."""
    return STRING.sub('""', text)


def main(paths):
    hits = 0
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files.extend(os.path.join(root, n) for n in names if n.endswith('.java'))
        else:
            files.append(p)
    for path in sorted(files):
        with open(path, encoding='utf-8', errors='replace') as fh:
            for lineno, line in enumerate(fh, 1):
                stripped = strip_strings(line)
                for m in TEMPLATE.finditer(stripped):
                    hits += 1
                    print(f"{path}:{lineno}: {m.group(0)}")
    print(f"--- {hits} template leak(s)")
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
