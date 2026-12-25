#!/usr/bin/env python3
"""Recompute unified-diff hunk headers from the actual hunk bodies.

A hunk header ``@@ -oldStart,oldCount +newStart,newCount @@`` must agree with
the number of context/removed lines (old) and context/added lines (new) that
follow it. When the two disagree, GNU/BSD ``patch`` aborts with
``malformed patch at line N`` and the whole patch is lost — silently skipping
every JavaCPP header fix the patch carries.

This script rewrites only the counts (never the line numbers or the body),
so it is safe to run on an already-correct patch: it is a no-op then.
"""
import re
import sys

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def recount(lines):
    """Return the patch with corrected hunk headers."""
    out = []
    i = 0
    n = len(lines)
    fixed = 0
    while i < n:
        line = lines[i]
        m = HUNK.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        old_start = int(m.group(1))
        new_start = int(m.group(3))
        tail = m.group(5)
        header_idx = len(out)
        i += 1
        body = []
        old_count = 0
        new_count = 0
        while i < n:
            cur = lines[i]
            if cur.startswith("@@") or cur.startswith("diff --git") \
                    or cur.startswith("--- ") or cur.startswith("index "):
                break
            if cur.startswith("\\"):  # "\ No newline at end of file"
                body.append(cur)
                i += 1
                continue
            if cur == "":
                # A truly empty line inside a hunk body is malformed. In a
                # unified diff an empty context line is written as a single
                # space; an empty line here means the author dropped the
                # leading space. Treat it as a context line so the counts
                # stay right, and restore the space below.
                body.append(" ")
                old_count += 1
                new_count += 1
                i += 1
                continue
            kind = cur[0]
            if kind == "-":
                old_count += 1
            elif kind == "+":
                new_count += 1
            elif kind == " ":
                old_count += 1
                new_count += 1
            else:
                break
            body.append(cur)
            i += 1
        want_old = int(m.group(2)) if m.group(2) else 1
        want_new = int(m.group(4)) if m.group(4) else 1
        if (want_old, want_new) != (old_count, new_count):
            fixed += 1
            sys.stderr.write(
                "hunk at line %d: header said -%d +%d, body is -%d +%d -> corrected\n"
                % (header_idx + 1, want_old, want_new, old_count, new_count))
        # A count of 1 is the implicit default and must be written out only
        # when it differs from the default; GNU patch accepts both forms.
        old_part = "%d" % old_start if old_count == 1 else "%d,%d" % (old_start, old_count)
        new_part = "%d" % new_start if new_count == 1 else "%d,%d" % (new_start, new_count)
        out.append("@@ -%s +%s @@%s" % (old_part, new_part, tail))
        out.extend(body)
    return out, fixed


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: fix_patch_hunks.py <patch-file>\n")
        return 2
    path = argv[1]
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as fh:
        text = fh.read()
    lines = text.split("\n")
    out, fixed = recount(lines)
    if fixed:
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as fh:
            fh.write("\n".join(out))
        print("fixed %d hunk header(s) in %s" % (fixed, path))
    else:
        print("%s: all hunk headers already correct" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
