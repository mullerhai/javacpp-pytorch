#!/usr/bin/env python3
"""Fetch the gloo public headers for the exact commit pytorch v2.15.0 pins.

Only *.h / *.hpp files are downloaded: the JNI glue layer only needs the
declarations, not the implementation. The result is written into
cppbuild/<platform>/include/gloo so <gloo/algorithm.h> resolves.
"""
import base64
import json
import os
import sys
import time
import urllib.request

REPO = "pytorch/gloo"
REF = "74cc005ae13f69c11d8a41e50b42025b6730e796"
DEST = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gloo_include"
API = "https://api.github.com/repos/%s/contents/%s?ref=%s"
HDRS = {"Accept": "application/vnd.github+json", "User-Agent": "curl/8"}


def get(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HDRS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as exc:  # noqa: BLE001 - network is flaky
            print("  retry %d (%s)" % (attempt + 1, exc), flush=True)
            time.sleep(4)
    return None


def walk(path, out):
    data = get(API % (REPO, path, REF))
    if data is None:
        return
    if isinstance(data, dict):
        print("  ERROR %s -> %s" % (path, data.get("message")), flush=True)
        return
    for e in data:
        if e["type"] == "dir":
            walk(e["path"], out)
        elif e["name"].endswith((".h", ".hpp")):
            target = os.path.join(out, e["path"])
            os.makedirs(os.path.dirname(target), exist_ok=True)
            blob = get(e["git_url"].replace("/git/blobs/", "/git/blobs/") + "&" if False else
                       "https://api.github.com/repos/%s/git/blobs/%s" % (REPO, e["sha"]))
            if not blob or "content" not in blob:
                print("  skip %s" % e["path"], flush=True)
                continue
            data_bytes = base64.b64decode(blob["content"])
            with open(target, "wb") as f:
                f.write(data_bytes)
    # also fetch raw subdirs listed above


def main():
    os.makedirs(DEST, exist_ok=True)
    for root in ("gloo",):
        walk(root, DEST)
    n = sum(len(files) for _, _, files in os.walk(DEST))
    print("fetched %d files into %s" % (n, DEST))


if __name__ == "__main__":
    main()
