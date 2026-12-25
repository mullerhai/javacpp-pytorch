#!/usr/bin/env python3
"""List the exact tensor names + shapes from a safetensors shard header."""
import json
import struct
import sys

path = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else None

with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))

keys = sorted(k for k in hdr if k != "__metadata__")
if want:
    keys = [k for k in keys if want in k]
for k in keys:
    print(k, hdr[k].get("shape"), hdr[k].get("dtype"))
print(f"# total tensors: {len(hdr) - (1 if '__metadata__' in hdr else 0)}")
