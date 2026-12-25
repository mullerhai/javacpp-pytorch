#!/usr/bin/env python3
"""对比导入器与 ORT 的**指定**中间张量（按名字）。

用法:
    python3 scripts/onnx_import_cmp_tensor.py <model_dir> <tensor_name> [--seq N]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

RUNNER = "/tmp/onnx_import_run"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tensor")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=16)
    args = ap.parse_args()

    onnx_path = args.model
    if os.path.isdir(onnx_path):
        onnx_path = os.path.join(onnx_path, "model.onnx")

    model = onnx.load(onnx_path)
    init_names = {i.name for i in model.graph.initializer}
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    metas = [m for m in sess.get_inputs() if m.name not in init_names]
    rng = np.random.default_rng(1234)
    feeds = {}
    for m in metas:
        shape = []
        for i, d in enumerate(m.shape):
            if isinstance(d, int) and d > 0:
                shape.append(d)
            elif i == 1:
                shape.append(args.seq)
            else:
                shape.append(args.batch)
        mt = m.type.replace("tensor(", "").replace(")", "")
        if mt in ("int32", "int64"):
            arr = rng.integers(0, 8, size=shape).astype(
                np.int32 if mt == "int32" else np.int64)
        else:
            arr = rng.integers(0, 9, size=shape).astype(np.float32)
        feeds[m.name] = arr

    m2 = onnx.load(onnx_path)
    produced = set()
    for n in m2.graph.node:
        produced.update(o for o in n.output if o)
    existing = {o.name for o in m2.graph.output}
    for name in sorted(produced - existing):
        vi = onnx.ValueInfoProto()
        vi.name = name
        m2.graph.output.append(vi)
    so2 = ort.SessionOptions()
    so2.log_severity_level = 3
    s2 = ort.InferenceSession(m2.SerializeToString(), so2,
                              providers=["CPUExecutionProvider"])
    ort_map = dict(zip([o.name for o in s2.get_outputs()], s2.run(None, feeds)))

    with tempfile.TemporaryDirectory() as td:
        in_paths = []
        for k, arr in enumerate(feeds.values()):
            p = os.path.join(td, f"in{k}.npy")
            np.save(p, arr)
            in_paths.append(p)
        env = dict(os.environ)
        env["ONNX_DEBUG_INTERMEDIATES"] = "1"
        r = subprocess.run([RUNNER, onnx_path] + in_paths +
                           ["--out", os.path.join(td, "o.npy")],
                           capture_output=True, text=True, env=env)
        names = [ln.split("\t", 1)[1] for ln in r.stderr.splitlines()
                 if ln.startswith("INTER\t")]
        if args.tensor not in names:
            print(f"张量 '{args.tensor}' 不在中间张量列表里")
            return 1
        idx = names.index(args.tensor)
        out_paths = [os.path.join(td, f"m{k}.npy")
                     for k in range(len(names))]
        r2 = subprocess.run([RUNNER, onnx_path] + in_paths + ["--out"] + out_paths,
                            capture_output=True, text=True, env=env)
        if r2.returncode != 0:
            print("[失败]", r2.stdout.strip()[:400])
            return 1
        got = np.load(out_paths[idx])

    ref = ort_map.get(args.tensor)
    print(f"ORT  {args.tensor}: shape={ref.shape} dtype={ref.dtype}")
    print(f"IMP  {args.tensor}: shape={got.shape} dtype={got.dtype}")
    print("ORT 前16:", np.ravel(ref)[:16])
    print("IMP 前16:", np.ravel(got)[:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
