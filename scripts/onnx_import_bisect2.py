#!/usr/bin/env python3
"""逐节点定位自研导入器与 ONNX Runtime 的第一处数值分歧。

做法（不改动导入器的图，可信）：
  1. 把 ONNX 图的输出换成某个中间张量，得到「截断模型」；
  2. ORT 跑截断模型 -> 参考值；
  3. 自研导入器跑同一个截断模型（它的输出就是那个中间张量）-> 实际值；
  4. 逐步推进，第一个不一致的中间张量的**生产算子**就是问题所在。

用法:
    python3 scripts/onnx_import_bisect2.py <model_dir> [--seq N] [--batch N]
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


def make_input(onnx_path, batch, seq):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    init_names = {i.name for i in onnx.load(
        onnx_path, load_external_data=False).graph.initializer}
    metas = [m for m in sess.get_inputs() if m.name not in init_names]
    rng = np.random.default_rng(1234)
    feeds = {}
    for m in metas:
        shape = []
        for i, d in enumerate(m.shape):
            if isinstance(d, int) and d > 0:
                shape.append(d)
            elif i == 1:
                shape.append(seq)
            else:
                shape.append(batch)
        mt = m.type.replace("tensor(", "").replace(")", "")
        if mt in ("int32", "int64"):
            arr = rng.integers(0, 8, size=shape).astype(
                np.int32 if mt == "int32" else np.int64)
        else:
            arr = rng.integers(0, 9, size=shape).astype(np.float32)
        feeds[m.name] = arr
    return feeds


def truncate(onnx_path, out_path, tensor_name):
    m = onnx.load(onnx_path)
    del m.graph.output[:]
    vi = onnx.ValueInfoProto()
    vi.name = tensor_name
    m.graph.output.append(vi)
    onnx.save(m, out_path)
    return out_path


def run_ort(path, feeds):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    try:
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        return s.run(None, feeds)[0]
    except Exception:
        return None


def run_imp(path, feeds, td, tag):
    in_paths = []
    for k, arr in enumerate(feeds.values()):
        p = os.path.join(td, f"in_{tag}_{k}.npy")
        np.save(p, arr)
        in_paths.append(p)
    out_p = os.path.join(td, f"out_{tag}.npy")
    r = subprocess.run([RUNNER, path] + in_paths + ["--out", out_p],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        return np.load(out_p)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=16)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    onnx_path = args.model
    if os.path.isdir(onnx_path):
        onnx_path = os.path.join(onnx_path, "model.onnx")
    tag = os.path.basename(os.path.dirname(os.path.abspath(onnx_path)))

    model = onnx.load(onnx_path)
    feeds = make_input(onnx_path, args.batch, args.seq)

    # 按节点顺序列出所有中间张量。
    producer = {}
    order = []
    for n in model.graph.node:
        for o in n.output:
            if o:
                producer[o] = n
                order.append(o)

    with tempfile.TemporaryDirectory() as td:
        bad = []
        for name in order:
            tp = truncate(onnx_path, os.path.join(td, "t.onnx"), name)
            ref = run_ort(tp, feeds)
            if ref is None:
                continue
            if not isinstance(ref, np.ndarray) or ref.dtype.kind not in "fiu":
                continue
            got = run_imp(tp, feeds, td, "x")
            if got is None:
                continue
            if got.shape != ref.shape:
                print(f"[形状分歧] {name}: ort={ref.shape} got={got.shape}")
                pn = producer.get(name)
                if pn:
                    print(f"  ==> 生产算子 {pn.op_type} (node={pn.name}) "
                          f"inputs={list(pn.input)}")
                bad.append((name, pn.op_type if pn else "?", 1.0))
                continue
            if ref.dtype.kind != "f" or got.dtype.kind != "f":
                if not np.array_equal(got, ref):
                    print(f"[整数值分歧] {name}")
                    pn = producer.get(name)
                    if pn:
                        print(f"  ==> 生产算子 {pn.op_type} (node={pn.name})")
                    bad.append((name, pn.op_type if pn else "?", 1.0))
                continue
            d = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            mx = float(d.max()) if d.size else 0.0
            sc = float(np.abs(ref).max()) + 1e-12
            if mx / sc > args.tol:
                pn = producer.get(name)
                op = pn.op_type if pn else "?"
                node = pn.name if pn else "?"
                print(f"[数值分歧] {name}: op={op} node={node} "
                      f"maxAbs={mx:.3e} rel={mx/sc:.3e} shape={ref.shape}")
                bad.append((name, op, node, mx / sc))
                continue

    print(f"\n[{tag}] 共 {len(bad)} 个中间张量分歧")
    return 0


if __name__ == "__main__":
    sys.exit(main())
