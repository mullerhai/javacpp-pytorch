#!/usr/bin/env python3
"""定位自研导入器与 ORT 的第一处数值分歧。

★ 与 onnx_import_verify_num.py 使用**完全相同**的形状搜索逻辑 ★
（否则两者用的输入形状不同，中间张量对不上，定位就会跑偏）。

用法:
    python3 scripts/onnx_import_bisect4.py <model_dir> [--tol 1e-4]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_import_verify_num as V   # noqa: E402

RUNNER = "/tmp/onnx_import_run"


def truncate(onnx_path, out_path, name):
    m = onnx.load(onnx_path)
    del m.graph.output[:]
    vi = onnx.ValueInfoProto()
    vi.name = name
    m.graph.output.append(vi)
    onnx.save(m, out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    p = a.model
    if os.path.isdir(p):
        p = os.path.join(p, "model.onnx")
    tag = os.path.basename(os.path.dirname(os.path.abspath(p)))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    skip = V.initializer_names(p)
    feeds, ref = V.find_working_shape(sess, 4, skip=skip)
    print(f"[{tag}] 可行输入形状: "
          f"{ {k: list(v.shape) for k, v in feeds.items()} }")

    model = onnx.load(p)
    producer = {}
    order = []
    for n in model.graph.node:
        for o in n.output:
            if o:
                producer[o] = n
                order.append(o)

    with tempfile.TemporaryDirectory() as td:
        ips = []
        for k, arr in enumerate(feeds.values()):
            q = os.path.join(td, f"i{k}.npy")
            np.save(q, arr)
            ips.append(q)
        nbad = 0
        for name in order:
            tp = truncate(p, os.path.join(td, "t.onnx"), name)
            so2 = ort.SessionOptions()
            so2.log_severity_level = 3
            try:
                ss = ort.InferenceSession(tp, so2,
                                          providers=["CPUExecutionProvider"])
                r = ss.run(None, feeds)[0]
            except Exception:
                continue
            if not isinstance(r, np.ndarray) or r.dtype.kind not in "fiu":
                continue
            op = os.path.join(td, "o.npy")
            rr = subprocess.run([RUNNER, tp] + ips + ["--out", op],
                                capture_output=True, text=True)
            if rr.returncode != 0:
                pn = producer.get(name)
                print(f"[运行失败] {name}: op={pn.op_type if pn else '?'} "
                      f"{(rr.stdout + rr.stderr).splitlines()[-1][:160] if (rr.stdout+rr.stderr).strip() else ''}")
                nbad += 1
                continue
            got = np.load(op)
            if got.shape != r.shape:
                pn = producer.get(name)
                print(f"[形状分歧] {name}: ort={r.shape} got={got.shape} "
                      f"op={pn.op_type if pn else '?'}")
                nbad += 1
                continue
            if r.dtype.kind != "f" or got.dtype.kind != "f":
                if not np.array_equal(got, r):
                    pn = producer.get(name)
                    print(f"[整数值分歧] {name} op={pn.op_type if pn else '?'}")
                    nbad += 1
                continue
            nan_g = bool(np.isnan(got).any())
            nan_r = bool(np.isnan(r).any())
            if nan_g != nan_r:
                pn = producer.get(name)
                print(f"[NaN 分歧] {name}: ort_nan={nan_r} got_nan={nan_g} "
                      f"op={pn.op_type if pn else '?'} node={pn.name if pn else ''}")
                nbad += 1
                continue
            if nan_g and nan_r:
                continue
            d = np.abs(got.astype(np.float64) - r.astype(np.float64))
            mx = float(d.max()) if d.size else 0.0
            sc = float(np.abs(r).max()) + 1e-12
            if mx / sc > a.tol:
                pn = producer.get(name)
                print(f"[数值分歧] {name}: op={pn.op_type if pn else '?'} "
                      f"node={pn.name if pn else ''} maxAbs={mx:.3e} "
                      f"rel={mx/sc:.3e} shape={r.shape}")
                nbad += 1
    print(f"\n[{tag}] 共 {nbad} 处分歧")
    return 0


if __name__ == "__main__":
    sys.exit(main())
