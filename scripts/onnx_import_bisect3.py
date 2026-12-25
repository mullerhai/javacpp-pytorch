#!/usr/bin/env python3
"""定位自研导入器与 ORT 的第一处数值分歧（用与 verify_num.py 相同的输入生成规则）。"""
import argparse, os, subprocess, sys, tempfile
import numpy as np
import onnx
import onnxruntime as ort

RUNNER = "/tmp/onnx_import_run"

def make_input(onnx_path, batch, seq):
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    init = {i.name for i in onnx.load(onnx_path, load_external_data=False).graph.initializer}
    out = []
    for mt in sess.get_inputs():
        if mt.name in init: continue
        shape = []
        for i, d in enumerate(mt.shape):
            if isinstance(d, int) and d > 0: shape.append(d)
            elif i == 1: shape.append(seq)
            else: shape.append(batch)
        ty = mt.type.replace("tensor(", "").replace(")", "")
        rng = np.random.default_rng(1234 + abs(hash(mt.name)) % 10000)
        if ty in ("int32", "int64"):
            arr = rng.integers(0, 8, size=shape).astype(np.int32 if ty == "int32" else np.int64)
        else:
            arr = rng.integers(0, 9, size=shape).astype(np.float32)
        out.append((mt.name, arr))
    return out

def truncate(onnx_path, out_path, name):
    m = onnx.load(onnx_path)
    del m.graph.output[:]
    vi = onnx.ValueInfoProto(); vi.name = name
    m.graph.output.append(vi)
    onnx.save(m, out_path)
    return out_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    p = a.model
    if os.path.isdir(p): p = os.path.join(p, "model.onnx")
    tag = os.path.basename(os.path.dirname(os.path.abspath(p)))
    model = onnx.load(p)
    feeds = dict(make_input(p, a.batch, a.seq))

    producer = {}; order = []
    for n in model.graph.node:
        for o in n.output:
            if o: producer[o] = n; order.append(o)

    with tempfile.TemporaryDirectory() as td:
        nbad = 0
        for name in order:
            tp = truncate(p, os.path.join(td, "t.onnx"), name)
            so = ort.SessionOptions(); so.log_severity_level = 3
            try:
                sess = ort.InferenceSession(tp, so, providers=["CPUExecutionProvider"])
                ref = sess.run(None, feeds)[0]
            except Exception:
                continue
            if not isinstance(ref, np.ndarray) or ref.dtype.kind not in "fiu": continue
            ips = []
            for k, arr in enumerate(feeds.values()):
                q = os.path.join(td, f"i{k}.npy"); np.save(q, arr); ips.append(q)
            op = os.path.join(td, "o.npy")
            r = subprocess.run([RUNNER, tp] + ips + ["--out", op], capture_output=True, text=True)
            if r.returncode != 0: continue
            got = np.load(op)
            if got.shape != ref.shape:
                pn = producer.get(name)
                print(f"[形状分歧] {name}: ort={ref.shape} got={got.shape} op={pn.op_type if pn else '?'}")
                nbad += 1; continue
            if ref.dtype.kind != "f" or got.dtype.kind != "f":
                if not np.array_equal(got, ref):
                    pn = producer.get(name)
                    print(f"[整数值分歧] {name} op={pn.op_type if pn else '?'}")
                    nbad += 1
                continue
            nan_g = np.isnan(got).any(); nan_r = np.isnan(ref).any()
            if nan_g != nan_r:
                pn = producer.get(name)
                print(f"[NaN 分歧] {name}: ort_nan={nan_r} got_nan={nan_g} op={pn.op_type if pn else '?'} node={pn.name if pn else ''}")
                nbad += 1; continue
            if nan_g and nan_r: continue
            d = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            mx = float(d.max()) if d.size else 0.0
            sc = float(np.abs(ref).max()) + 1e-12
            if mx / sc > a.tol:
                pn = producer.get(name)
                print(f"[数值分歧] {name}: op={pn.op_type if pn else '?'} node={pn.name if pn else ''} "
                      f"maxAbs={mx:.3e} rel={mx/sc:.3e} shape={ref.shape}")
                nbad += 1
    print(f"\n[{tag}] 共 {nbad} 处分歧")
    return 0

if __name__ == "__main__":
    sys.exit(main())
