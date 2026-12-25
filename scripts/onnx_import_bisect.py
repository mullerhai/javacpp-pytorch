#!/usr/bin/env python3
"""定位自研导入器与 ONNX Runtime 的**第一处**数值分歧。

做法：
  1. 导入器在 ONNX_DEBUG_INTERMEDIATES 模式下把**每个中间张量**
     都作为图输出，Python 侧拿到这些名字；
  2. ONNX Runtime 把同样的中间张量加成输出跑一遍；
  3. 按 ONNX 节点顺序逐个比较，找出第一个出现分歧的张量，
     以及它的**生产算子**——那就是翻译错的算子。

用法:
    python3 scripts/onnx_import_bisect.py <model_dir> [--seq N] [--batch N]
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
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=16)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    onnx_path = args.model
    if os.path.isdir(onnx_path):
        onnx_path = os.path.join(onnx_path, "model.onnx")
    tag = os.path.basename(os.path.dirname(os.path.abspath(onnx_path)))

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

    # ORT：把所有中间张量加成输出。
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
    ort_names = [o.name for o in s2.get_outputs()]
    ort_vals = s2.run(None, feeds)
    ort_map = dict(zip(ort_names, ort_vals))

    # 导入器：导出全部中间张量。
    with tempfile.TemporaryDirectory() as td:
        in_paths = []
        for k, arr in enumerate(feeds.values()):
            p = os.path.join(td, f"in{k}.npy")
            np.save(p, arr)
            in_paths.append(p)
        env = dict(os.environ)
        env["ONNX_DEBUG_INTERMEDIATES"] = "1"
        r = subprocess.run([RUNNER, onnx_path] + in_paths + ["--out",
                                                              os.path.join(td, "o.npy")],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            print("[导入器失败]", r.stdout.strip()[:600], r.stderr.strip()[:400])
            return 1
        inter_names = [ln.split("\t", 1)[1] for ln in r.stderr.splitlines()
                       if ln.startswith("INTER\t")]        # 导入器把所有中间张量塞进一个元组，只写出了第一个。
        # 改成用 --out 逐个写出：重新调用一次，指定 N 个输出路径。
        out_paths = [os.path.join(td, f"m{k}.npy") for k in range(len(inter_names))]
        r2 = subprocess.run([RUNNER, onnx_path] + in_paths + ["--out"] + out_paths,
                            capture_output=True, text=True, env=env)
        if r2.returncode != 0:
            print("[导入器失败]", r2.stdout.strip()[:600])
            return 1
        imp_vals = [np.load(p) for p in out_paths]

    if len(inter_names) != len(imp_vals):
        print(f"[数量不符] names={len(inter_names)} vals={len(imp_vals)}")

    # 按 ONNX 节点顺序找到「生产这个中间张量的算子」。
    producer = {}
    for n in model.graph.node:
        for o in n.output:
            if o:
                producer[o] = n

    first_bad = None
    checked = 0
    for name, got in zip(inter_names, imp_vals):
        if name not in ort_map:
            continue
        ref = ort_map[name]
        checked += 1
        if not isinstance(ref, np.ndarray) or ref.dtype.kind not in "fiu":
            continue
        if got.shape != ref.shape:
            print(f"[形状分歧] {name}: ort={ref.shape} got={got.shape}")
            first_bad = name
            break
        if ref.dtype.kind != "f" or got.dtype.kind != "f":
            if not np.array_equal(got, ref):
                print(f"[整数值分歧] {name}")
                first_bad = name
                break
            continue
        d = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        mx = float(d.max()) if d.size else 0.0
        sc = float(np.abs(ref).max()) + 1e-12
        if mx / sc > args.tol:
            print(f"[数值分歧] {name}: maxAbs={mx:.3e} rel={mx/sc:.3e} "
                  f"shape={ref.shape}")
            first_bad = name
            break

    print(f"\n检查了 {checked} 个中间张量")
    if first_bad is None:
        print("==> 没有发现分歧（最终输出差异来自别处）")
        return 0

    pn = producer.get(first_bad)
    if pn is not None:
        print(f"==> 第一个分歧张量 '{first_bad}' 的生产算子: "
              f"{pn.op_type} (node={pn.name})")
        print(f"    输入: {list(pn.input)}")
        print(f"    属性: {[(a.name, a.i if a.type == 2 else '...') for a in pn.attribute]}")
        # 上游的输入张量是否也对？
        for i in pn.input:
            if i in ort_map:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
