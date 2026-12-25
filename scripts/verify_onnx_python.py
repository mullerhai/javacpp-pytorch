#!/usr/bin/env python
"""
Python 交叉验证：加载 Java 侧导出的 ONNX 模型，用 Python onnxruntime 推理，
与 Java 侧落盘的 eager 基准输出逐元素比对。

Java 侧每个模型目录包含：
    model.onnx          JavaCPP ONNXExporter 导出的模型
    manifest.json       { "inputs": [{"name":..,"dtype":..,"shape":[..],"file":..}],
                          "output": {"dtype":..,"shape":[..],"file":..} }
    in_*.bin            输入张量原始数据（小端）

用法：
    python scripts/verify_onnx_python.py --model-dir /tmp/mf_onnx
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ATOL = 1e-4
RTOL = 1e-3

_DTYPES = {
    "float32": np.float32,
    "float64": np.float64,
    "int64": np.int64,
    "int32": np.int32,
    "int16": np.int16,
    "bool": np.bool_,
    "uint8": np.uint8,
    "int8": np.int8,
}


def read_tensor(d: Path, spec: dict) -> np.ndarray:
    dtype = _DTYPES[spec["dtype"]]
    raw = (d / spec["file"]).read_bytes()
    arr = np.frombuffer(raw, dtype=dtype)
    shape = tuple(spec["shape"])
    expect = int(np.prod(shape)) if shape else 1
    if arr.size != expect:
        raise ValueError(
            f"{spec['file']}: 数据量不符 期望={expect} 实际={arr.size}")
    return arr.reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    root = Path(args.model_dir)
    if not root.is_dir():
        print(f"[错误] 目录不存在: {root}")
        return 2

    results = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if args.only and args.only not in d.name:
            continue
        onnx_path = d / "model.onnx"
        manifest_path = d / "manifest.json"
        if not onnx_path.exists() or not manifest_path.exists():
            continue

        entry = {"model": d.name}
        try:
            man = json.loads(manifest_path.read_text())
            feeds = {}
            for spec in man["inputs"]:
                feeds[spec["name"]] = read_tensor(d, spec)

            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(onnx_path), so,
                                        providers=["CPUExecutionProvider"])
            got = sess.run(None, feeds)
            outspec = man["output"]
            ref = read_tensor(d, outspec)

            if len(got) != 1:
                entry["status"] = "fail"
                entry["detail"] = f"输出个数不符: {len(got)}"
            else:
                out = np.asarray(got[0])
                if out.shape != ref.shape:
                    entry["status"] = "fail"
                    entry["detail"] = f"形状不符: onnx={out.shape} eager={ref.shape}"
                else:
                    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
                    maxdiff = float(diff.max()) if diff.size else 0.0
                    ok = bool(np.allclose(out, ref, atol=ATOL, rtol=RTOL))
                    entry["status"] = "pass" if ok else "fail"
                    entry["max_abs_diff"] = maxdiff
                    entry["shape"] = list(out.shape)
                    entry["detail"] = (f"max|Δ|={maxdiff:.3e}" if ok
                                       else f"最大绝对偏差={maxdiff:.3e}")
        except Exception as e:  # noqa: BLE001
            entry["status"] = "fail"
            entry["detail"] = f"{type(e).__name__}: {e}"

        results.append(entry)
        tag = {"pass": "通过", "fail": "失败"}.get(entry["status"], "跳过")
        print(f"[{tag}] {d.name:<40} {entry['detail']}")

    n_pass = sum(1 for r in results if r["status"] == "pass")
    n_fail = sum(1 for r in results if r["status"] == "fail")
    print("=" * 78)
    print(f" Python 交叉验证汇总: 模型={len(results)} 通过={n_pass} 失败={n_fail}")
    print("=" * 78)

    if args.report:
        Path(args.report).write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"报告已写入: {args.report}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
