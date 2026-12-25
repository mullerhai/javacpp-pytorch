#!/usr/bin/env python3
"""批量运行 C++ ONNX 导入校验程序。

对每个用例：
  1. 调用 /tmp/onnx_import_verify <case>.onnx <case>.bin
  2. 解析输出里的 PASS/FAIL 与 worst 偏差
  3. 汇总成一张表

用法：
    python3 scripts/onnx_op_verify.py --dir /tmp/onnx_ops
    python3 scripts/onnx_op_verify.py --dir /tmp/onnx_ops --only LSTM,GRU
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

VERIFY_BIN = "/tmp/onnx_import_verify"

# 偏差容差。Attention 的 softmax / 大矩阵乘误差比普通算子略大。
DEFAULT_TOL = 1e-4


def run_case(dirpath: str, case: str, tol: float, verbose: bool) -> dict:
    onnx_path = os.path.join(dirpath, f"{case}.onnx")
    bin_path = os.path.join(dirpath, f"{case}.bin")
    if not os.path.exists(onnx_path) or not os.path.exists(bin_path):
        return {"case": case, "status": "MISSING", "worst": None}

    proc = subprocess.run([VERIFY_BIN, onnx_path, bin_path],
                          capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    if verbose:
        print(f"--- {case} ---\n{out.strip()}\n")

    m = re.search(r"worst\s*=\s*([0-9.eE+-]+)", out)
    worst = float(m.group(1)) if m else None

    if "FAIL" in out:
        status = "FAIL"
    elif "PASS" in out:
        status = "PASS" if (worst is None or worst <= tol) else "FAIL"
    else:
        status = "ERROR"
    return {"case": case, "status": status, "worst": worst,
            "msg": out.strip().splitlines()[-1] if out.strip() else ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/onnx_ops")
    ap.add_argument("--only", default=None,
                    help="逗号分隔的用例名；不给则跑目录里全部用例")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOL)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    manifest_path = os.path.join(args.dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        cases = list(manifest.keys())
    else:
        cases = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(args.dir) if f.endswith(".onnx"))

    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        cases = [c for c in cases if c in want]

    results = [run_case(args.dir, c, args.tolerance, args.verbose)
               for c in cases]

    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_err = sum(1 for r in results if r["status"] in ("ERROR", "MISSING"))

    print(f"\n{'=' * 72}")
    print(f"用例总数 {len(results)}  PASS {n_pass}  FAIL {n_fail}  "
          f"ERROR/MISSING {n_err}")
    print("=" * 72)
    for r in results:
        worst = "-" if r["worst"] is None else f"{r['worst']:.3e}"
        print(f"{r['status']:8s} {r['case']:28s} worst={worst:12s} "
              f"{r.get('msg', '')[:70]}")

    return 0 if (n_fail == 0 and n_err == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
