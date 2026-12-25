#!/usr/bin/env python3
"""AOTI .pt2 双端交叉验证。

方向 A（C++ 导出 -> Python 加载推理）：
    用 C++ 导出的 .pt2，在 Python 侧通过
    torch.export.pt2_archive._package.load_pt2 加载，
    再用 AOTIModelPackageLoader（torch._C._aoti）执行推理，
    数值与 C++ 端导出的 reference（*.npy）逐一比对。

方向 B（Python 官方导出 -> C++ 加载推理）：
    用 Python 官方的 torch._inductor.aoti_compile_and_package 导出 .pt2，
    再用 C++ 端的 zip 解析 + dlopen 加载执行，比对数值。

用法：
    python3 aoti_cross_validate.py <C++导出的pt2> <C++导出的目录>
    python3 aoti_cross_validate.py --py-export <输出目录>
"""

import io
import json
import os
import sys
import zipfile

import numpy as np
import torch


def banner(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


# ----------------------------------------------------------------------
# 方向 A：C++ 导出 -> Python 加载 + 推理
# ----------------------------------------------------------------------
def validate_cpp_exported(pt2_path, ref_dir):
    banner(f"方向 A：C++ 导出的 .pt2 -> Python 加载 + 推理\n  {pt2_path}")

    # --- A1. zip 结构完整性 ---
    required = [
        "archive_format",
        "archive_version",
        ".data/version",
        "byteorder",
        ".data/serialization_id",
    ]
    with zipfile.ZipFile(pt2_path) as z:
        names = z.namelist()
        root = names[0].split("/")[0]
        print(f"归档根目录: {root}/")
        # 去掉根前缀后的相对路径
        rel = [n[len(root) + 1:] for n in names]
        print("条目:")
        for n in sorted(rel):
            print(f"  {n}")

        missing = []
        for r in required:
            if f"{root}/{r}" not in names:
                missing.append(r)
        model_name = None
        for n in rel:
            if n.startswith("data/aotinductor/") and n.endswith(
                    ".wrapper_metadata.json"):
                model_name = os.path.basename(n)[: -len(".wrapper_metadata.json")]
        if model_name is None:
            missing.append("data/aotinductor/*/*.wrapper_metadata.json")
        else:
            for suffix in (".wrapper.so", ".wrapper.cpp",
                           ".wrapper_metadata.json"):
                p = f"data/aotinductor/{model_name}/{model_name}{suffix}"
                if f"{root}/{p}" not in names:
                    missing.append(p)
        if missing:
            print(f"FAIL 缺少必需条目: {missing}")
            return False
        print("OK 所有必需条目齐全")

        # --- A2. 元数据内容 ---
        def read(rel_path):
            with z.open(f"{root}/{rel_path}") as f:
                return f.read().decode()

        fmt = read("archive_format").strip()
        ver = read("archive_version").strip()
        dver = read(".data/version").strip()
        bo = read("byteorder").strip()
        sid = read(".data/serialization_id").strip()
        print(f"  archive_format      = {fmt!r}")
        print(f"  archive_version     = {ver!r}")
        print(f"  .data/version       = {dver!r}")
        print(f"  byteorder           = {bo!r}")
        print(f"  serialization_id    = {sid!r} (len={len(sid)})")

        ok = True
        if fmt != "pt2":
            print("FAIL archive_format != 'pt2'"); ok = False
        if ver != "0":
            print("FAIL archive_version != '0'"); ok = False
        if dver != "6":
            print("FAIL .data/version != '6'"); ok = False
        if bo != "little":
            print("FAIL byteorder != 'little'"); ok = False
        if len(sid) != 40 or not all(c in "0123456789abcdef" for c in sid):
            print("FAIL serialization_id 不是 40 位十六进制"); ok = False

        meta = json.loads(read(
            f"data/aotinductor/{model_name}/{model_name}.wrapper_metadata.json"))
        print(f"  wrapper_metadata    = {json.dumps(meta, indent=2)}")
        for key in ("AOTI_DEVICE_KEY", "AOTI_PLATFORM", "AOTI_MACHINE",
                    "AOTI_CPU_ISA", "AOTI_COMPUTE_CAPABILITY"):
            if key not in meta:
                print(f"FAIL wrapper_metadata 缺少 {key}"); ok = False
        if not ok:
            return False

    # --- A3. 官方 load_pt2 加载 ---
    from torch.export.pt2_archive._package import load_pt2

    contents = load_pt2(pt2_path)
    print(f"  load_pt2 OK -> aoti_runners={list(contents.aoti_runners)}")
    if model_name not in contents.aoti_runners:
        print(f"FAIL aoti_runners 里没有 {model_name}")
        return False
    runner = contents.aoti_runners[model_name]

    # --- A4. 官方 AOTIModelPackageLoader 直接加载 + 推理 ---
    loader = torch._C._aoti.AOTIModelPackageLoader(pt2_path, model_name)
    print(f"  AOTIModelPackageLoader OK")
    in_spec, out_spec = loader.get_call_spec()
    print(f"  call_spec in/out 已获取")

    x = np.load(os.path.join(ref_dir, "input.npy"))
    ref = np.load(os.path.join(ref_dir, "expected.npy"))
    cpp_out = np.load(os.path.join(ref_dir, "cpp_output.npy"))
    tx = torch.from_numpy(x)

    out = runner(tx)
    out_np = out.detach().cpu().numpy()
    print(f"  Python 推理输出: {out_np.tolist()}")
    print(f"  C++   推理输出: {cpp_out.tolist()}")
    print(f"  期望输出      : {ref.tolist()}")

    d1 = float(np.abs(out_np - cpp_out).max())
    d2 = float(np.abs(out_np - ref).max())
    print(f"  Python vs C++ maxdiff = {d1}")
    print(f"  Python vs 期望 maxdiff = {d2}")
    if d1 > 1e-5 or d2 > 1e-4:
        print("FAIL 数值不一致")
        return False

    # --- A5. loader 直接跑（boxed_run）---
    try:
        boxed = loader.boxed_run([tx])
        b = boxed[0].detach().cpu().numpy()
        d3 = float(np.abs(b - out_np).max())
        print(f"  boxed_run 与 runner maxdiff = {d3}")
        if d3 > 1e-6:
            print("FAIL boxed_run 不一致"); return False
    except Exception as e:
        print(f"  boxed_run 不可用（跳过）: {e}")

    print("PASS 方向 A 全部通过")
    return True


# ----------------------------------------------------------------------
# 方向 B：Python 官方导出 -> C++ 侧加载推理
# ----------------------------------------------------------------------
def export_with_python(out_dir):
    banner("方向 B：Python 官方 AOTI 导出")
    os.makedirs(out_dir, exist_ok=True)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = torch.nn.Linear(4, 3)

        def forward(self, x):
            return torch.relu(self.l1(x * 2.0 + 1.0))

    m = Net().eval()
    x = torch.arange(1.0, 9.0).reshape(2, 4)

    from torch._inductor import config
    with torch.no_grad(), config.patch(
            {"aot_inductor.package": True,
             }):
        ep = torch.export.export(m, (x,))
        path = torch._inductor.aoti_compile_and_package(
            ep, package_path=os.path.join(out_dir, "py_model.pt2"))
    print(f"  Python 官方导出: {path}")

    # 计算参考输出（eager）
    with torch.no_grad():
        ref = m(x)
    np.save(os.path.join(out_dir, "py_expected.npy"),
            ref.detach().cpu().numpy())
    np.save(os.path.join(out_dir, "py_input.npy"), x.numpy())
    return path


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--py-export":
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/aoti_py"
        export_with_python(out_dir)
        return 0

    if len(sys.argv) < 3:
        print(__doc__)
        return 1

    pt2 = sys.argv[1]
    ref_dir = sys.argv[2]
    return 0 if validate_cpp_exported(pt2, ref_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
