#!/usr/bin/env python3
"""校验 Java 导出的 .pt2 包能否被 Python 官方 AOTI 加载器读取并推理。

用法:
    python3 pytorch/scripts/verify_java_pt2_with_python.py <pt2 目录> [--device cpu|mps|cuda]

对目录下每个 *.pt2:
  1. 用 torch.export.pt2_archive.PT2ArchiveReader 读取归档；
  2. 校验归档头元数据（pt2 / 0 / 6 / little / 40 位 id）；
  3. 读 wrapper_metadata.json，校验 AOTI_DEVICE_KEY 等设备字段；
  4. 用 torch._inductor.package.load_package 官方加载器加载；
  5. 用符合输入形状的真实输入跑一次推理，确认能真正执行。

注意：PyTorch 2.15 里官方入口是
    torch._inductor.package.package.load_pt2 / load_package
（旧版的 torch._inductor.aoti_load_package 与
 torch.export.pt2_archive.load_pt2 在 2.15 已移除）。
"""
import argparse
import glob
import json
import os
import sys

import torch


def read_archive_entries(path):
    """用官方 PT2ArchiveReader 列出归档里的全部条目。"""
    from torch.export.pt2_archive import PT2ArchiveReader

    with PT2ArchiveReader(path) as r:
        return sorted(r.get_file_names())


def read_archive_text(path, name):
    from torch.export.pt2_archive import PT2ArchiveReader

    with PT2ArchiveReader(path) as r:
        try:
            return r.read_string(name)
        except Exception:
            return None


def archive_root(path):
    """归档根目录名 = 文件名去掉 .pt2（与 PyTorchFileWriter 一致）。

    注意：官方 PT2ArchiveReader 返回的条目名**不带** root 前缀
    （读出来是 'archive_format' 而不是 '<root>/archive_format'），
    所以下面所有读取都用不带前缀的相对名。
    """
    return os.path.splitext(os.path.basename(path))[0]


def find_model_dir(entries, root, model_name):
    """在条目里找到 data/aotinductor/<model>/ 前缀。

    注意：官方 PT2ArchiveReader 的条目名不带 root 前缀，
    所以这里匹配 'data/aotinductor/<model>/'。
    """
    prefix = f"data/aotinductor/{model_name}/"
    for e in entries:
        if e.startswith(prefix):
            return prefix
    return None


def read_archive_bytes(path, name):
    from torch.export.pt2_archive import PT2ArchiveReader

    with PT2ArchiveReader(path) as r:
        return r.read_bytes(name)


# AOTI 的 dtype 编码（与 torch/csrc/inductor/aoti_torch/utils.h 一致）。
AOTI_DTYPE = {
    0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "int32", 5: "int64",
    6: "float16", 7: "float32", 8: "float64", 9: "complex32",
    10: "complex64", 11: "complex128", 12: "bool", 13: "qint8", 14: "quint8",
    15: "qint32", 16: "bfloat16", 17: "qint16", 18: "quint16",
    19: "quint4x2", 20: "quint2x4", 21: "uint16", 22: "uint32", 23: "uint64",
}


def parse_inputs_from_cpp(cpp_text):
    """从生成的 wrapper.cpp 里解析输入的形状 / dtype。

    生成器写出的表形如：
        static const int64_t aoti_in_sizes_0[] = {8LL};
        static const AotiInputInfo aoti_inputs[] = {
          {"arg1", 1, aoti_in_sizes_0, aoti_in_strides_0, 4},
        };
    这样 Python 侧能构造**形状完全正确**的输入，而不是猜。
    """
    import re

    sizes = {}
    for m in re.finditer(
            r"aoti_in_sizes_(\d+)\[\]\s*=\s*\{([^}]*)\}", cpp_text):
        idx = int(m.group(1))
        vals = [int(v.strip().rstrip("Ll")) for v in m.group(2).split(",") if v.strip()]
        sizes[idx] = vals

    inputs = []
    for m in re.finditer(
            r'\{"(\w+)",\s*(\d+),\s*aoti_in_sizes_(\d+),\s*aoti_in_strides_\d+,\s*(\d+)\}',
            cpp_text):
        name, ndim, sidx, dtype = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        shape = sizes.get(sidx, [])
        inputs.append({"name": name, "ndim": ndim, "shape": shape,
                       "dtype": AOTI_DTYPE.get(dtype, str(dtype))})
    return inputs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="/tmp/aoti_recommend_pt2")
    ap.add_argument("--device", default="auto",
                    help="目标设备（cpu / mps / cuda / auto）——auto 时按包里的 "
                         "AOTI_DEVICE_KEY 来")
    args = ap.parse_args()

    d = args.dir
    files = sorted(glob.glob(os.path.join(d, "*.pt2")))
    if not files:
        print(f"[FAIL] {d} 下没有 .pt2 文件")
        return 1

    device = args.device
    if device == "auto":
        pass  # 每个包按自己的 AOTI_DEVICE_KEY 来
    else:
        if device == "mps" and not torch.backends.mps.is_available():
            print(f"[SKIP] 本机无 MPS 后端")
            return 0
        if device == "cuda" and not torch.cuda.is_available():
            print(f"[SKIP] 本机无 CUDA 后端")
            return 0

    failures = 0
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n=== {name} ===")
        try:
            # ---- 1. 官方归档读取 ----
            entries = read_archive_entries(path)
            root = archive_root(path)
            print(f"  归档读取 OK, {len(entries)} 个条目")

            # ---- 2. 元数据一致性 ----
            fmt = read_archive_text(path, "archive_format")
            ver = read_archive_text(path, "archive_version")
            endian = read_archive_text(path, "byteorder")
            data_ver = read_archive_text(path, ".data/version")
            sid = read_archive_text(path, ".data/serialization_id")
            assert fmt == "pt2", f"archive_format={fmt!r}"
            assert str(ver) == "0", f"archive_version={ver!r}"
            assert str(data_ver).strip() == "6", f".data/version={data_ver!r}"
            assert endian == "little", f"byteorder={endian!r}"
            assert len(str(sid)) == 40, f"serialization_id={sid!r}"
            print("  归档头元数据一致 (pt2 / 0 / 6 / little / 40 位 id)")

            # ---- 3. 包结构 + 设备元数据 ----
            model_prefix = find_model_dir(entries, root, name)
            assert model_prefix is not None, "找不到 data/aotinductor/<model>/ 前缀"
            required = [
                "archive_format",
                "archive_version",
                ".data/version",
                "byteorder",
                ".data/serialization_id",
                f"{model_prefix}{name}.wrapper.so",
                f"{model_prefix}{name}.wrapper.cpp",
                f"{model_prefix}{name}.wrapper_metadata.json",
            ]
            missing = [r for r in required if r not in entries]
            assert not missing, f"缺少条目: {missing}"
            print(f"  包结构完整（{len(required)} 项必需条目齐全）")

            meta_raw = read_archive_text(path, f"{model_prefix}{name}.wrapper_metadata.json")
            meta = json.loads(meta_raw)
            print(f"  wrapper_metadata: {meta}")
            assert "AOTI_DEVICE_KEY" in meta, "缺 AOTI_DEVICE_KEY"
            assert "AOTI_CPU_ISA" in meta, "缺 AOTI_CPU_ISA"
            pkg_device = meta["AOTI_DEVICE_KEY"]
            print(f"  AOTI_DEVICE_KEY = {pkg_device}")

            # ---- 3.5 设备一致性 ----
            # 包里的 AOTI_DEVICE_KEY 必须与本次验证的设备一致；
            # 用 --device auto 时以包里的为准。
            expect_device = pkg_device if device == "auto" else device
            assert pkg_device == expect_device, \
                f"包的 AOTI_DEVICE_KEY={pkg_device} 与期望 {expect_device} 不符"

            # ---- 4. 官方加载器 + 推理 ----
            from torch._inductor.package.package import load_package

            runner = load_package(path, name)
            print("  load_package OK")

            # ---- 5. 构造形状正确的输入并跑一次推理 ----
            cpp_text = read_archive_text(path, f"{model_prefix}{name}.wrapper.cpp")
            assert cpp_text, "读不到 wrapper.cpp"
            specs = parse_inputs_from_cpp(cpp_text)
            assert specs, "无法从 wrapper.cpp 解析输入信息"
            print(f"  输入信息: {[(s['name'], s['shape'], s['dtype']) for s in specs]}")

            inputs = []
            for s in specs:
                dtype = getattr(torch, s["dtype"], torch.int64)
                shape = tuple(s["shape"])
                if dtype in (torch.int8, torch.int16, torch.int32, torch.int64,
                             torch.uint8, torch.bool):
                    # 索引类输入：取值域压到 [0, 10) 以免越界
                    t = torch.randint(0, 10, shape, dtype=dtype, device=expect_device)
                else:
                    t = torch.randn(shape, dtype=dtype, device=expect_device)
                inputs.append(t)

            with torch.no_grad():
                out = runner(*inputs)
            outs = out if isinstance(out, (list, tuple)) else [out]
            shapes = [tuple(o.shape) for o in outs]
            print(f"  推理 OK, 输出形状={shapes}")

            # ---- 6. 输出设备 ----
            for o in outs:
                assert o.device.type == expect_device, \
                    f"输出设备 {o.device} 与期望 {expect_device} 不符"
            print(f"  输出设备 == {expect_device}")

        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] {type(e).__name__}: {e}")
            failures += 1

    print(f"\n共 {len(files)} 个包，失败 {failures} 个")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
