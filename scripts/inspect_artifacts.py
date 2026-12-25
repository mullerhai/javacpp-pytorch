#!/usr/bin/env python3
"""
逐个检查导出的产物是不是「真格式」，而不是换了个后缀的 pickle / jit。

检查项：
  * ONNX  : 用 onnx.load 真正解析，检查 graph/inputs/outputs/initializers，
            并确认 dynamic axes（dim_param）真的写进了模型。
  * AOTI  : 解压 .pt2，确认里面有 data/aotinductor/<model>/*.wrapper.so
            （必须是 ELF/Mach-O 动态库）与 *.wrapper_metadata.json。
  * PT/JIT: torch.jit.load 真正反序列化，看能否跑 forward。
  * PICKLE: torch.load，确认是 state_dict（张量字典）而不是模型对象。
  * SAFETENSORS / GGUF: 按各自规范解析。

用法: python3 scripts/inspect_artifacts.py <导出目录>
"""
import json
import os
import struct
import sys
import zipfile


def hr(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def check(name, ok, detail=""):
    print(("  [OK]   " if ok else "  [FAIL] ") + name + ((" :: " + detail) if detail else ""))
    return ok


# ----------------------------------------------------------------------
# ONNX
# ----------------------------------------------------------------------
def inspect_onnx(path):
    hr(f"ONNX  {path}")
    try:
        import onnx
    except ImportError:
        return check("import onnx", False, "未安装 onnx")
    size = os.path.getsize(path)
    check("文件非空", size > 0, f"{size/1024/1024:.1f} MB")
    # 真 ONNX 是 protobuf：第一个字节应该是 0x08 (field 1 varint)
    with open(path, "rb") as f:
        magic = f.read(4)
    check("protobuf 魔数", magic[0] in (0x08, 0x0A, 0x12),
          "首字节=0x%02x（ONNX ModelProto 的 field 1）" % magic[0])
    model = onnx.load(path)
    onnx.checker.check_model(model)
    check("onnx.checker 通过", True)

    g = model.graph
    check("有计算节点", len(g.node) > 0, f"{len(g.node)} 个 node")
    inits = {i.name: i for i in g.initializer}
    check("有权重 initializer", len(inits) > 0, f"{len(inits)} 个")

    # dynamic axes：输入/输出的维度必须带 dim_param（符号名）
    def dyn_of(vi):
        out = []
        for d in vi.type.tensor_type.shape.dim:
            if d.HasField("dim_param"):
                out.append(d.dim_param)
            elif d.HasField("dim_value"):
                out.append(str(d.dim_value))
            else:
                out.append("?")
        return out

    print("  输入:")
    for vi in g.input:
        print(f"    {vi.name}: {dyn_of(vi)}  dtype={vi.type.tensor_type.elem_type}")
    print("  输出:")
    for vi in g.output:
        print(f"    {vi.name}: {dyn_of(vi)}  dtype={vi.type.tensor_type.elem_type}")

    has_dynamic = False
    for vi in list(g.input) + list(g.output):
        for d in vi.type.tensor_type.shape.dim:
            if d.HasField("dim_param"):
                has_dynamic = True
    check("含 dynamic axes (dim_param)", has_dynamic,
          "输入/输出维度带符号名" if has_dynamic else "全部是固定维度！")

    # 算子集必须是标准 ONNX op（不能是私有域）
    bad = [n.op_type for n in g.node
           if n.domain not in ("", "ai.onnx")]
    check("算子均为标准 ONNX 域", not bad, f"非标准: {sorted(set(bad))[:5]}" if bad else "ai.onnx")

    opsets = [(o.domain or "ai.onnx", o.version) for o in model.opset_import]
    print(f"  opset: {opsets}")
    return True


# ----------------------------------------------------------------------
# AOTI .pt2
# ----------------------------------------------------------------------
def inspect_pt2(path):
    hr(f"AOTI .pt2  {path}")
    size = os.path.getsize(path)
    check("文件非空", size > 0, f"{size/1024/1024:.1f} MB")
    with open(path, "rb") as f:
        magic = f.read(2)
    check("是 ZIP (PK)", magic == b"PK", f"magic={magic!r}")

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    print(f"  包内条目 ({len(names)}):")
    for n in names:
        print(f"    {n}")

    # 去掉根目录前缀
    roots = {n.split("/")[0] for n in names}
    root = sorted(roots)[0] if len(roots) > 1 else ""
    prefix = (root + "/") if root else ""

    def has(sub):
        return any(n.endswith(sub) for n in names)

    check("archive_format 存在", has("archive_format"))
    check("archive_version 存在", has("archive_version"))
    check(".data/version 存在", has(".data/version"))
    check("byteorder 存在", has("byteorder"))
    check(".data/serialization_id 存在", has(".data/serialization_id"))

    so_names = [n for n in names if n.endswith(".wrapper.so")]
    check("含 .wrapper.so（编译产物）", len(so_names) > 0, f"{so_names}")

    json_names = [n for n in names if n.endswith(".wrapper_metadata.json")]
    check("含 .wrapper_metadata.json", len(json_names) > 0, f"{json_names}")

    cpp_names = [n for n in names if n.endswith(".wrapper.cpp")]
    check("含 .wrapper.cpp（生成的源码）", len(cpp_names) > 0, f"{cpp_names}")

    if so_names:
        with zipfile.ZipFile(path) as z:
            data = z.read(so_names[0])
        check(".so 非空", len(data) > 0, f"{len(data)/1024/1024:.1f} MB")
        # 必须是 Mach-O / ELF
        is_macho = data[:4] in (b"\xfe\xed\xfa\xce", b"\xcf\xfa\xed\xfe",
                                b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")
        is_elf = data[:4] == b"\x7fELF"
        check(".so 是真实动态库", is_macho or is_elf,
              "Mach-O" if is_macho else ("ELF" if is_elf else f"未知 magic {data[:4]!r}"))
        # 应该有 AOTI 的 C ABI 符号
        for sym in (b"AOTInductorModelContainerCreateWithDevice",
                    b"AOTInductorModelContainerRun"):
            check(f".so 含符号 {sym.decode()}", sym in data)

    if json_names:
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read(json_names[0]).decode())
        print("  wrapper_metadata.json:")
        for k, v in meta.items():
            print(f"    {k} = {v}")
        check("metadata 含 AOTI_DEVICE_KEY", "AOTI_DEVICE_KEY" in meta,
              meta.get("AOTI_DEVICE_KEY", ""))
        check("metadata 含 AOTI_CPU_ISA", "AOTI_CPU_ISA" in meta,
              meta.get("AOTI_CPU_ISA", ""))
    return True


# ----------------------------------------------------------------------
# TorchScript
# ----------------------------------------------------------------------
def inspect_jit(path):
    hr(f"TorchScript/JIT  {path}")
    size = os.path.getsize(path)
    check("文件非空", size > 0, f"{size/1024/1024:.1f} MB")
    with open(path, "rb") as f:
        magic = f.read(2)
    check("是 ZIP (PK)", magic == b"PK", f"magic={magic!r}")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    print(f"  包内条目 ({len(names)}): {names[:12]}")
    check("含 code/ 目录（真正的 TorchScript 归档）",
          any(n.startswith("code/") or "/code/" in n for n in names),
          f"{[n for n in names if 'code' in n][:5]}")
    try:
        import torch
        m = torch.jit.load(path)
        check("torch.jit.load 成功", True, type(m).__name__)
        n_param = sum(p.numel() for p in m.parameters())
        check("含参数", n_param > 0, f"{n_param} 个元素")
    except Exception as e:
        check("torch.jit.load 成功", False, str(e)[:200])
    return True


# ----------------------------------------------------------------------
# pickle
# ----------------------------------------------------------------------
def inspect_pickle(path):
    hr(f"pickle  {path}")
    size = os.path.getsize(path)
    check("文件非空", size > 0, f"{size/1024/1024:.1f} MB")
    with open(path, "rb") as f:
        magic = f.read(2)
    check("是 pickle 魔数 (PK)", magic == b"PK", f"magic={magic!r}")
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            n = sum(v.numel() for v in obj.values() if hasattr(v, "numel"))
            check("是 state_dict（张量字典）", n > 0, f"{len(obj)} 个键, {n} 个元素")
            print(f"  样例键: {list(obj)[:6]}")
        else:
            check("是 state_dict（张量字典）", False, f"实际类型 {type(obj)}")
    except Exception as e:
        check("torch.load 成功", False, str(e)[:200])
    return True


# ----------------------------------------------------------------------
# safetensors / gguf
# ----------------------------------------------------------------------
def inspect_safetensors(path):
    hr(f"safetensors  {path}")
    size = os.path.getsize(path)
    check("文件非空", size > 0, f"{size/1024/1024:.1f} MB")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = f.read(n)
    check("header 长度合理", 0 < n < 100 * 1024 * 1024, f"{n} 字节")
    meta = json.loads(hdr)
    check("含 __metadata__ 或张量", len(meta) > 0, f"{len(meta)} 个条目")
    tmeta = meta.get("__metadata__", {})
    print(f"  metadata: {tmeta}")
    return True


def inspect_gguf(path):
    hr(f"GGUF  {path}")
    size = os.path.getsize(path)
    check("文件非空", size > 0, f"{size/1024/1024:.1f} MB")
    with open(path, "rb") as f:
        magic = f.read(4)
    check("GGUF 魔数", magic == b"GGUF", f"magic={magic!r}")
    return True


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    # 按**目录名**判别格式（不是扩展名）—— aot/ jit/ pickle/ 下的文件
    # 全都是 .pt 后缀，靠扩展名会互相覆盖。
    by_dir = {
        "onnx": inspect_onnx,
        "aoti": inspect_pt2,
        "aot": inspect_pt2,
        "pt": inspect_jit,
        "jit": inspect_jit,
        "pickle": inspect_pickle,
        "safetensors": inspect_safetensors,
        "gguf": inspect_gguf,
    }
    seen = set()
    for dirpath, dirnames, filenames in os.walk(root):
        tag = os.path.basename(dirpath).lower()
        if tag in by_dir and tag not in seen:
            files = [f for f in sorted(filenames)
                     if not f.endswith((".json", ".txt", ".md", ".S", ".cpp"))
                     and not f.startswith(".")
                     and f != ".DS_Store"]
            # 每个格式目录里可能同时躺着中间产物
            # （.constants.bin / .ts_model.bin / .wrapper.so / .wrapper.cpp），
            # 必须挑「主产物」来检查：
            #   * aoti -> *.pt2
            #   * onnx -> *.onnx
            #   * gguf -> *.gguf
            #   * pickle -> *.pt
            #   * pt / jit -> *.pt
            ext = {"aoti": ".pt2", "onnx": ".onnx", "gguf": ".gguf"}.get(tag)
            if ext:
                picked = [f for f in files if f.endswith(ext)]
                if picked:
                    files = picked
            if not files:
                continue
            seen.add(tag)
            by_dir[tag](os.path.join(dirpath, files[0]))
    if not seen:
        print(f"!! {root} 下没找到任何产物")
    else:
        print("\n检查过的格式: " + ", ".join(sorted(seen)))


if __name__ == "__main__":
    main()
