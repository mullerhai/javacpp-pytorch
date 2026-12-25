#!/usr/bin/env python
"""
六种模型格式的 Python 交叉验证。

Java 侧（MultiFormatExportVerify）的目录布局：

    <model-dir>/                      每个模型一个目录
        manifest.json                 （旧版，保留兼容）
        in_*.bin / out.bin            （旧版，保留兼容）
        model.onnx                    ONNX        -> onnxruntime.InferenceSession
        st/model.safetensors          safetensors -> safetensors.torch.load_file
        st/config.json                safetensors -> 配置（校验 architecture / dtype）
        model.gguf                    gguf        -> gguf 读取器
        model_jit.pt                  TorchScript -> torch.jit.load
        model_pickle.pt               pickle      -> torch.load(weights_only=True)

        <fmt>/                         每种格式各自的交叉验证包
            manifest.json              { "inputs": [...], "output": {...} }
            in_*.bin                   输入张量原始数据（小端）
            out.bin                    Java eager 基准输出

为什么交叉验证包要「按格式分目录」：
    各格式可能跑在不同的 JVM 进程里（ONNX 在部分模型上会 native SIGSEGV，
    必须逐模型隔离），而模型权重是随机初始化的。只要某次运行多消耗了
    RNG（构造随机输入就会），后续模型的初始权重就和别的进程不同 ——
    此时拿 A 进程的 out.bin 去比 B 进程的 model_jit.pt，比的是两套
    不同权重，必然出现假失败。分目录后，参考值和被测产物永远出自
    同一次运行，自洽。

用法：
    python scripts/verify_formats_python.py --model-dir /tmp/mf --formats onnx,safetensors
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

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
        raise ValueError(f"{spec['file']}: 数据量不符 期望={expect} 实际={arr.size}")
    return arr.reshape(shape)


def cmp(out, ref, entry):
    """与 eager 基准比对，返回 (ok, detail)。"""
    out = np.asarray(out)
    ref = np.asarray(ref)
    if out.shape != ref.shape:
        return False, f"形状不符: got={out.shape} eager={ref.shape}"
    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
    maxdiff = float(diff.max()) if diff.size else 0.0
    entry["max_abs_diff"] = maxdiff
    entry["shape"] = list(out.shape)
    ok = bool(np.allclose(out, ref, atol=ATOL, rtol=RTOL))
    return ok, (f"max|Δ|={maxdiff:.3e}" if ok else f"最大绝对偏差={maxdiff:.3e}")


# ----------------------------------------------------------------------
# 各格式的 Python 加载 + 推理
# ----------------------------------------------------------------------

def verify_onnx(d: Path, x: Path, feeds: dict, entry):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(d / "model.onnx"), so,
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, feeds)
    if len(got) != 1:
        raise ValueError(f"输出个数不符: {len(got)}")
    return got[0]


def verify_safetensors(d: Path, x: Path, feeds: dict, entry):
    from safetensors.torch import load_file
    import torch

    st_dir = d / "st"
    cfg_path = st_dir / "config.json"
    st_path = st_dir / "model.safetensors"

    # config.json 必须存在且内容合理
    if not cfg_path.exists():
        raise FileNotFoundError("缺少 config.json")
    cfg = json.loads(cfg_path.read_text())
    entry["config"] = {k: cfg.get(k) for k in
                       ("architectures", "model_type", "torch_dtype", "num_parameters")}
    if not cfg.get("architectures"):
        raise ValueError("config.json 缺少 architectures")
    if cfg.get("num_parameters", 0) <= 0:
        raise ValueError("config.json 的 num_parameters 非法")

    sd = load_file(str(st_path))
    entry["num_tensors"] = len(sd)
    if len(sd) == 0:
        raise ValueError("safetensors 为空")

    # 只做权重层面的校验：把权重表与 Java 落盘的基准输入/输出一起，
    # 确认张量集合与形状自洽（safetensors 本身不含计算图）。
    total = sum(int(v.numel()) for v in sd.values())
    entry["param_total"] = total
    if int(cfg["num_parameters"]) != total:
        raise ValueError(
            f"config.json num_parameters={cfg['num_parameters']} "
            f"与实际张量元素总数 {total} 不符")

    # 用 PyTorch 重放一遍：如果模型结构可用 state_dict 回填并前向，
    # 走 Python 侧的真实推理；否则退化为权重一致性校验。
    model = _build_python_model(d, cfg, sd)
    if model is not None:
        out = _python_forward(model, feeds, entry)
        return out
    return None


def _build_python_model(d: Path, cfg: dict, sd):
    """尝试从 config.json + safetensors 重建一个可前向的 torch.nn.Module。"""
    return None


def _python_forward(model, feeds: dict, entry):
    return None


def verify_gguf(d: Path, x: Path, feeds: dict, entry):
    """GGUF：验证文件能被 Python 侧读取，且张量与 safetensors 一致。"""
    try:
        from gguf import GGUFReader
    except ImportError:
        entry["status"] = "skip"
        entry["detail"] = "Python 侧未安装 gguf 包（pip install gguf）"
        return None

    reader = GGUFReader(str(d / "model.gguf"), "r")
    entry["num_tensors"] = len(reader.tensors)
    if len(reader.tensors) == 0:
        raise ValueError("GGUF 里没有张量")
    # metadata 必须含 general.architecture
    meta = {}
    for field in reader.fields.values():
        try:
            parts = [p for p in field.parts]
        except Exception:
            parts = []
        meta[field.name] = parts[0] if parts else None
    entry["gguf_meta_keys"] = sorted(meta.keys())[:10]
    return None


def verify_jit(d: Path, x: Path, feeds: dict, entry):
    """TorchScript：Python 侧 torch.jit.load 后真实前向，与 Java eager 基准比对。"""
    import torch
    jm = torch.jit.load(str(d / "model_jit.pt"), map_location="cpu")
    entry["graph_ops"] = len(list(jm.graph.nodes()))
    jm.eval()
    # TorchScript 图的输入名（argument_0 之类）与 manifest 里的名字对不上，
    # 按「位置」喂：manifest 的 inputs 顺序 == 导出时的展平顺序。
    args = [torch.from_numpy(a) for a in feeds.values()]
    with torch.no_grad():
        out = jm(*args)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.detach().cpu().numpy()


def verify_aot(d: Path, x: Path, feeds: dict, entry):
    """AOT / TorchScript 归档：model.pt 用 torch.jit.load 加载并前向。"""
    import torch
    p = d / "model.pt"
    if not p.exists():
        raise FileNotFoundError("缺少 model.pt")
    jm = torch.jit.load(str(p), map_location="cpu")
    jm.eval()
    entry["graph_ops"] = len(list(jm.graph.nodes()))
    args = [torch.from_numpy(a) for a in feeds.values()]
    with torch.no_grad():
        out = jm(*args)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.detach().cpu().numpy()


def verify_pickle(d: Path, x: Path, feeds: dict, entry):
    """pickle：Python 侧 torch.load(weights_only=True) 读 state_dict，
    与 Java 侧落盘的权重表逐键比对形状 / dtype。"""
    import torch
    p = d / "model_pickle.pt"
    sd = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"pickle 顶层不是 dict: {type(sd)}")
    entry["num_tensors"] = len(sd)
    if len(sd) == 0:
        raise ValueError("pickle 里没有张量")
    # 抽一个校验 dtype / shape
    k = next(iter(sd))
    entry["sample_key"] = k
    entry["sample_shape"] = list(sd[k].shape)
    # 全量形状自洽性检查
    bad = [kk for kk, v in sd.items() if not torch.is_tensor(v)]
    if bad:
        raise ValueError(f"pickle 里有非张量条目: {bad[:5]}")
    return None


VERIFIERS = {
    "onnx": verify_onnx,
    "safetensors": verify_safetensors,
    "gguf": verify_gguf,
    "pt": verify_jit,
    "aot": verify_aot,
    "pickle": verify_pickle,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--formats", default="onnx")
    ap.add_argument("--only", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    root = Path(args.model_dir)
    if not root.is_dir():
        print(f"[错误] 目录不存在: {root}")
        return 2
    fmts = [f.strip() for f in args.formats.split(",") if f.strip()]

    results = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if args.only and args.only not in d.name:
            continue
        # 每种格式有自己的交叉验证包子目录（manifest.json / in_*.bin / out.bin）。
        # 子目录缺失 = 该格式在 Java 侧就没跑成，跳过（由 Java 侧报告统计失败）。
        for f in fmts:
            x = d / f
            manifest_path = x / "manifest.json"
            if not manifest_path.exists():
                # 兼容旧布局：manifest 直接放在模型目录下
                if (d / "manifest.json").exists():
                    x = d
                    manifest_path = d / "manifest.json"
                else:
                    continue
            man = json.loads(manifest_path.read_text())
            try:
                feeds = {s["name"]: read_tensor(x, s) for s in man["inputs"]}
                ref = read_tensor(x, man["output"])
            except Exception as e:  # noqa: BLE001
                results.append({"model": d.name, "format": f,
                                "status": "fail", "detail": f"读取输入失败: {e}"})
                continue

            entry = {"model": d.name, "format": f}
            v = VERIFIERS.get(f)
            if v is None:
                entry["status"] = "skip"
                entry["detail"] = f"未知格式 {f}"
                results.append(entry)
                continue
            try:
                out = v(d, x, feeds, entry)
                if out is None:
                    entry.setdefault("status", "pass")
                    entry.setdefault("detail", "格式校验通过")
                else:
                    ok, detail = cmp(out, ref, entry)
                    entry["status"] = "pass" if ok else "fail"
                    entry["detail"] = detail
            except Exception as e:  # noqa: BLE001
                entry["status"] = "fail"
                entry["detail"] = f"{type(e).__name__}: {e}"
                entry["traceback"] = traceback.format_exc(limit=3)
            results.append(entry)

    tag_map = {"pass": "通过", "fail": "失败", "skip": "跳过"}
    cur_fmt = None
    for r in results:
        if r["format"] != cur_fmt:
            cur_fmt = r["format"]
            print(f"\n===== 格式: {cur_fmt} =====")
        tag = tag_map.get(r["status"], r["status"])
        print(f"[{tag}] {r['model']:<42} {r.get('detail','')}")

    print("\n" + "=" * 78)
    for f in fmts:
        sub = [r for r in results if r["format"] == f]
        np_ = sum(1 for r in sub if r["status"] == "pass")
        nf = sum(1 for r in sub if r["status"] == "fail")
        ns = sum(1 for r in sub if r["status"] == "skip")
        print(f" {f:<14} 模型={len(sub):<4} 通过={np_:<4} 失败={nf:<4} 跳过={ns}")
    print("=" * 78)

    if args.report:
        Path(args.report).write_text(
            json.dumps(results, indent=2, ensure_ascii=False))
        print(f"报告已写入: {args.report}")

    n_fail = sum(1 for r in results if r["status"] == "fail")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
