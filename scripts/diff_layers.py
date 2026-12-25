#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐层对比 int4 模型和 fp32 模型，定位第一个分歧点。

两个模型拓扑应当完全一致（只有 MatMul -> MatMulNBits 的替换）。
本脚本把**所有中间张量**加为图输出，然后逐个比较。

这样能精确定位「从哪一层开始数值就不一样了」。

用法
----
    python3 scripts/diff_layers.py <int4.onnx> <fp32.onnx>
"""

import sys

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort


def collect_tensors(graph):
    """所有中间张量名（initializer 除外）。"""
    init_names = {i.name for i in graph.initializer}
    names = []
    seen = set()
    for n in graph.node:
        for o in n.output:
            if o and o not in init_names and o not in seen:
                seen.add(o)
                names.append(o)
    return names


def add_outputs(path, out_path, names):
    """把中间张量加为图输出。

    elem_type 必须正确（ORT 会校验），所以这里用 **ONNX 官方的
    shape inference** 推断所有中间张量的类型 —— 不手写规则。
    """
    m = onnx.load(path, load_external_data=False)
    g = m.graph

    # 用官方 shape inference 拿到每个张量的类型
    inferred = {}
    try:
        inferred_model = onnx.shape_inference.infer_shapes(
            m, strict_mode=False, data_prop=True)
        for vi in list(inferred_model.graph.value_info) + \
                list(inferred_model.graph.output) + \
                list(inferred_model.graph.input):
            tt = vi.type.tensor_type
            if tt.elem_type:
                inferred[vi.name] = tt.elem_type
    except Exception as e:
        print(f"  (shape inference 失败: {str(e)[:80]})")

    init_types = {i.name: i.data_type for i in g.initializer}
    for k, v in init_types.items():
        inferred.setdefault(k, v)

    def infer_type(nm):
        if nm in inferred:
            return inferred[nm]
        # 兜底：Shape / NonZero / Cast(int) 之类输出整型
        return onnx.TensorProto.FLOAT

    existing = {o.name for o in g.output}
    for nm in names:
        if nm in existing:
            continue
        vi = helper.make_tensor_value_info(nm, infer_type(nm), None)
        g.output.append(vi)
    onnx.save(m, out_path, save_as_external_data=False)
    return out_path


def main():
    int4_path, fp32_path = sys.argv[1], sys.argv[2]

    print("=" * 74)
    print("逐层对比：定位 int4 与 fp32 的第一个分歧点")
    print("=" * 74)

    gi = onnx.load(int4_path, load_external_data=False).graph
    gf = onnx.load(fp32_path, load_external_data=False).graph

    ni = collect_tensors(gi)
    nf = collect_tensors(gf)
    print(f"int4 中间张量 {len(ni)} 个, fp32 {len(nf)} 个")

    common = [x for x in ni if x in set(nf)]
    print(f"同名共有 {len(common)} 个")

    # 只在两个图里都存在的、且不是 MatMulNBits 输出的，比较才有意义
    m4_out = {n.output[0] for n in gi.node if n.op_type == "MatMulNBits"}
    common = [x for x in common if x not in m4_out]
    print(f"排除 MatMulNBits 输出后可比 {len(common)} 个")

    so = ort.SessionOptions()
    so.log_severity_level = 3

    # 一次加全部输出可能太多（151936 的大张量），分批
    ids = np.zeros((1, 7), dtype=np.int64)
    ids[0] = 1

    BATCH = 40
    first_diff = None
    total_cmp = 0
    n_diff = 0
    worst = 0.0
    worst_name = None

    for i in range(0, len(common), BATCH):
        batch = common[i:i + BATCH]
        p4 = int4_path.replace(".onnx", f"_cmp4_{i}.onnx")
        p3 = fp32_path.replace(".onnx", f"_cmp3_{i}.onnx")
        add_outputs(int4_path, p4, batch)
        add_outputs(fp32_path, p3, batch)

        s4 = ort.InferenceSession(p4, so, providers=["CPUExecutionProvider"])
        s3 = ort.InferenceSession(p3, so, providers=["CPUExecutionProvider"])

        # 输入
        inp4 = s4.get_inputs()[0].name
        inp3 = s3.get_inputs()[0].name

        o4 = {o.name for o in s4.get_outputs()}
        o3 = {o.name for o in s3.get_outputs()}
        names4 = [o.name for o in s4.get_outputs() if o.name in batch]
        names3 = [o.name for o in s3.get_outputs() if o.name in batch]

        r4 = s4.run(names4, {inp4: ids})
        r3 = s3.run(names3, {inp3: ids})

        for nm, a, b in zip(names4, r4, r3):
            if nm not in set(names3):
                continue
            total_cmp += 1
            if a.shape != b.shape:
                n_diff += 1
                if first_diff is None:
                    first_diff = (nm, f"形状不同 {a.shape} vs {b.shape}")
                continue
            d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
            scale = max(float(np.abs(b).max()), 1e-6)
            rel = d / scale
            if rel > 1e-3:
                n_diff += 1
                if first_diff is None:
                    first_diff = (nm, f"maxAbsDiff={d:.6g} rel={rel:.4%}")
            if rel > worst:
                worst = rel
                worst_name = nm

        # 清理临时文件
        import os
        os.remove(p4)
        os.remove(p3)

    print()
    print(f"比较了 {total_cmp} 个中间张量，其中 {n_diff} 个有显著差异 (>0.1%)")
    print(f"最大相对误差 {worst:.4%} @ {worst_name}")
    if first_diff:
        print(f"第一个分歧: {first_diff[0]}  ({first_diff[1]})")
    else:
        print("没有发现显著分歧 —— 说明中间层一致，问题在最后几步")

    # ---- 单独对比最后几个（logits 附近）-------------------------------
    print()
    print("对比图输出 logits:")
    so2 = ort.SessionOptions()
    so2.log_severity_level = 3
    s4 = ort.InferenceSession(int4_path, so2, providers=["CPUExecutionProvider"])
    s3 = ort.InferenceSession(fp32_path, so2, providers=["CPUExecutionProvider"])
    y4 = s4.run(None, {s4.get_inputs()[0].name: ids})
    y3 = s3.run(None, {s3.get_inputs()[0].name: ids})
    for a, b in zip(y4, y3):
        d = float(np.abs(a - b).max())
        print(f"  {a.shape}: maxAbsDiff={d:.6f}")


if __name__ == "__main__":
    main()
