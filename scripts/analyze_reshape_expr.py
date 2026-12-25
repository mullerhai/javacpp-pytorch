#!/usr/bin/env python3
"""分析导出的 ONNX 图：把每个 Reshape 的 shape 表达式在符号 seq 下求值，
对比 trace 时（seq=7）应得的 numel，找出被错误动态化的维度。

用法: python3 scripts/analyze_reshape_expr.py <model.onnx> [trace_seq]
"""
import sys
import onnx
import numpy as np

path = sys.argv[1]
TRACE = int(sys.argv[2]) if len(sys.argv) > 2 else 7

m = onnx.load(path, load_external_data=False)
g = m.graph

consts = {}
for init in g.initializer:
    if init.data_location == onnx.TensorProto.EXTERNAL:
        continue
    if init.data_type == onnx.TensorProto.INT64:
        consts[init.name] = np.frombuffer(init.raw_data, dtype=np.int64).copy()
    elif init.data_type == onnx.TensorProto.INT32:
        consts[init.name] = np.frombuffer(init.raw_data, dtype=np.int32).copy()

# 收集 Constant 节点
const_nodes = {}
for n in g.node:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value":
                t = a.t
                if t.data_type == onnx.TensorProto.INT64:
                    const_nodes[n.output[0]] = np.frombuffer(
                        t.raw_data, dtype=np.int64).copy()
                elif t.data_type == onnx.TensorProto.INT32:
                    const_nodes[n.output[0]] = np.frombuffer(
                        t.raw_data, dtype=np.int32).copy()

producer = {}
for n in g.node:
    for o in n.output:
        producer[o] = n


def cval(name):
    if name in consts:
        return consts[name]
    if name in const_nodes:
        return const_nodes[name]
    return None


def eval_expr(name, seq, depth=0):
    """返回 shape 向量（numpy int64），其中 seq 维用符号 seq 展开。"""
    if depth > 40:
        return None
    v = cval(name)
    if v is not None:
        return v
    p = producer.get(name)
    if p is None:
        return None
    op = p.op_type
    if op == "Shape":
        # Shape(input_ids) -> [batch, seq]
        if p.input[0] == "input_ids":
            return np.array([1, seq], dtype=np.int64)
        return None
    if op == "Gather":
        data = eval_expr(p.input[0], seq, depth + 1)
        idx = cval(p.input[1])
        if data is None or idx is None:
            return None
        i = int(idx[0])
        return np.array([data[i]], dtype=np.int64)
    if op == "Unsqueeze":
        data = eval_expr(p.input[0], seq, depth + 1)
        if data is None:
            return None
        return data.reshape(-1)
    if op == "Mul":
        a = eval_expr(p.input[0], seq, depth + 1)
        b = eval_expr(p.input[1], seq, depth + 1)
        if a is None or b is None:
            return None
        return (a * b)
    if op == "Add":
        a = eval_expr(p.input[0], seq, depth + 1)
        b = eval_expr(p.input[1], seq, depth + 1)
        if a is None or b is None:
            return None
        return (a + b)
    if op == "Concat":
        parts = []
        for i in p.input:
            q = eval_expr(i, seq, depth + 1)
            if q is None:
                return None
            parts.append(q.reshape(-1))
        return np.concatenate(parts)
    return None


def trace_numel(out_name, seq, depth=0, memo=None):
    """回溯 producer 计算输出 numel（用各算子的形状规则）。"""
    if memo is None:
        memo = {}
    if out_name in memo:
        return memo[out_name]
    memo[out_name] = None
    p = producer.get(out_name)
    if p is None:
        return None
    op = p.op_type
    r = None
    if op == "Reshape":
        shp = eval_expr(p.input[1], seq)
        if shp is not None:
            r = int(np.prod(shp))
    elif op in ("MatMul", "Gemm"):
        a = trace_numel(p.input[0], seq, depth + 1, memo)
        b = trace_numel(p.input[1], seq, depth + 1, memo)
        if a is not None and b is not None:
            # 粗略：MatMul(a[M,K], b[K,N]) -> M*N
            sa = shape_of(p.input[0], seq, memo)
            sb = shape_of(p.input[1], seq, memo)
            if sa is not None and sb is not None:
                if len(sa) == 2 and len(sb) == 2:
                    r = sa[0] * sb[1]
                elif len(sa) == 3 and len(sb) == 3:
                    r = sa[0] * sa[1] * sb[2]
    elif op == "Transpose":
        sa = shape_of(p.input[0], seq, memo)
        if sa is not None:
            r = int(np.prod(sa))
    elif op == "Concat":
        tot = 0
        ok = True
        for i in p.input:
            s = shape_of(i, seq, memo)
            if s is None:
                ok = False
                break
            tot += int(np.prod(s))
        if ok:
            r = tot
    elif op in ("Softmax", "Relu", "Sigmoid", "Tanh", "Erf", "Cast",
                "Identity", "LayerNormalization", "Sqrt", "Neg", "Abs",
                "Mul", "Add", "Sub", "Div", "Pow", "Exp", "Log", "Clip",
                "Where", "Equal", "Not", "And", "Or"):
        sa = shape_of(p.input[0], seq, memo)
        if sa is not None:
            r = int(np.prod(sa))
    if r is not None:
        memo[out_name] = r
    return r


def shape_of(name, seq, memo=None, depth=0):
    """尽力算出某 value 的形状（只覆盖常见算子）。"""
    if memo is None:
        memo = {}
    if name in memo:
        return memo[name]
    if depth > 30:
        return None
    memo[name] = None
    v = cval(name)
    if v is not None:
        memo[name] = v.reshape(-1)
        return memo[name]
    p = producer.get(name)
    if p is None:
        return None
    op = p.op_type
    s = None
    if op == "Shape":
        if p.input[0] == "input_ids":
            s = np.array([1, seq], dtype=np.int64)
    elif op == "Reshape":
        shp = eval_expr(p.input[1], seq)
        if shp is not None:
            s = shp
    elif op == "Transpose":
        sa = shape_of(p.input[0], seq, memo, depth + 1)
        if sa is not None:
            perm = None
            for a in p.attribute:
                if a.name == "perm":
                    perm = list(a.ints)
            s = sa[perm] if perm else sa[::-1]
    elif op == "Concat":
        parts = []
        for i in p.input:
            q = shape_of(i, seq, memo, depth + 1)
            if q is None:
                break
            parts.append(q.reshape(-1))
        if parts:
            s = np.concatenate(parts)
    elif op in ("MatMul", "Gemm"):
        sa = shape_of(p.input[0], seq, memo, depth + 1)
        sb = shape_of(p.input[1], seq, memo, depth + 1)
        if sa is not None and sb is not None:
            if len(sa) == 2 and len(sb) == 2:
                s = np.array([sa[0], sb[1]], dtype=np.int64)
            elif len(sa) == 3 and len(sb) == 3:
                s = np.array([sa[0], sa[1], sb[2]], dtype=np.int64)
            elif len(sa) == 2 and len(sb) == 1:
                s = np.array([sa[0], sb[0]], dtype=np.int64)
            elif len(sa) == 1 and len(sb) == 2:
                s = np.array([sb[0], sb[1]], dtype=np.int64)
    elif op == "Gemm":
        sa = shape_of(p.input[0], seq, memo, depth + 1)
        sb = shape_of(p.input[1], seq, memo, depth + 1)
        if sa is not None and sb is not None and len(sa) == 2 and len(sb) == 2:
            s = np.array([sa[0], sb[1]], dtype=np.int64)
    elif op in ("Softmax", "Relu", "Sigmoid", "Tanh", "Erf", "Cast",
                "Identity", "LayerNormalization", "Sqrt", "Neg", "Abs",
                "Sub", "Div", "Pow", "Exp", "Log", "Clip", "Where"):
        s = shape_of(p.input[0], seq, memo, depth + 1)
    elif op in ("Mul", "Add"):
        sa = shape_of(p.input[0], seq, memo, depth + 1)
        sb = shape_of(p.input[1], seq, memo, depth + 1)
        if sa is not None and sb is not None:
            n = max(len(sa), len(sb))
            pa = np.ones(n, dtype=np.int64)
            pb = np.ones(n, dtype=np.int64)
            pa[-len(sa):] = sa
            pb[-len(sb):] = sb
            out = []
            for x, y in zip(pa, pb):
                if x == 1 or y == 1 or x == y:
                    out.append(max(x, y))
                else:
                    out.append(-1)  # 广播冲突
            s = np.array(out, dtype=np.int64)
    elif op == "Expand":
        s = eval_expr(p.input[1], seq)
        if s is None:
            sa = shape_of(p.input[0], seq, memo, depth + 1)
            if sa is not None:
                s = sa
    elif op == "Unsqueeze":
        q = shape_of(p.input[0], seq, memo, depth + 1)
        if q is not None:
            s = q.reshape(-1)
    elif op == "Gather":
        data = shape_of(p.input[0], seq, memo, depth + 1)
        idx = cval(p.input[1])
        if data is not None and idx is not None:
            i = int(idx[0])
            if i < len(data):
                s = np.array([data[i]], dtype=np.int64)
    elif op == "Range":
        s = None
    if s is not None:
        memo[name] = s
    return s


bad = []
total = 0
for n in g.node:
    if n.op_type != "Reshape":
        continue
    total += 1
    in_shape = shape_of(n.input[0], TRACE)
    tgt = eval_expr(n.input[1], TRACE)
    if in_shape is None or tgt is None:
        continue
    want = int(np.prod(in_shape))
    got = int(np.prod(tgt))
    if want != got:
        bad.append((n.name, list(in_shape), list(tgt), want, got))

print(f"Reshape 总数: {total}, trace seq={TRACE} 下 numel 不匹配: {len(bad)}")
for name, ish, tsh, want, got in bad[:25]:
    print(f"  {name}: in={ish} -> target={tsh}  want={want} got={got}")

print()
print("=== 变长测试 (seq=3/5/7/13/31/64) 下的 numel 一致性 ===")
for S in (3, 5, 7, 13, 31, 64):
    bad2 = 0
    first = None
    for n in g.node:
        if n.op_type != "Reshape":
            continue
        in_shape = shape_of(n.input[0], S)
        tgt = eval_expr(n.input[1], S)
        if in_shape is None or tgt is None:
            continue
        if int(np.prod(in_shape)) != int(np.prod(tgt)):
            bad2 += 1
            if first is None:
                first = (n.name, list(in_shape), list(tgt))
    print(f"  seq={S}: 不匹配 {bad2} 个" + (f"  首个={first}" if first else ""))
