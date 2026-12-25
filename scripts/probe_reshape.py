"""定位 Reshape_40 这类「元素数不匹配」的 Reshape：打印它的输入/输出形状与来源。"""
import onnx, collections
from onnx import shape_inference, numpy_helper

path = 'models/Qwen__Qwen2.5-0.5B-Instruct/export/onnx/qwen2_5_0_5b_fp32.onnx'
m = onnx.load(path, load_external_data=False)
m = shape_inference.infer_shapes(m, strict_mode=False)
g = m.graph

vi = {}
for v in list(g.value_info) + list(g.input) + list(g.output):
    vi[v.name] = v
consts = {}
prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n
    if n.op_type == 'Constant':
        for a in n.attribute:
            if a.name == 'value':
                consts[n.output[0]] = numpy_helper.to_array(a.t)

def sh(x):
    v = vi.get(x)
    if v is None or not v.type.tensor_type.HasField('shape'):
        return None
    r = []
    for d in v.type.tensor_type.shape.dim:
        r.append(d.dim_value if d.HasField('dim_value') else 'S')
    return r

def cval(x, depth=0):
    if depth > 6:
        return None
    if x in consts:
        return consts[x].flatten().tolist()
    p = prod.get(x)
    if p is None:
        return None
    if p.op_type == 'Concat':
        out = []
        for i in p.input:
            v = cval(i, depth + 1)
            if v is None:
                return 'DYN'
            out.extend(v)
        return out
    if p.op_type == 'Mul':
        a, b = cval(p.input[0], depth+1), cval(p.input[1], depth+1)
        return f'Mul({a},{b})'
    if p.op_type == 'Unsqueeze':
        return f'Unsqueeze({cval(p.input[0], depth+1)})'
    return p.op_type

cnt = collections.Counter()
for n in g.node:
    if n.op_type == 'Reshape':
        tgt = cval(n.input[1])
        src = sh(n.input[0])
        cnt[(str(src), str(tgt))] += 1

print("=== Reshape: src -> target ===")
for (s, t), c in cnt.most_common(30):
    print(f"  {c:3d}x  {s}  ->  {t}")
