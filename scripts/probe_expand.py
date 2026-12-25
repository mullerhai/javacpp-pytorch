import onnx, numpy as np, collections
from onnx import numpy_helper

path = 'models/Qwen__Qwen2.5-0.5B-Instruct/export/onnx/qwen2_5_0_5b_fp32.onnx'
m = onnx.load(path, load_external_data=False)
g = m.graph
init = {i.name: i for i in g.initializer}
consts = {}
for n in g.node:
    if n.op_type == 'Constant':
        for a in n.attribute:
            if a.name == 'value':
                consts[n.output[0]] = numpy_helper.to_array(a.t)

prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n

def describe(x):
    if x in consts:
        return 'Const' + str(consts[x].flatten().tolist())
    if x in init:
        return 'Init' + str(list(init[x].dims))
    return 'graph:' + x

target = None
for n in g.node:
    if n.op_type == 'Reshape' and n.name == 'Reshape_237':
        target = n
if target is None:
    # 找第一个 Reshape，其 shape 是 Concat
    for n in g.node:
        if n.op_type == 'Reshape':
            p = prod.get(n.input[1])
            if p is not None and p.op_type == 'Concat':
                target = n
                break

print("=== chain for", target.name, "===")
cur = target.input[1]
for _ in range(8):
    pn = prod.get(cur)
    if pn is None:
        print(" ", cur, "->", describe(cur))
        break
    print(" ", pn.name, pn.op_type, [describe(i) for i in pn.input])
    if pn.op_type == 'Constant':
        break
    cur = pn.input[0]

print()
print("=== Concat attrs for its shape ===")
pn = prod.get(target.input[1])
if pn is not None:
    print(" ", pn.name, pn.op_type)
    for a in pn.attribute:
        print("   attr", a.name, "ints", list(a.ints) if a.type == 7 else a.i)
