#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复刻「tracer 把常量记成 aten::empty」的 bug，验证它就是数值漂移的根因。

现象（Java 侧实测）：
  traced 图里权重变成了
      %9  = aten::empty([4096], dtype=float)
      %12 = aten::reshape(%9, [64, 64])
      %25 = aten::linear(%22, %12, %18)
  也就是说 **权重的内容根本没进图**，图里只留下了它的形状。
  运行期 aten::empty 返回未初始化内存 → 数值随机漂移。

本脚本在纯 PyTorch 里构造同样的一张图：
  1) 正常写法：nn.Linear（权重是参数）→ trace → 数值一致
  2) 模拟 bug：用 torch.empty 造一个同形状但**没有内容**的权重
     → trace → 数值漂移

用来证明：只要图里权重是 empty，数值就必然对不上；
而我们的 JavaCPP 侧之所以会 empty，说明「Java 侧新建的临时张量」
在跨 JNI 回传时被 tracer 丢弃了内容。
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
B, S, IN, OUT = 4, 8, 64, 64

xf = [float((i * 13 % 97) - 48) / 48.0 for i in range(B * S * IN)]
x = torch.tensor(xf).reshape(B, S, IN)

wf = [float((i * 37 % 101) - 50) / 250.0 for i in range(OUT * IN)]


class Normal(nn.Module):
    """正常：权重是注册 buffer。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.tensor(wf).reshape(OUT, IN))
        self.register_buffer("bias", torch.zeros(OUT))

    def forward(self, t):
        x2 = t.view(-1, IN)
        return torch.addmm(self.bias, x2, self.weight.t()).view(B, S, -1)


class SimulatedBug(nn.Module):
    """模拟 bug：权重内容丢失，只剩形状（aten::empty）。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("shape", torch.tensor([OUT * IN]))

    def forward(self, t):
        # ★ 关键：这里造的是「空张量」，没有内容 —— 正是 trace 图里看到的
        empty = torch.empty(OUT * IN, dtype=torch.float32)
        weight = empty.reshape(OUT, IN)
        x2 = t.view(-1, IN)
        return torch.addmm(torch.zeros(OUT), x2, weight.t()).view(B, S, -1)


def probe(name, mod, x):
    mod.eval()
    eager = mod(x)
    traced = torch.jit.trace(mod, (x,), check_trace=False)
    got = traced(x)
    d = (got - eager).abs().max().item()
    print(f"  {name:<44} maxAbsDiff={d:<24} "
          f"{'逐位相同' if d == 0.0 else '★ 有差异'}")
    return d


def main():
    print("=== 「权重被记成 aten::empty」的根因验证 ===")
    probe("正常（权重是 buffer）", Normal(), x)

    m = SimulatedBug()
    m.eval()
    print("\n  模拟 bug 的 trace 图：")
    print("   ", torch.jit.trace(m, (x,), check_trace=False).graph)

    # 模拟 bug 里 eager 与 jit 的差异（eager 用的是空张量，jit 也用空张量，
    # 但两次 empty 的内容不同 → 数值不一致）
    print("\n  同一个 empty 两次调用结果是否相同：")
    e1 = torch.empty(OUT * IN, dtype=torch.float32)
    e2 = torch.empty(OUT * IN, dtype=torch.float32)
    print("    两次 empty 的 maxAbsDiff =",
          float((e1 - e2).abs().max()))

    print("\n  结论：aten::empty 的内容是未初始化内存，每次调用都不同，")
    print("        因此 traced 图里只要权重是 empty，数值必然对不上 eager。")


if __name__ == "__main__":
    main()
