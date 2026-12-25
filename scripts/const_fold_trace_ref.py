#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复刻 Java 侧「权重在 forward 内部新建常量」的模式，验证 trace 是否改变数值。

背景（Java 侧实测）：
  权重 = 注册 buffer                -> eager 与 jit 逐位相同
  权重 = forward 内部新建的常量      -> eager 与 jit 差 0.0999（很大！）

Python 侧对照实验说明这是不是 PyTorch 的固有行为。
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
B, S, IN, OUT = 4, 8, 64, 64

wf = [float((i * 37 % 101) - 50) / 250.0 for i in range(OUT * IN)]
bf = [float((i * 17 % 61) - 30) / 300.0 for i in range(OUT)]
xf = [float((i * 13 % 97) - 48) / 48.0 for i in range(B * S * IN)]


class AsBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.tensor(wf).reshape(OUT, IN))
        self.register_buffer("bias", torch.tensor(bf))

    def forward(self, x):
        x2 = x.view(-1, IN)
        return torch.addmm(self.bias, x2, self.weight.t()).view(B, S, -1).transpose(1, 2)


class AsConst(nn.Module):
    def forward(self, x):
        weight = torch.tensor(wf).reshape(OUT, IN)
        bias = torch.tensor(bf)
        x2 = x.view(-1, IN)
        return torch.addmm(bias, x2, weight.t()).view(B, S, -1).transpose(1, 2)


class AsConstLift(nn.Module):
    """用 torch.tensor(...) + lift_fresh（等价于 C++ 里的 at::lift_fresh 路径）。"""

    def forward(self, x):
        weight = torch.tensor(wf).reshape(OUT, IN)
        bias = torch.tensor(bf)
        x2 = x.view(-1, IN)
        return torch.addmm(bias, x2, weight.t()).view(B, S, -1).transpose(1, 2)


class AsParam(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(wf).reshape(OUT, IN))
        self.bias = nn.Parameter(torch.tensor(bf))

    def forward(self, x):
        x2 = x.view(-1, IN)
        return torch.addmm(self.bias, x2, self.weight.t()).view(B, S, -1).transpose(1, 2)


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
    print("=== 权重来源对 trace 保真度的影响（纯 PyTorch）===")
    x = torch.tensor(xf).reshape(B, S, IN)
    probe("权重 = 注册 buffer", AsBuffer(), x)
    probe("权重 = forward 内常量 torch.tensor", AsConst(), x)
    probe("权重 = nn.Parameter", AsParam(), x)

    print("\n-- 只保留 t() 这一步，看是否等价 --")

    class TOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.tensor(wf).reshape(OUT, IN))

        def forward(self, x):
            return self.weight.t()

    class TConst(nn.Module):
        def forward(self, x):
            return torch.tensor(wf).reshape(OUT, IN).t()

    probe("buffer.t()", TOnly(), x)
    probe("常量.t()", TConst(), x)

    print("\n-- 检查 trace 图里的常量是否被物化（contiguous）--")
    m = AsConst()
    m.eval()
    tr = torch.jit.trace(m, (x,), check_trace=False)
    for node in tr.graph.nodes():
        if node.kind() == "prim::Constant":
            for _, v in node.inputs():
                if isinstance(v, torch.Tensor):
                    print(f"    常量 shape={tuple(v.shape)} stride={v.stride()} "
                          f"contiguous={v.is_contiguous()}")


if __name__ == "__main__":
    main()
