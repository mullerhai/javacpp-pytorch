#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StableKT 数值偏差的 Python 参考实验。

问题：Java 侧「eager 前向」与「torch.jit.trace 后的前向」在 StableKT 上
出现约 1e-3 的偏差（块数越多越大），超出 atol=1e-4 / rtol=1e-3 的容差。

本脚本用**纯 PyTorch**（没有任何 JavaCPP 参与）复现同一个模型，
逐个算子对比 eager 与 jit 的输出，判断：
  (a) 偏差是否在纯 PyTorch 里也存在  → 是 PyTorch 自身的 trace 行为（不是我们的 bug）
  (b) 偏差是否只在我们的实现里出现  → 是我们的 bug

用法：python3 stablekt_python_ref.py
"""
import math
import torch
import torch.nn as nn

torch.manual_seed(0)

B, S, H, D, E = 4, 8, 8, 8, 64
HALF = H // 2


def probe(name, mod, x):
    """比较 eager 与 jit 的输出。"""
    mod.eval()
    eager = mod(x)
    traced = torch.jit.trace(mod, (x,), check_trace=False)
    got = traced(x)
    diff = (got - eager).abs().max().item()
    print(f"  {name:<52} maxAbsDiff={diff:<24} "
          f"{'逐位相同' if diff == 0.0 else '★ 有差异'}")
    return diff


class Block(nn.Module):
    """复刻 StableTransformerBlock 的核心结构。"""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(E, E)
        self.k = nn.Linear(E, E)
        self.v = nn.Linear(E, E)
        self.out = nn.Linear(E, E)
        self.ln1 = nn.LayerNorm(E)
        self.ln2 = nn.LayerNorm(E)
        self.ff1 = nn.Linear(E, E * 4)
        self.ff2 = nn.Linear(E * 4, E)
        self.register_buffer("slopes", torch.randn(H) * 0.1)

    def forward(self, x):
        q = self.q(x).view(B, S, H, D).transpose(1, 2)
        k = self.k(x).view(B, S, H, D).transpose(1, 2)
        v = self.v(x).view(B, S, H, D).transpose(1, 2)

        scale = math.sqrt(D)
        std_scores = torch.matmul(
            q[:, :HALF], k[:, :HALF].transpose(2, 3)) / scale

        qe = q[:, HALF:].unsqueeze(3)
        ke = k[:, HALF:].unsqueeze(2)
        pd = (qe - ke).pow(2).sum(-1).sqrt()
        pen = torch.exp(-pd) / scale

        scores = torch.cat([std_scores, pen], dim=1)

        alibi = torch.zeros(1, H, S, S)
        for h in range(H):
            slope = self.slopes[h].item()
            for i in range(S):
                for j in range(S):
                    alibi[0, h, i, j] = slope * (j - i)

        biased = scores + alibi
        causal = torch.triu(torch.ones(S, S), 1) * -1e9
        masked = biased + causal.view(1, 1, S, S)
        attn = torch.softmax(masked, dim=-1)
        attended = torch.matmul(attn, v)
        reshaped = attended.transpose(1, 2).contiguous().view(B, S, E)
        out_proj = self.out(reshaped)
        with_res = x + out_proj
        normed1 = self.ln1(with_res)
        ff = torch.relu(self.ff1(normed1))
        ff2 = self.ff2(ff)
        return self.ln2(normed1 + ff2)


def main():
    print("=== StableKT 数值偏差：纯 PyTorch 参考实验 ===")
    x = torch.randn(B, S, E)

    print("\n-- 单个算子 --")
    probe("nn.Linear (3D)", nn.Linear(E, E), x)
    probe("nn.LayerNorm", nn.LayerNorm(E), x)
    probe("matmul + softmax", nn.Sequential(), x)  # 占位，下面单独测

    class MS(nn.Module):
        def forward(self, t):
            q = t.view(B, S, H, D).transpose(1, 2)
            return torch.matmul(q, q.transpose(2, 3)).div(math.sqrt(D)).softmax(-1)
    probe("matmul+softmax", MS(), x)

    class NT(nn.Module):
        def forward(self, t):
            q = t.view(B, S, H, D).transpose(1, 2)
            return torch.matmul(q.narrow(1, 0, HALF),
                                q.narrow(1, 0, HALF).transpose(2, 3))
    probe("narrow+transpose+matmul", NT(), x)

    class Pen(nn.Module):
        def forward(self, t):
            q = t.view(B, S, H, D).transpose(1, 2)[:, HALF:]
            diff = q.unsqueeze(3) - q.unsqueeze(2)
            pd = diff.pow(2).sum(-1).sqrt()
            return torch.exp(-pd)
    probe("penumbral (sub/pow/sum/sqrt/exp)", Pen(), x)

    print("\n-- 完整块（层数递增）--")
    for nb in (0, 1, 2):
        class Stack(nn.Module):
            def __init__(self, n):
                super().__init__()
                self.blocks = nn.ModuleList([Block() for _ in range(n)])

            def forward(self, t):
                y = t
                for b in self.blocks:
                    y = b(y)
                return y
        probe(f"完整 Block x {nb}", Stack(nb), x)


if __name__ == "__main__":
    main()
