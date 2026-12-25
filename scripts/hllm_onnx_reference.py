#!/usr/bin/env python3
"""HLLMTransformerBlock 的 ONNX 图逐节点参考实现（用于定位数值偏差）。

节点映射:
  53  = LayerNorm1(x)
  90  = Q @ K^T
  93  = 90 * 0.5
  112 = 93 + relPosBias
  114 = 112 * sigmoid(112)        (silu)
  118 = where(not mask, -inf, 114)
  120 = softmax(118)
  139 = attnOutFinal (残差)
  output = 139 + FFU(norm2(139))
"""
import numpy as np
import torch
import onnx
from onnx import numpy_helper

MODEL = 'model.onnx'


def load_weights(path=MODEL):
    m = onnx.load(path)
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    return {k: torch.from_numpy(v.copy()) for k, v in init.items()}


def forward(W, x, bias, use_mask=True):
    """x: [B,S,D]  bias: [B,H,S,S]"""
    B, S, D = x.shape
    H = bias.shape[1]
    hd = D // H
    normed = torch.nn.functional.layer_norm(x, (D,), W['onnx_weight_0'], W['onnx_weight_1'])
    Q = normed @ W['onnx_weight_2_t'] + W['onnx_weight_3']
    K = normed @ W['onnx_weight_4_t'] + W['onnx_weight_5']
    V = normed @ W['onnx_weight_6_t'] + W['onnx_weight_7']
    Q = Q.view(B, S, H, hd).transpose(1, 2)
    K = K.view(B, S, H, hd).transpose(1, 2)
    V = V.view(B, S, H, hd).transpose(1, 2)
    scores = (Q @ K.transpose(-2, -1)) * 0.5          # 90 / 93
    s_bias = scores + bias                             # 112
    silu = s_bias * torch.sigmoid(s_bias)             # 114
    if use_mask:
        mask = torch.tril(torch.ones(S, S, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        masked = torch.where(mask, silu, torch.tensor(float('-inf')))
    else:
        masked = silu
    attn = torch.softmax(masked, -1)                  # 120
    out = (attn @ V).transpose(1, 2).contiguous().view(B, S, D)
    out = out @ W['onnx_weight_8_t'] + W['onnx_weight_9']
    out = out + x                                     # 139
    n2 = torch.nn.functional.layer_norm(out, (D,), W['onnx_weight_10'], W['onnx_weight_11'])
    f1 = n2 @ W['onnx_weight_12_t'] + W['onnx_weight_13']
    f2 = torch.relu(f1) @ W['onnx_weight_14_t'] + W['onnx_weight_15']
    return out + f2, {
        '53': normed, '90': scores, '112': s_bias, '114': silu,
        '118': masked, '120': attn, '139': out,
    }


def main():
    W = load_weights()
    inp = np.fromfile('onnx/in_0.bin', dtype=np.float32).reshape(4, 64)
    eager = np.fromfile('onnx/out.bin', dtype=np.float32).reshape(4, 4, 8)
    x = torch.from_numpy(inp[:, :32].reshape(4, 4, 8))
    bias = torch.from_numpy(inp[:, 32:64].reshape(4, 2, 4, 4))

    res, nodes = forward(W, x, bias)
    np.savez('/tmp/hllm_ref.npz', **{k: v.numpy() for k, v in nodes.items()},
             output=res.numpy())
    print('参考实现 vs eager(MPS) maxdiff =',
          np.abs(res.numpy() - eager).max())
    np.savez('/tmp/hllm_in.npz', input=inp)


if __name__ == '__main__':
    main()
