"""ONNX Attention（opset 23/24/25）的 Python 参考实现。

用途
----
本机安装的 onnxruntime 是 1.19.2，其官方 kernel 不包含 ONNX 标准
`Attention` 算子（该算子自 opset 23 才进入 ONNX 标准），因此无法用 ORT
生成参考输出。

这里按 ONNX 官方 reference implementation
(onnx/reference/ops/op_attention.py) 的语义，在 numpy 里复刻一份，
用来生成 `.bin` 参考数据，供 C++ 导入器做逐元素比对。

参考实现：
https://github.com/onnx/onnx/blob/main/onnx/reference/ops/op_attention.py
"""

import numpy as np

_NEG_INF = -np.inf


def _softmax(x, axis=-1):
    """与 ONNX reference 一致的 softmax（全 -inf 行返回全 0，而非 NaN）。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    row_all_masked = np.isneginf(x_max)
    safe_max = np.where(row_all_masked, np.zeros_like(x_max), x_max)
    tmp = np.exp(x - safe_max)
    s = np.sum(tmp, axis=axis, keepdims=True)
    s = np.where(s == 0.0, np.ones_like(s), s)
    return tmp / s


def _softcap(x, softcap):
    if softcap and softcap > 0:
        return softcap * np.tanh(x / softcap)
    return x


def _apply_causal(base, offset):
    """offset 对齐（bottom-right）的因果偏置。

    offset 为标量时保持 base 的 2D (q, kv) 形状；
    offset 为 (batch,) 时升维成 (batch, 1, q, kv)。
    """
    q_len, kv_len = base.shape[-2:]
    i_idx = np.arange(q_len).reshape(q_len, 1)
    j_idx = np.arange(kv_len).reshape(1, kv_len)
    if np.ndim(offset) > 0:
        offsets = np.reshape(offset, (-1, 1, 1))
        allowed = j_idx <= (i_idx + offsets)
    else:
        allowed = j_idx <= (i_idx + int(offset))
    causal = np.where(allowed, base.dtype.type(0), base.dtype.type(_NEG_INF))
    if np.ndim(offset) > 0:
        return base + causal.reshape(causal.shape[0], 1, q_len, kv_len)
    return base + causal


def _apply_sliding_window(base, left_window_size, right_window_size, offset):
    """滑动窗口偏置，与因果偏置的 offset 语义一致。"""
    q_len, kv_len = base.shape[-2:]
    i_idx = np.arange(q_len).reshape(q_len, 1)
    j_idx = np.arange(kv_len).reshape(1, kv_len)
    if np.ndim(offset) > 0:
        offsets = np.reshape(offset, (-1, 1, 1))
        diff = (i_idx + offsets) - j_idx
    else:
        diff = (i_idx + int(offset)) - j_idx
    allowed = np.ones_like(diff, dtype=np.bool_)
    if left_window_size >= 0:
        allowed &= diff <= left_window_size
    if right_window_size >= 0:
        allowed &= -diff <= right_window_size
    window = np.where(allowed, base.dtype.type(0), base.dtype.type(_NEG_INF))
    if np.ndim(offset) > 0:
        return base + window.reshape(window.shape[0], 1, q_len, kv_len)
    return base + window


def attention(Q, K, V, attn_mask=None, past_key=None, past_value=None,
              nonpad_kv_seqlen=None, scale=None, is_causal=False,
              q_num_heads=None, kv_num_heads=None, softmax_precision=None,
              softcap=None, qk_matmul_output_mode=0,
              left_window_size=-1, right_window_size=-1):
    """返回 (Y, present_key, present_value, qk_matmul_output)。

    布局
    ----
    * 4D 输入：Q/K/V 形状为 (batch, heads, seq, head_size)。
    * 3D 输入：Q/K/V 形状为 (batch, seq, hidden)，需要 q_num_heads /
      kv_num_heads 属性来拆分 head。

    与官方 reference 的差异：3D 输入在返回时被 reshape 回
    (batch, seq, q_heads * head_size)。
    """
    if left_window_size < -1 or right_window_size < -1:
        raise ValueError("窗口大小必须 >= -1")

    input_shape_len = Q.ndim
    batch_size = Q.shape[0]

    if input_shape_len == 3:
        if q_num_heads is None or kv_num_heads is None:
            raise ValueError("3D 输入必须提供 q_num_heads / kv_num_heads")
        head_size_q = Q.shape[2] // q_num_heads
        Q = np.transpose(
            np.reshape(Q, [batch_size, Q.shape[1], q_num_heads, head_size_q]),
            (0, 2, 1, 3))
        head_size_k = K.shape[2] // kv_num_heads
        K = np.transpose(
            np.reshape(K, [batch_size, K.shape[1], kv_num_heads, head_size_k]),
            (0, 2, 1, 3))
        head_size_v = V.shape[2] // kv_num_heads
        V = np.transpose(
            np.reshape(V, [batch_size, V.shape[1], kv_num_heads, head_size_v]),
            (0, 2, 1, 3))

    # scale：ONNX 定义 scale 作用在 Q*K^T 上，等价于先给 Q/K 各乘 sqrt(scale)。
    if scale is None:
        scale = 1.0 / np.sqrt(Q.shape[3])
    scale_sqrt = np.sqrt(scale)
    scale_sqrt = Q.dtype.type(scale_sqrt)

    if past_key is not None:
        present_key = np.concatenate((past_key, K), axis=2)
        present_value = np.concatenate((past_value, V), axis=2)
        # 官方 reference 在拼接后会把 K/V 换成 present_*，
        # 后续的 QK^T 与 P@V 都基于拼接后的序列。
        K = present_key
        V = present_value
    else:
        present_key = K
        present_value = V

    q_len = Q.shape[2]
    kv_len = present_key.shape[2]
    attn_bias = np.zeros((q_len, kv_len), dtype=Q.dtype)

    if attn_mask is not None:
        pad_width = kv_len - attn_mask.shape[-1]
        if pad_width > 0:
            pad_shape = [(0, 0)] * (attn_mask.ndim - 1) + [(0, pad_width)]
            pad_value = False if attn_mask.dtype == np.bool_ else _NEG_INF
            attn_mask = np.pad(attn_mask, pad_shape, mode="constant",
                               constant_values=pad_value)

    if is_causal:
        if attn_mask is not None and attn_mask.dtype == np.bool_:
            attn_mask = np.where(attn_mask, Q.dtype.type(0),
                                 Q.dtype.type(_NEG_INF))
        base = (np.zeros((q_len, kv_len), dtype=Q.dtype)
                if attn_mask is None else attn_mask.copy())
        if left_window_size >= 0 or right_window_size >= 0:
            base = np.zeros((q_len, kv_len), dtype=Q.dtype) + base
        if past_key is None and nonpad_kv_seqlen is not None:
            offset = nonpad_kv_seqlen.reshape(-1) - q_len
        else:
            offset = past_key.shape[2] if past_key is not None else 0
        attn_bias = _apply_causal(base, offset)
    elif attn_mask is not None:
        if attn_mask.dtype == np.bool_:
            attn_mask = (1 - attn_mask).astype(Q.dtype)
            attn_mask[attn_mask == 1] = _NEG_INF
        attn_bias = attn_bias + attn_mask

    if left_window_size >= 0 or right_window_size >= 0:
        if past_key is None and nonpad_kv_seqlen is not None:
            win_offset = nonpad_kv_seqlen.reshape(-1) - q_len
        elif past_key is not None:
            win_offset = past_key.shape[2]
        else:
            win_offset = 0
        attn_bias = np.zeros((q_len, kv_len), dtype=Q.dtype) + attn_bias
        attn_bias = _apply_sliding_window(attn_bias, left_window_size,
                                          right_window_size, win_offset)

    if nonpad_kv_seqlen is not None:
        padding_mask = (np.arange(kv_len)
                        < nonpad_kv_seqlen[:, np.newaxis])
        padding_mask = padding_mask.reshape(batch_size, 1, 1, kv_len)
        padding_mask = np.where(padding_mask, 0, _NEG_INF).astype(attn_bias.dtype)
        attn_bias = attn_bias + padding_mask

    # Group Query Attention：把 KV head 重复 q/kv 次。
    if q_num_heads is None:
        q_num_heads = Q.shape[1]
    if kv_num_heads is None:
        k_num_heads = K.shape[1]
        v_num_heads = K.shape[1]
    else:
        k_num_heads = kv_num_heads
        v_num_heads = kv_num_heads
    if (q_num_heads != k_num_heads and q_num_heads % k_num_heads == 0
            and k_num_heads == v_num_heads):
        seq_reps = q_num_heads // k_num_heads
        K = np.repeat(K, repeats=seq_reps, axis=1)
        V = np.repeat(V, repeats=seq_reps, axis=1)

    k_transpose = np.transpose(K, (0, 1, 3, 2))
    qk_matmul_output = np.matmul(Q * scale_sqrt, k_transpose * scale_sqrt)
    if softcap is not None:
        qk_matmul_output = _softcap(qk_matmul_output, softcap)

    qk_with_bias = qk_matmul_output + attn_bias
    if qk_matmul_output_mode == 1 and softcap is not None:
        pass
    elif qk_matmul_output_mode == 2:
        qk_matmul_output = qk_with_bias.copy()

    if softmax_precision is not None:
        qk_with_bias = qk_with_bias.astype(softmax_precision)

    qk_softmax = _softmax(qk_with_bias)

    # 全 mask 行保护：整行都是 -inf 时输出 0，而不是 NaN。
    row_all_masked = np.isneginf(np.max(attn_bias, axis=-1, keepdims=True))
    qk_softmax = np.where(row_all_masked, np.zeros_like(qk_softmax), qk_softmax)

    if qk_matmul_output_mode == 3:
        qk_matmul_output = qk_softmax
    qk_matmul_output = qk_matmul_output.astype(Q.dtype)
    qk_softmax = qk_softmax.astype(Q.dtype)

    # GQA 情形下 V 已被 repeat，present_value 只是缓存副本；
    # 主输出要用 repeat 之后的 V。
    output = np.matmul(qk_softmax, V)
    if input_shape_len == 3:
        output = np.transpose(output, (0, 2, 1, 3))
        output = np.reshape(output, (output.shape[0], output.shape[1], -1))
    return output, present_key, present_value, qk_matmul_output
