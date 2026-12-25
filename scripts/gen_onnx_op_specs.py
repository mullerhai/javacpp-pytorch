#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【代码生成期工具】用 PyTorch 官方 ONNX exporter **实测**每个 ATen 算子的
真实展开结构，生成 C++ 侧的静态算子规格表。

边界（重要）
------------
* 本脚本**只在代码生成期运行**，产物是纯静态 C++ 头文件。
* **运行期（JavaCPP / libtorch）完全不依赖 Python**，
  也不需要 onnx / onnxruntime 参与推理。
* Python 只作为「官方实现的参考」，保证 JavaCPP 侧的映射
  与 PyTorch 官方导出器逐节点一致。

做法
----
1. ATen 运行时 schema -> 精确的参数名/类型/返回个数。
2. 按 schema 通用规则合成调用参数（少量特例走覆盖表）。
3. 用官方 ``torch.onnx.export(..., dynamo=False)`` 导出，读回 ONNX 图，
   记录**实际产生的 ONNX 节点序列**：算子名、输入来源、属性、输出个数。
4. 翻译成 C++ 侧的模板 DSL，由 C++ 解释执行。
"""
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

try:
    import torch
    import onnx
except ImportError:
    print("需要 torch 与 onnx（miniconda base 已装好）")
    sys.exit(1)


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "src/main/resources/org/bytedeco/pytorch/include")

OPSET = 17


def rt(shape=(2, 3)):
    """float 张量。"""
    return torch.randn(*shape)


def ri(shape=(2, 3)):
    """int64 张量。"""
    return torch.randint(0, 5, shape, dtype=torch.int64)


def rb(shape=(2, 3)):
    """bool 张量。"""
    return torch.zeros(shape, dtype=torch.bool)


# ---------------------------------------------------------------------------
# 特例：无法用通用规则合成的算子，参数在这里显式给出。
# 键是 aten 算子名（不含 aten:: 前缀）。
# ---------------------------------------------------------------------------
SPECIAL = {
    # --- 归一化 / 权重 ---
    "native_layer_norm": (rt((2, 4)), [4], torch.ones(4), torch.zeros(4), 1e-5),
    "layer_norm": (rt((2, 4)), [4], None, None, 1e-5),
    "native_group_norm": (rt((2, 4)), [2], torch.ones(4), torch.zeros(4), 1e-5),
    "group_norm": (rt((2, 4)), [2], None, None, 1e-5),
    "native_batch_norm": (rt((2, 3, 4, 4)), torch.ones(3), torch.zeros(3),
                           torch.ones(3), torch.zeros(3), True, 0.1, 1e-5),
    "_native_batch_norm_legit_functional": (rt((2, 3, 4, 4)), torch.ones(3),
                                            torch.zeros(3), torch.ones(3),
                                            torch.zeros(3), True, 0.1, 1e-5),
    "batch_norm": (rt((2, 3, 4, 4)), None, None, None, True, 0.1, 1e-5),
    "instance_norm": (rt((2, 3, 4, 4)), None, None, None, True, 0.1, 1e-5),
    "local_response_norm": (rt((1, 3, 8, 8)), [3], 1.0, 1.0, 1e-4),
    "rms_norm": (rt((2, 4)), None),
    # --- 卷积 ---
    "convolution": (rt((1, 3, 8, 8)), rt((4, 3, 3, 3)), None, [1, 1], [1, 1],
                     [1, 1], False, [0, 0], 1),
    "_convolution": (rt((1, 3, 8, 8)), rt((4, 3, 3, 3)), None, [1, 1], [1, 1],
                     [1, 1], False, [0, 0], 1),
    "_convolution_mode": (rt((1, 3, 8, 8)), rt((4, 3, 3, 3)), None, [1, 1],
                          [1, 1], 1, [0, 0]),
    "conv2d": (rt((1, 3, 8, 8)), rt((4, 3, 3, 3)), None, [1, 1], [1, 1], 1, [0, 0]),
    "conv1d": (rt((1, 3, 8)), rt((4, 3, 3)), None, [1], [1], 1, [0]),
    "conv3d": (rt((1, 3, 4, 8, 8)), rt((4, 3, 3, 3, 3)), None, [1, 1, 1],
               [1, 1, 1], 1, [0, 0, 0]),
    "conv_transpose2d": (rt((1, 3, 8, 8)), rt((3, 4, 3, 3)), None, [1, 1],
                         [0, 0], [1, 1], 1, [0, 0]),
    "conv_transpose1d": (rt((1, 3, 8)), rt((3, 4, 3)), None, [1], [0], [1], 1, [0]),
    "conv_transpose3d": (rt((1, 3, 4, 8, 8)), rt((3, 4, 3, 3, 3)), None,
                         [1, 1, 1], [0, 0, 0], [1, 1, 1], 1, [0, 0, 0]),
    "conv_tbc": (rt((1, 8, 4)), rt((3, 3, 3)), None, 1, 1),
    "im2col": (rt((1, 3, 8, 8)), [2], [1], [1], [0, 0], False),
    # --- 池化 ---
    "max_pool2d": (rt((1, 3, 8, 8)), [2], [2], [0], [1], False),
    "max_pool2d_with_indices": (rt((1, 3, 8, 8)), [2], [2], [0], [1], False),
    "max_pool3d": (rt((1, 3, 4, 8, 8)), [2], [2], [0], [1], False),
    "max_pool1d": (rt((1, 3, 8)), [2], [2], [0], [1], False),
    "max_pool1d_with_indices": (rt((1, 3, 8)), [2], [2], [0], [1], False),
    "avg_pool2d": (rt((1, 3, 8, 8)), [2], [2], [0], False, True, None),
    "avg_pool3d": (rt((1, 3, 4, 8, 8)), [2], [2], [0], False, True, None),
    "avg_pool1d": (rt((1, 3, 8)), [2], [2], [0], False, True, None),
    "avg_pool2d_with_indices": (rt((1, 3, 8, 8)), [2], [2], [0], False, True, None),
    "avg_pool3d_with_indices": (rt((1, 3, 4, 8, 8)), [2], [2], [0], False, True, None),
    "adaptive_avg_pool2d": (rt((1, 3, 8, 8)), [2, 2]),
    "adaptive_avg_pool3d": (rt((1, 3, 4, 8, 8)), [2, 2, 2]),
    "_adaptive_avg_pool2d": (rt((1, 3, 8, 8)), [2, 2]),
    "_adaptive_max_pool2d": (rt((1, 3, 8, 8)), [2, 2]),
    # --- 嵌入 ---
    "embedding": (ri((2, 3)).clamp(0, 9), rt((10, 4))),
    "embedding_bag": (ri((2, 3)).clamp(0, 9), rt((10, 4))),
    "embedding_renorm": (rt((2, 4)), rt((10, 4)), 1.0, 2.0),
    "one_hot": (torch.tensor([0, 1, 2]), 3),
    # --- 索引 / 切片 ---
    "index_select": (rt((4, 3)), 0, torch.tensor([0, 2])),
    "index": (rt((4, 3)), torch.tensor([[0, 1]])),
    "index_put": (rt((4, 3)), torch.tensor([0]), rt((1, 3)), False),
    "index_put_": (rt((4, 3)), torch.tensor([0]), rt((1, 3)), False),
    "scatter": (rt((4, 3)), 0, torch.tensor([[0, 1]]), rt((1, 3))),
    "scatter_add": (rt((4, 3)), 0, torch.tensor([[0, 1]]), rt((1, 3))),
    "scatter_reduce": (rt((4, 3)), 0, torch.tensor([[0, 1]]), rt((1, 3)),
                       "sum", True),
    "gather": (rt((4, 3)), 0, torch.tensor([[0, 1]])),
    "take": (rt((4, 3)), torch.tensor([0, 1])),
    "select": (rt((4, 3)), 0, 1),
    "slice": (rt((4, 3)), 0, 0, 2, 1),
    "narrow": (rt((4, 3)), 0, 0, 2),
    "split": (rt((4, 3)), 2, 0),
    "split_with_sizes": (rt((4, 3)), [1, 3], 0),
    "split_with_sizes_copy": (rt((4, 3)), [1, 3], 0),
    "unbind": (rt((4, 3)), 0),
    "chunk": (rt((4, 3)), 2, 0),
    "unsafe_chunk": (rt((4, 3)), 2, 0),
    "tensor_split": (rt((4, 3)), 2, 0),
    "topk": (rt((4, 3)), 2, 0),
    "sort": (rt((4, 3)), 0),
    "argsort": (rt((4, 3)), 0),
    "nonzero": (rt((4, 3)),),
    "masked_select": (rt((4, 3)), rb((1, 3))),
    "masked_fill": (rt((4, 3)), rb((1, 3)), 0.0),
    "masked_fill_": (rt((4, 3)), rb((1, 3)), 0.0),
    "masked_scatter": (rt((4, 3)), rb((1, 3)), rt((1, 3))),
    "where": (rb((1, 3)), rt((1, 3)), rt((1, 3))),
    "index_add": (rt((4, 3)), 0, torch.tensor([0, 1]), rt((2, 3))),
    "index_copy": (rt((4, 3)), 0, torch.tensor([0, 1]), rt((2, 3))),
    "index_fill": (rt((4, 3)), 0, torch.tensor([0, 1]), 1.0),
    "index_reduce": (rt((4, 3)), 0, torch.tensor([0, 1]), rt((2, 3)), "sum"),
    # --- 激活 ---
    "clamp": (rt((2, 3)), 0.0, 1.0),
    "clamp_min": (rt((2, 3)), 0.0),
    "clamp_max": (rt((2, 3)), 1.0),
    "hardtanh": (rt((2, 3)), -1.0, 1.0),
    "hardtanh_": (rt((2, 3)), -1.0, 1.0),
    "prelu": (rt((2, 3)), rt((3,))),
    "threshold": (rt((2, 3)), 0.0, 0.0),
    "elu": (rt((2, 3)), 1.0),
    "celu": (rt((2, 3)), 1.0),
    "leaky_relu": (rt((2, 3)), 0.01),
    "rrelu": (rt((2, 3)), 0.1, True, None, None),
    "softplus": (rt((2, 3)), 1.0, 20.0),
    "gelu": (rt((2, 3)), "none"),
    "gelu_": (rt((2, 3)), "none"),
    "rsqrt": (rt((2, 3)).abs() + 1.0,),
    "reciprocal": (rt((2, 3)).abs() + 1.0,),
    "sqrt": (rt((2, 3)).abs(),),
    "log1p": (rt((2, 3)).abs(),),
    "acos": (rt((2, 3)).clamp(-1, 1),),
    "asin": (rt((2, 3)).clamp(-1, 1),),
    "cosh": (rt((2, 3)).clamp(-5, 5),),
    "sinh": (rt((2, 3)).clamp(-5, 5),),
    "tan": (rt((2, 3)).clamp(-1, 1),),
    "atanh": (rt((2, 3)).clamp(-0.9, 0.9),),
    "acosh": (rt((2, 3)).abs() + 1.0,),
    "bitwise_not": (ri((2, 3)),),
    "bitwise_and": (ri((2, 3)), ri((2, 3))),
    "bitwise_or": (ri((2, 3)), ri((2, 3))),
    "bitwise_xor": (ri((2, 3)), ri((2, 3))),
    "__and_": (ri((2, 3)), ri((2, 3))),
    "__or_": (ri((2, 3)), ri((2, 3))),
    "__xor_": (ri((2, 3)), ri((2, 3))),
    "__lshift_": (ri((2, 3)), ri((2, 3))),
    "__rshift_": (ri((2, 3)), ri((2, 3))),
    "__not_": (ri((2, 3)),),
    "logical_and": (rb((2, 3)), rb((2, 3))),
    "logical_or": (rb((2, 3)), rb((2, 3))),
    "logical_xor": (rb((2, 3)), rb((2, 3))),
    "logical_not": (rb((2, 3)),),
    # --- 形状 ---
    "expand": (rt((1, 3)), [2, 3]),
    "expand_copy": (rt((1, 3)), [2, 3]),
    "broadcast_to": (rt((1, 3)), [2, 3]),
    "expand_as": (rt((1, 3)), rt((2, 3))),
    "repeat": (rt((2, 3)), [2, 2]),
    "tile": (rt((2, 3)), [2, 2]),
    "roll": (rt((2, 3)), 1),
    "flip": (rt((2, 3)), [0]),
    "rot90": (rt((2, 3)), 1),
    "cat": (rt((2, 3)), rt((2, 3))),
    "stack": (rt((2, 3)), rt((2, 3))),
    "hstack": (rt((2, 3)), rt((2, 3))),
    "vstack": (rt((2, 3)), rt((2, 3))),
    "dstack": (rt((2, 3)), rt((2, 3))),
    "column_stack": (rt((2, 3)), rt((2, 3))),
    "row_stack": (rt((2, 3)), rt((2, 3))),
    "meshgrid": (rt((2,)), rt((3,))),
    "unflatten": (rt((2, 3)), [2, 3]),
    "unfold": (rt((1, 3, 8, 8)), [2], [1, 1], [0, 0], [2, 2]),
    "as_strided": (rt((4, 3)), [2, 3], [3, 1], [0, 0]),
    "constant_pad_nd": (rt((2, 3)), [1, 1], 0.0),
    "reflection_pad1d": (rt((1, 3, 4)), [1, 1]),
    "reflection_pad2d": (rt((1, 3, 4, 4)), [1, 1, 1, 1]),
    "reflection_pad3d": (rt((1, 3, 4, 4, 4)), [1, 1, 1, 1, 1, 1]),
    "replication_pad1d": (rt((1, 3, 4)), [1, 1]),
    "replication_pad2d": (rt((1, 3, 4, 4)), [1, 1, 1, 1]),
    "replication_pad3d": (rt((1, 3, 4, 4, 4)), [1, 1, 1, 1, 1, 1]),
    "pixel_shuffle": (rt((1, 4, 8, 8)), 2),
    "pixel_unshuffle": (rt((1, 4, 8, 8)), 2),
    "channel_shuffle": (rt((1, 4, 8, 8)), 2),
    "movedim": (rt((2, 3, 4)), 0, 1),
    "permute": (rt((2, 3, 4)), [0, 2, 1]),
    "transpose": (rt((2, 3, 4)), 0, 1),
    "t": (rt((2, 3)),),
    "reshape": (rt((2, 3)), [3, 2]),
    "view": (rt((2, 3)), [3, 2]),
    "flatten": (rt((2, 3, 4)), 0, 1),
    "squeeze": (rt((1, 3, 1)), 0),
    "unsqueeze": (rt((2, 3)), 0),
    "diagonal": (rt((4, 4)),),
    "diag": (rt((4,)),),
    "diag_embed": (rt((4,)),),
    "tril": (rt((4, 4)),),
    "triu": (rt((4, 4)),),
    "trace": (rt((4, 4)),),
    "det": (rt((4, 4)),),
    "inverse": (rt((4, 4)),),
    "logdet": (rt((4, 4)),),
    "slogdet": (rt((4, 4)),),
    "inner": (rt((2, 3)), rt((3, 4))),
    "outer": (rt((2, 3)), rt((2, 3))),
    "ger": (rt((2, 3)), rt((2, 3))),
    "addr": (rt((2, 3)), rt((3,)), rt((2, 3))),
    "mv": (rt((3, 4)), rt((4,))),
    "dot": (rt((2, 3)), rt((2, 3))),
    "cross": (rt((3,)), rt((3,))),
    "matmul": (rt((2, 3)), rt((3, 4))),
    "bmm": (rt((2, 3, 4)), rt((2, 4, 5))),
    "mm": (rt((3, 4)), rt((4, 5))),
    "einsum": (rt((2, 3)), rt((3, 4)), "ab,bc->ac"),
    "tensordot": (rt((2, 3)), rt((3, 4)), 2),
    "cdist": (rt((2, 3)), rt((4, 3))),
    "cosine_similarity": (rt((2, 3)), rt((2, 3)), 1),
    "pairwise_distance": (rt((2, 3)), rt((2, 3)), 2, False),
    "broadcast_tensors": (rt((1, 3)), rt((2, 3))),
    "renorm": (rt((2, 3)), 2, 0, 1e-12),
    "logcumsumexp": (rt((2, 3)), 0),
    "nan_to_num": (rt((2, 3)),),
    "normalize": (rt((2, 3)), 2, 0, 1e-12),
    "unique": (rt((4, 3)),),
    "unique_dim": (rt((4, 3)), 0),
    "unique_consecutive": (rt((4, 3)),),
    "isnan": (rt((2, 3)),),
    "isinf": (rt((2, 3)),),
    "isfinite": (rt((2, 3)),),
    "isneginf": (rt((2, 3)),),
    "isposinf": (rt((2, 3)),),
    "is_floating_point": (rt((2, 3)),),
    "shape_as_tensor": (rt((2, 3)),),
    "_shape_as_tensor": (rt((2, 3)),),
    "size": (rt((2, 3)),),
    "numel": (rt((2, 3)),),
    "dim": (rt((2, 3)),),
    "clone": (rt((2, 3)),),
    "contiguous": (rt((2, 3)),),
    "detach": (rt((2, 3)),),
    "copy": (rt((2, 3)), rt((2, 3))),
    "to": (rt((2, 3)),),
    "_to_copy": (rt((2, 3)),),
    "arange": (0, 8, 1),
    "linspace": (0.0, 8.0, 8),
    "eye": (3,),
    "randint": (0, 10, [2, 3]),
    "rand": ([2, 3],),
    "randn": ([2, 3],),
    "full": ([2, 3], 1.0),
    "zeros": ([2, 3],),
    "ones": ([2, 3],),
    "empty": ([2, 3],),
    "tensor": ([1.0, 2.0],),
    "scalar_tensor": (1.0,),
    "native_dropout": (rt((2, 3)), 0.5, True),
    "dropout": (rt((2, 3)), 0.5, True),
    "_weight_norm": (rt((4, 3)), rt((3,)), 0, 1),
    "weight_norm": (rt((4, 3)), rt((3,)), 0, 1),
    "scaled_dot_product_attention": (rt((2, 4, 8, 8)), rt((2, 4, 8, 8)),
                                      rt((2, 4, 8, 8))),
    "_scaled_dot_product_flash_attention": (rt((2, 4, 8, 8)), rt((2, 4, 8, 8)),
                                            rt((2, 4, 8, 8))),
    "multihead_attention": (rt((2, 4, 8)), rt((2, 4, 8)), rt((2, 4, 8)),
                             rt((2, 4, 8)), None, None, None, None, False,
                             False, False),
    "linalg_vector_norm": (rt((2, 3)), 2),
    "linalg_matrix_norm": (rt((4, 4)),),
    "linalg_norm": (rt((2, 3)), 2),
    "norm": (rt((2, 3)), 2),
    "frobenius_norm": (rt((2, 3)),),
    "linalg_det": (rt((4, 4)),),
    "linalg_inv": (rt((4, 4)),),
    "linalg_slogdet": (rt((4, 4)),),
    "linalg_eig": (rt((4, 4)),),
    "linalg_eigh": (rt((4, 4)),),
    "linalg_svd": (rt((4, 4)),),
    "linalg_solve": (rt((4, 4)), rt((4, 4))),
    "linalg_qr": (rt((4, 4)),),
    "linalg_cholesky": (rt((4, 4)),),
    "linalg_lu": (rt((4, 4)),),
    "linalg_lstsq": (rt((4, 4)), rt((4, 2))),
    "linalg_pinverse": (rt((4, 4)),),
    "linalg_cond": (rt((4, 4)),),
    "linalg_vecdot": (rt((2, 3)), rt((2, 3))),
    "linalg_outer": (rt((2, 3)), rt((2, 3))),
    "linalg_cross": (rt((3,)), rt((3,))),
    "linalg_matrix_rank": (rt((4, 4)),),
    "linalg_matrix_exp": (rt((4, 4)),),
    "linalg_logdet": (rt((4, 4)),),
    "linalg_householder_product": (rt((4, 4)), rt((4, 4))),
    "linalg_tensorinv": (rt((4, 4)),),
    "linalg_tensorsolve": (rt((4, 4)), rt((4, 4))),
    "linalg_triangular_solve": (rt((4, 4)), rt((4, 4))),
    "linalg_eigvals": (rt((4, 4)),),
    "linalg_eigvalsh": (rt((4, 4)),),
    "linalg_svdvals": (rt((4, 4)),),
    "linalg_homogeneous": (rt((4, 3)),),
    "linalg_solve_triangular": (rt((4, 4)), rt((4, 4)), True, True),
    "linalg_solve_ex": (rt((4, 4)), rt((4, 4))),
    "upsample_nearest2d": (rt((1, 3, 4, 4)), [8, 8]),
    "upsample_bilinear2d": (rt((1, 3, 4, 4)), [8, 8], False),
    "upsample_bicubic2d": (rt((1, 3, 4, 4)), [8, 8], False),
    "upsample_linear1d": (rt((1, 3, 4)), [8], False),
    "upsample_trilinear3d": (rt((1, 3, 4, 4, 4)), [8, 8, 8], False),
    "upsample_nearest1d": (rt((1, 3, 4)), [8]),
    "upsample_nearest3d": (rt((1, 3, 4, 4, 4)), [8, 8, 8]),
    "upsample_bilinear1d": (rt((1, 3, 4)), [8], False),
    "upsample_bicubic1d": (rt((1, 3, 4)), [8], False),
    "upsample_bilinear2d_aa": (rt((1, 3, 4, 4)), [8, 8], False),
    "upsample_bicubic2d_aa": (rt((1, 3, 4, 4)), [8, 8], False),
    "interpolate": (rt((1, 3, 4, 4)), [8, 8], "nearest", None, None, None),
    "_interpolate": (rt((1, 3, 4, 4)), [8, 8], "nearest", None, None, None),
    "__interpolate": (rt((1, 3, 4, 4)), [8, 8], "nearest", None, None, None),
    "hann_window": (8,),
    "hamming_window": (8,),
    "blackman_window": (8,),
    "bartlett_window": (8,),
    "kaiser_window": (8,),
    "stft": (rt((1, 16)), 4, 1, 4, True, False, False),
    "istft": (rt((1, 3, 5, 2)), 4, 1, 4, True, False, False, 1),
    "bucketize": (rt((2, 3)), torch.tensor([0.0, 1.0])),
    "bincount": (torch.tensor([0, 1, 1]),),
    "linear": (rt((2, 3)), rt((4, 3)), None),
    "addmm": (rt((2, 3)), rt((3, 4)), rt((2, 4))),
    "addcmul": (rt((2, 3)), rt((2, 3)), rt((2, 3)), 1),
    "baddbmm": (rt((2, 3)), rt((2, 3, 4)), rt((2, 4, 5))),
    "addbmm": (rt((2, 3)), rt((2, 3, 4)), rt((2, 4, 5))),
    "lerp": (rt((2, 3)), rt((2, 3)), 0.5),
    "aminmax": (rt((2, 3)), 0),
    "std_mean": (rt((2, 3)), 0),
    "var_mean": (rt((2, 3)), 0),
    "max": (rt((2, 3)), 0),
    "min": (rt((2, 3)), 0),
    "median": (rt((2, 3)), 0),
    "amin": (rt((2, 3)), 0),
    "amax": (rt((2, 3)), 0),
    "argmax": (rt((2, 3)), 0),
    "argmin": (rt((2, 3)), 0),
    "mean": (rt((2, 3)), 0),
    "sum": (rt((2, 3)), 0),
    "prod": (rt((2, 3)), 0),
    "std": (rt((2, 3)), 0),
    "var": (rt((2, 3)), 0),
    "logsumexp": (rt((2, 3)), 0),
    "softmax": (rt((2, 3)), 0),
    "log_softmax": (rt((2, 3)), 0),
    "cumsum": (rt((2, 3)), 0),
    "cumprod": (rt((2, 3)), 0),
    "square": (rt((2, 3)),),
    "sgn": (rt((2, 3)),),
    "floor": (rt((2, 3)),),
    "ceil": (rt((2, 3)),),
    "round": (rt((2, 3)),),
    "trunc": (rt((2, 3)),),
    "trunc_": (rt((2, 3)),),
    "sign": (rt((2, 3)),),
    "neg": (rt((2, 3)),),
    "abs": (rt((2, 3)),),
    "atan": (rt((2, 3)),),
    "exp": (rt((2, 3)),),
    "erf": (rt((2, 3)),),
    "erfc": (rt((2, 3)),),
    "sinh": (rt((2, 3)),),
    "log": (rt((2, 3)),),
    "log2": (rt((2, 3)),),
    "log10": (rt((2, 3)),),
    "expm1": (rt((2, 3)),),
    "sigmoid": (rt((2, 3)),),
    "tanh": (rt((2, 3)),),
    "silu": (rt((2, 3)),),
    "silu_": (rt((2, 3)),),
    "mish": (rt((2, 3)),),
    "mish_": (rt((2, 3)),),
    "hardsigmoid": (rt((2, 3)),),
    "hardswish": (rt((2, 3)),),
    "softsign": (rt((2, 3)),),
    "softshrink": (rt((2, 3)), 0.5),
    "tanhshrink": (rt((2, 3)), 0.5),
    "hardshrink": (rt((2, 3)), 0.5),
    "logsigmoid": (rt((2, 3)),),
    "log_sigmoid": (rt((2, 3)),),
    "relu": (rt((2, 3)),),
    "relu_": (rt((2, 3)),),
    "selu": (rt((2, 3)),),
    "selu_": (rt((2, 3)),),
    "elu_": (rt((2, 3)), 1.0),
    "celu_": (rt((2, 3)), 1.0),
    "leaky_relu_": (rt((2, 3)), 0.01),
    "relu6": (rt((2, 3)),),
    "rrelu_": (rt((2, 3)), 0.1, True, None, None),
    "add_": (rt((2, 3)), rt((2, 3))),
    "sub_": (rt((2, 3)), rt((2, 3))),
    "mul_": (rt((2, 3)), rt((2, 3))),
    "div_": (rt((2, 3)), rt((2, 3))),
    "copy_": (rt((2, 3)), rt((2, 3))),
    "remainder": (rt((2, 3)), rt((2, 3))),
    "fmod": (rt((2, 3)), rt((2, 3))),
    "atan2": (rt((2, 3)), rt((2, 3))),
    "hypot": (rt((2, 3)), rt((2, 3))),
    "copysign": (rt((2, 3)), rt((2, 3))),
    "floor_divide": (rt((2, 3)), rt((2, 3))),
    "floordiv": (rt((2, 3)), rt((2, 3))),
    "true_divide": (rt((2, 3)), rt((2, 3))),
    "rsub": (rt((2, 3)), rt((2, 3))),
    "pow": (rt((2, 3)).abs() + 1.0, rt((2, 3))),
    "eq": (rt((2, 3)), rt((2, 3))),
    "ne": (rt((2, 3)), rt((2, 3))),
    "lt": (rt((2, 3)), rt((2, 3))),
    "le": (rt((2, 3)), rt((2, 3))),
    "gt": (rt((2, 3)), rt((2, 3))),
    "ge": (rt((2, 3)), rt((2, 3))),
    "add": (rt((2, 3)), rt((2, 3))),
    "sub": (rt((2, 3)), rt((2, 3))),
    "mul": (rt((2, 3)), rt((2, 3))),
    "div": (rt((2, 3)), rt((2, 3))),
    "sigmoid_backward": (rt((2, 3)), rt((2, 3))),
    "tanh_backward": (rt((2, 3)), rt((2, 3))),
    "relu_backward": (rt((2, 3)), rt((2, 3))),
    "silu_backward": (rt((2, 3)), rt((2, 3))),
    "threshold_backward": (rt((2, 3)), rt((2, 3)), 0.0),
    "native_dropout_backward": (rt((2, 3)), rt((2, 3)), 0.5),
    "_reshape_from_tensor": (rt((2, 3)), torch.tensor([3, 2])),
    "_range_length": (torch.tensor([3, 2]),),
    "__getitem__": (torch.tensor([1.0, 2.0]), 0),
    "__setitem__": (torch.tensor([1.0, 2.0]), 0, 1.0),
    "__is__": (torch.tensor([1.0]), None),
    "__not__": (torch.tensor([1]),),
}


class OneOp(torch.nn.Module):
    """把一个 aten 算子包装成可导出的 Module。"""

    def __init__(self, fn_name, args):
        super().__init__()
        self.fn_name = fn_name
        self.args = args

    def forward(self, *tensors):
        fn = getattr(torch, self.fn_name)
        args = list(self.args)
        ti = 0
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                args[i] = tensors[ti]
                ti += 1
        return fn(*args)


ATTR_KIND = {
    onnx.AttributeProto.INT: "int",
    onnx.AttributeProto.FLOAT: "float",
    onnx.AttributeProto.STRING: "str",
    onnx.AttributeProto.INTS: "ints",
    onnx.AttributeProto.FLOATS: "floats",
}


ATTR_KIND = {
    onnx.AttributeProto.FLOAT: ("float", "f"),
    onnx.AttributeProto.INT: ("int", "i"),
    onnx.AttributeProto.STRING: ("str", "s"),
    onnx.AttributeProto.TENSOR: ("tensor", "t"),
    onnx.AttributeProto.GRAPH: ("graph", "g"),
    onnx.AttributeProto.FLOATS: ("floats", "floats"),
    onnx.AttributeProto.INTS: ("ints", "ints"),
    onnx.AttributeProto.STRINGS: ("strings", "strings"),
    onnx.AttributeProto.TENSORS: ("tensors", "tensors"),
}


def attr_value(a):
    """读取属性值。

    onnx 1.23 的 AttributeProto 没有 oneof，靠 ``type`` 枚举判断
    实际存储在哪个字段里。
    """
    entry = ATTR_KIND.get(a.type)
    if entry is None:
        return "?", None
    kind, field = entry
    v = getattr(a, field)
    if kind == "int":
        return kind, int(v)
    if kind == "float":
        return kind, float(v)
    if kind == "str":
        return kind, v.decode("utf-8")
    if kind == "ints":
        return kind, [int(x) for x in v]
    if kind == "floats":
        return kind, [float(x) for x in v]
    if kind == "strings":
        return kind, [x.decode("utf-8") for x in v]
    # tensor / graph 等复杂属性无法模板化
    return kind, None


def export_one(fn_name, args, opset=OPSET):
    """导出单个 aten 算子并解析节点序列。"""
    mod = OneOp(fn_name, args)
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    try:
        buf = io.BytesIO()
        torch.onnx.export(mod, tuple(tensors), buf, opset_version=opset,
                          dynamo=False, do_constant_folding=False)
        m = onnx.load_from_string(buf.getvalue())
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:100])

    graph = m.graph
    input_names = [i.name for i in graph.input]
    name_to_a = {n: "@A%d" % k for k, n in enumerate(input_names)}
    init_names = {i.name for i in graph.initializer}

    steps = []
    out_name_to_step = {}
    for n in graph.node:
        inputs = []
        for iname in n.input:
            if iname == "":
                inputs.append(None)
                continue
            if iname in name_to_a:
                inputs.append(name_to_a[iname])
            elif iname in out_name_to_step:
                inputs.append(out_name_to_step[iname])
            else:
                # initializer 输入无法用模板表达
                return None, "含 initializer 输入"

        attrs = []
        for a in n.attribute:
            k, v = attr_value(a)
            if v is None:
                return None, "属性 %s 类型 %s 不可模板化" % (a.name, k)
            attrs.append([a.name, k, v])

        idx = len(steps)
        multi = len(n.output) > 1
        steps.append({
            "op": n.op_type,
            "inputs": inputs,
            "attrs": attrs,
            "nout": len(n.output),
        })
        for j, oname in enumerate(n.output):
            out_name_to_step[oname] = ("#%d.%d" % (idx, j)) if multi \
                else ("#%d" % idx)

    if not steps:
        return None, "无节点"
    return steps, None


def main():
    tpl_path = os.path.join(OUT_DIR, "onnx_op_templates.h")
    supported = set()
    with open(tpl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith('{"') and '", {"' in line:
                supported.add(line.split('"')[1])

    print("官方 symbolic 支持的 aten 算子：%d 个" % len(supported))

    results = {}
    skipped = {}
    ok = 0
    for op in sorted(supported):
        if op not in SPECIAL:
            skipped[op] = "无特例参数（暂未覆盖）"
            continue
        fn_name = op
        if not hasattr(torch, fn_name):
            skipped[op] = "torch 无此函数"
            continue
        try:
            args = SPECIAL[op]
        except Exception as e:
            skipped[op] = "构造参数失败: %s" % e
            continue

        steps, err = export_one(fn_name, args)
        if steps is None:
            skipped[op] = err
            continue
        results[op] = steps
        ok += 1

    print("成功实测：%d 个" % ok)
    print("跳过：%d 个" % len(skipped))

    json_path = os.path.join(HERE, "onnx_op_specs.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False, sort_keys=True)
    print("已写出 %s" % json_path)

    return results, skipped


if __name__ == "__main__":
    main()
