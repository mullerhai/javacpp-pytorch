#!/usr/bin/env python3
"""生成覆盖大量 ONNX 算子的测试模型，并记录参考输出。

这是「算子覆盖度」验证的**真值来源**：
  * 用 Python 的 onnx helper 直接构造模型（覆盖标准算子全集里
    我们的纯 C++ 导入器要支持的那些）；
  * 用 onnxruntime 跑一遍，把输入 / 输出存成 .npz；
  * Java / C++ 侧加载同一个 .onnx，比对数值。

用法：
    python3 scripts/onnx_op_testgen.py --out /tmp/onnx_ops
    python3 scripts/onnx_op_testgen.py --out /tmp/onnx_ops --only Where,Einsum
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

# 默认 opset。优先使用 ONNX 官方最新稳定版本。
OPSET = 21

# Attention 算子（opset 23+）在本机 ORT 1.19.2 没有 kernel，
# 其参考输出改由 scripts/onnx_attention_ref.py 生成。
# build() 会往这里追加待算参考值的用例。
_ATTENTION_REF = []

# onnxruntime 的 opset 上限。
# 旧版 ORT（1.19.2）只到 opset 21；新版本（1.31.x）已经支持
# opset 23/24/25，里面包含了 RMSNormalization、RotaryEmbedding
# 这些 Transformer 算子的官方 kernel。
# 这里按**实际安装的 ORT 版本**动态探测，取 min(schema 上限, 运行时上限)，
# 保证老机器上也不会因为 opset 太高而全盘失败。
ORT_MAX_IR_VERSION = 10


def _detect_ort_max_opset() -> int:
    """探测当前 onnxruntime 真正支持的最高 opset。"""
    import onnxruntime as _ort
    # ORT 1.19 -> 21, 1.20/1.21 -> 21/22, 1.22+ -> 23/24/25
    ver = getattr(_ort, "__version__", "0")
    try:
        major, minor = (int(x) for x in ver.split(".")[:2])
    except Exception:
        major, minor = (1, 19)
    if major > 1:
        guess = 25
    elif minor >= 22:
        guess = 24
    elif minor >= 20:
        guess = 22
    else:
        guess = 21
    # 用一个内置算子实测一下 guess 是否真的可用。
    node = onnx.helper.make_node("Identity", ["X"], ["Y"])
    g = onnx.helper.make_graph(
        [node], "probe",
        [onnx.helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
        [onnx.helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])])
    m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", guess)])
    m.ir_version = ORT_MAX_IR_VERSION
    so = _ort.SessionOptions()
    so.log_severity_level = 3
    try:
        _ort.InferenceSession(m.SerializeToString(), so,
                              providers=["CPUExecutionProvider"])
        return guess
    except Exception:
        return 21


ORT_MAX_OPSET = _detect_ort_max_opset()
# 需要手工指定 opset 的用例（属性风格 vs 输入风格差异较大）。
# 其它用例按 ONNX 官方 schema 自动选取 <= ORT_MAX_OPSET 的最新版本。
OPSETS = {
    "Col2Im": 18,
    "CenterCropPad": 18,
    "ReduceMean": 18,
    "MelWeightMatrix": 17,
    "STFT": 17,
    "NegativeLogLikelihoodLoss": 13,
    "SoftmaxCrossEntropyLoss": 13,
}


ML_OPSET = 3
ML_DOMAIN = "ai.onnx.ml"


def _ml_model(graph, **kwargs):
    """带 ai.onnx.ml 域导入的模型构造。"""
    kwargs.pop("opset_imports", None)
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET),
                       helper.make_opsetid(ML_DOMAIN, ML_OPSET)],
        **kwargs)


def _t(arr: np.ndarray, name: str) -> TensorProto:
    return numpy_helper.from_array(arr, name)


def build(name: str) -> tuple[onnx.ModelProto, dict, list]:
    """返回 (model, feeds, output_names)。"""
    n = helper
    g = None

    if name == "Where":
        x = np.random.randn(3, 4).astype(np.float32)
        y = np.random.randn(3, 4).astype(np.float32)
        c = (np.random.rand(3, 4) > 0.5).astype(np.bool_)
        node = n.make_node("Where", ["cond", "X", "Y"], ["Y_out"])
        graph = n.make_graph([node], "where",
                             [n.make_tensor_value_info("cond", TensorProto.BOOL, [3, 4]),
                              n.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4]),
                              n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])],
                             [n.make_tensor_value_info("Y_out", TensorProto.FLOAT, [3, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"cond": c, "X": x, "Y": y}, ["Y_out"]

    if name == "Det":
        a = np.random.randn(2, 3, 3).astype(np.float32)
        node = n.make_node("Det", ["X"], ["Y"])
        graph = n.make_graph([node], "det",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": a}, ["Y"]

    if name == "Einsum":
        a = np.random.randn(4, 5).astype(np.float32)
        b = np.random.randn(5, 6).astype(np.float32)
        node = n.make_node("Einsum", ["A", "B"], ["Y"], equation="ij,jk->ik")
        graph = n.make_graph([node], "einsum",
                             [n.make_tensor_value_info("A", TensorProto.FLOAT, [4, 5]),
                              n.make_tensor_value_info("B", TensorProto.FLOAT, [5, 6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"A": a, "B": b}, ["Y"]

    if name == "EyeLike":
        x = np.zeros((4, 4), dtype=np.float32)
        node = n.make_node("EyeLike", ["X"], ["Y"], k=1)
        graph = n.make_graph([node], "eyelike",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "EyeLikeK0":
        x = np.zeros((3, 3), dtype=np.float32)
        node = n.make_node("EyeLike", ["X"], ["Y"])
        graph = n.make_graph([node], "eyelike0",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [3, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "GlobalLpPool":
        x = np.random.randn(2, 3, 4, 5).astype(np.float32)
        node = n.make_node("GlobalLpPool", ["X"], ["Y"], p=2)
        graph = n.make_graph([node], "glp",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4, 5])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 1, 1])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "GridSample":
        x = np.random.randn(1, 2, 5, 5).astype(np.float32)
        grid = np.random.uniform(-1, 1, (1, 4, 4, 2)).astype(np.float32)
        node = n.make_node("GridSample", ["X", "grid"], ["Y"],
                           mode="linear", padding_mode="zeros", align_corners=0)
        graph = n.make_graph([node], "gridsample",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 5, 5]),
                              n.make_tensor_value_info("grid", TensorProto.FLOAT, [1, 4, 4, 2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "grid": grid}, ["Y"]

    if name == "AffineGrid":
        theta = np.random.randn(1, 2, 3).astype(np.float32)
        size = np.array([1, 3, 4, 5], dtype=np.int64)
        node = n.make_node("AffineGrid", ["theta", "size"], ["grid"],
                           align_corners=0)
        graph = n.make_graph([node], "affinegrid",
                             [n.make_tensor_value_info("theta", TensorProto.FLOAT, [1, 2, 3]),
                              n.make_tensor_value_info("size", TensorProto.INT64, [4])],
                             [n.make_tensor_value_info("grid", TensorProto.FLOAT, [1, 4, 5, 2])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"theta": theta, "size": size}, ["grid"]

    if name == "BitShift":
        x = np.array([16, 32, 64, 128], dtype=np.uint8)
        y = np.array([1, 1, 2, 3], dtype=np.uint8)
        node = n.make_node("BitShift", ["X", "Y"], ["Z"], direction="RIGHT")
        graph = n.make_graph([node], "bitshift",
                             [n.make_tensor_value_info("X", TensorProto.UINT8, [4]),
                              n.make_tensor_value_info("Y", TensorProto.UINT8, [4])],
                             [n.make_tensor_value_info("Z", TensorProto.UINT8, [4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "Y": y}, ["Z"]

    if name == "HammingWindow":
        size = np.array(8, dtype=np.int64)
        node = n.make_node("HammingWindow", ["size"], ["Y"], periodic=1)
        graph = n.make_graph([node], "hamming",
                             [n.make_tensor_value_info("size", TensorProto.INT64, [])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [8])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"size": size}, ["Y"]

    if name == "HannWindow":
        size = np.array(8, dtype=np.int64)
        node = n.make_node("HannWindow", ["size"], ["Y"], periodic=1)
        graph = n.make_graph([node], "hann",
                             [n.make_tensor_value_info("size", TensorProto.INT64, [])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [8])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"size": size}, ["Y"]

    if name == "BlackmanWindow":
        size = np.array(8, dtype=np.int64)
        node = n.make_node("BlackmanWindow", ["size"], ["Y"], periodic=1)
        graph = n.make_graph([node], "blackman",
                             [n.make_tensor_value_info("size", TensorProto.INT64, [])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [8])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"size": size}, ["Y"]

    if name == "MaxUnpool":
        x = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)
        idx = np.array([0, 2, 8, 10], dtype=np.int64).reshape(1, 1, 2, 2)
        shape = np.array([1, 1, 4, 4], dtype=np.int64)
        node = n.make_node("MaxUnpool", ["X", "I", "shape"], ["Y"],
                           kernel_shape=[2, 2], strides=[2, 2])
        graph = n.make_graph([node], "maxunpool",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 2, 2]),
                              n.make_tensor_value_info("I", TensorProto.INT64, [1, 1, 2, 2]),
                              n.make_tensor_value_info("shape", TensorProto.INT64, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "I": idx, "shape": shape}, ["Y"]

    if name == "Col2Im":
        # ONNX Col2Im（opset 18）语义：
        #   input       : [N, C * prod(block_shape), L]
        #   image_shape : 1-D，仅空间维度 [H, W]
        #   block_shape : 1-D，[H_block, W_block]
        # L = 滑窗块数 = prod(floor((img - pad*(block-1) - 1)/stride) + 1)
        # 取 N=1, C=1, block=2x2, 图像 4x4 -> L = 3*3 = 9, 通道 = C*4 = 4
        x = np.arange(36, dtype=np.float32).reshape(1, 4, 9)
        image_shape = np.array([4, 4], dtype=np.int64)
        block_shape = np.array([2, 2], dtype=np.int64)
        node = n.make_node("Col2Im", ["X", "image_shape", "block_shape"], ["Y"])
        graph = n.make_graph([node], "col2im",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 9]),
                              n.make_tensor_value_info("image_shape", TensorProto.INT64, [2]),
                              n.make_tensor_value_info("block_shape", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "image_shape": image_shape, "block_shape": block_shape}, ["Y"]

    if name == "NegativeLogLikelihoodLoss":
        x = np.log(np.random.uniform(0.1, 1.0, (4, 5))).astype(np.float32)
        target = np.random.randint(0, 5, (4,)).astype(np.int64)
        node = n.make_node("NegativeLogLikelihoodLoss", ["X", "target"], ["loss"],
                           reduction="mean")
        graph = n.make_graph([node], "nll",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 5]),
                              n.make_tensor_value_info("target", TensorProto.INT64, [4])],
                             [n.make_tensor_value_info("loss", TensorProto.FLOAT, [])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "target": target}, ["loss"]

    if name == "SoftmaxCrossEntropyLoss":
        x = np.random.randn(4, 5).astype(np.float32)
        labels = np.random.randint(0, 5, (4,)).astype(np.int64)
        node = n.make_node("SoftmaxCrossEntropyLoss", ["scores", "labels"],
                           ["out", "log_prob"], reduction="mean")
        graph = n.make_graph([node], "scce",
                             [n.make_tensor_value_info("scores", TensorProto.FLOAT, [4, 5]),
                              n.make_tensor_value_info("labels", TensorProto.INT64, [4])],
                             [n.make_tensor_value_info("out", TensorProto.FLOAT, []),
                              n.make_tensor_value_info("log_prob", TensorProto.FLOAT, [4, 5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"scores": x, "labels": labels}, ["out", "log_prob"]

    if name == "Shrink":
        x = np.array([-2.0, -0.3, 0.0, 0.4, 3.0], dtype=np.float32)
        node = n.make_node("Shrink", ["X"], ["Y"], lambd=0.5, bias=0.1)
        graph = n.make_graph([node], "shrink",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [5])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "CenterCropPad":
        # axes=[1,2]，shape 是这 2 个轴的目标长度：[2, 6]
        # 轴1: 3 -> 2 (中心裁剪)；轴2: 4 -> 6 (零填充)
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        shape = np.array([2, 6], dtype=np.int64)
        node = n.make_node("CenterCropPad", ["input_data", "shape"], ["output_data"],
                           axes=[1, 2])
        graph = n.make_graph([node], "ccp",
                             [n.make_tensor_value_info("input_data", TensorProto.FLOAT, [2, 3, 4]),
                              n.make_tensor_value_info("shape", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("output_data", TensorProto.FLOAT, [2, 2, 6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"input_data": x, "shape": shape}, ["output_data"]

    if name == "Scaler":
        x = np.random.randn(4, 3).astype(np.float32)
        node = n.make_node("Scaler", ["X"], ["Y"], offset=[1.0, 2.0, 3.0],
                           scale=[2.0, 4.0, 8.0], domain=ML_DOMAIN)
        graph = n.make_graph([node], "scaler",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 3])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Normalizer":
        x = np.random.randn(4, 3).astype(np.float32)
        node = n.make_node("Normalizer", ["X"], ["Y"], norm="L2", domain=ML_DOMAIN)
        graph = n.make_graph([node], "normalizer",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 3])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "NormalizerMax":
        x = np.random.randn(4, 3).astype(np.float32)
        node = n.make_node("Normalizer", ["X"], ["Y"], norm="MAX", domain=ML_DOMAIN)
        graph = n.make_graph([node], "normalizer_max",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 3])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Binarizer":
        x = np.array([-1.0, 0.5, 1.5], dtype=np.float32)
        node = n.make_node("Binarizer", ["X"], ["Y"], threshold=0.5, domain=ML_DOMAIN)
        graph = n.make_graph([node], "binarizer",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Imputer":
        x = np.array([[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]], dtype=np.float32)
        node = n.make_node("Imputer", ["X"], ["Y"], replaced_value_float=0.0,
                           imputed_value_floats=[9.0], domain=ML_DOMAIN)
        graph = n.make_graph([node], "imputer",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "ArrayFeatureExtractor":
        x = np.random.randn(2, 5).astype(np.float32)
        idx = np.array([0, 2, 4], dtype=np.int64)
        node = n.make_node("ArrayFeatureExtractor", ["X", "Y"], ["Z"], domain=ML_DOMAIN)
        graph = n.make_graph([node], "afe",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 5]),
                              n.make_tensor_value_info("Y", TensorProto.INT64, [3])],
                             [n.make_tensor_value_info("Z", TensorProto.FLOAT, [2, 3])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "Y": idx}, ["Z"]

    if name == "LinearRegressor":
        x = np.random.randn(4, 3).astype(np.float32)
        node = n.make_node("LinearRegressor", ["X"], ["Y"], targets=1,
                           coefficients=[1.0, 2.0, 3.0], intercepts=[0.5],
                           domain=ML_DOMAIN)
        graph = n.make_graph([node], "linreg",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 1])])
        return _ml_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    # ---- 基础算子（回归测试用）----
    if name == "Conv":
        x = np.random.randn(1, 3, 8, 8).astype(np.float32)
        w = np.random.randn(4, 3, 3, 3).astype(np.float32)
        b = np.random.randn(4).astype(np.float32)
        node = n.make_node("Conv", ["X", "W", "B"], ["Y"], kernel_shape=[3, 3],
                           pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1])
        graph = n.make_graph([node], "conv",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8, 8])],
                             initializer=[_t(w, "W"), _t(b, "B")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "MatMul":
        a = np.random.randn(3, 4).astype(np.float32)
        b = np.random.randn(4, 5).astype(np.float32)
        node = n.make_node("MatMul", ["A", "B"], ["Y"])
        graph = n.make_graph([node], "matmul",
                             [n.make_tensor_value_info("A", TensorProto.FLOAT, [3, 4]),
                              n.make_tensor_value_info("B", TensorProto.FLOAT, [4, 5])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"A": a, "B": b}, ["Y"]

    if name == "Softmax":
        x = np.random.randn(2, 4).astype(np.float32)
        node = n.make_node("Softmax", ["X"], ["Y"], axis=-1)
        graph = n.make_graph([node], "softmax",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Gemm":
        a = np.random.randn(3, 4).astype(np.float32)
        b = np.random.randn(5, 4).astype(np.float32)
        c = np.random.randn(5).astype(np.float32)
        node = n.make_node("Gemm", ["A", "B", "C"], ["Y"], alpha=1.0, beta=1.0,
                           transB=1)
        graph = n.make_graph([node], "gemm",
                             [n.make_tensor_value_info("A", TensorProto.FLOAT, [3, 4]),
                              n.make_tensor_value_info("B", TensorProto.FLOAT, [5, 4]),
                              n.make_tensor_value_info("C", TensorProto.FLOAT, [5])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"A": a, "B": b, "C": c}, ["Y"]

    if name == "LayerNormalization":
        x = np.random.randn(2, 3, 4).astype(np.float32)
        s = np.random.randn(4).astype(np.float32)
        b = np.random.randn(4).astype(np.float32)
        node = n.make_node("LayerNormalization", ["X", "scale", "bias"], ["Y"],
                           axis=-1, epsilon=1e-5)
        graph = n.make_graph([node], "ln",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4])],
                             initializer=[_t(s, "scale"), _t(b, "bias")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "LayerNormalization3Out":
        # ONNX 规范要求 LayerNormalization 有 3 个输出：
        # Y / Mean / InvStdDev。ORT 会全部产出。
        # Mean / InvStdDev 的形状是「保留 axis 之前的维度，
        # 归一化维度全变 1」。
        x = np.random.randn(2, 3, 4).astype(np.float32)
        s = np.random.randn(4).astype(np.float32)
        b = np.random.randn(4).astype(np.float32)
        node = n.make_node("LayerNormalization", ["X", "scale", "bias"],
                           ["Y", "Mean", "InvStdDev"], axis=-1, epsilon=1e-5)
        graph = n.make_graph(
            [node], "ln3",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4]),
             n.make_tensor_value_info("Mean", TensorProto.FLOAT, [2, 3, 1]),
             n.make_tensor_value_info("InvStdDev", TensorProto.FLOAT, [2, 3, 1])],
            initializer=[_t(s, "scale"), _t(b, "bias")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 17)]), \
            {"X": x}, ["Y", "Mean", "InvStdDev"]

    if name == "RMSNormalization":
        # RMSNormalization（opset 23）：分母是 RMS（平方均值开根），
        # 没有 bias，不减均值。
        x = np.random.randn(2, 3, 4).astype(np.float32)
        s = np.random.randn(4).astype(np.float32)
        node = n.make_node("RMSNormalization", ["X", "scale"], ["Y"],
                           axis=-1, epsilon=1e-5)
        graph = n.make_graph(
            [node], "rms",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4])],
            initializer=[_t(s, "scale")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 23)]), \
            {"X": x}, ["Y"]

    if name == "RMSNormalizationAxis0":
        # axis=0：归一化轴是 [0, 1, 2]，即对**所有**维度求平方均值。
        x = np.random.randn(2, 3, 4).astype(np.float32)
        s = np.random.randn(1).astype(np.float32)
        node = n.make_node("RMSNormalization", ["X", "scale"], ["Y"],
                           axis=0, epsilon=1e-5)
        graph = n.make_graph(
            [node], "rms0",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4])],
            initializer=[_t(s, "scale")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 23)]), \
            {"X": x}, ["Y"]

    if name == "RotaryEmbedding":
        # RotaryEmbedding（opset 23），4D 输入 (batch, heads, seq, head_size)。
        # 带 position_ids，cos_cache 是 2D (max_pos, head_size/2)。
        rng = np.random.default_rng(0)
        bsz, heads, seq, head = 2, 3, 5, 8
        x = rng.standard_normal((bsz, heads, seq, head)).astype(np.float32)
        cos = rng.standard_normal((seq, head // 2)).astype(np.float32)
        sin = rng.standard_normal((seq, head // 2)).astype(np.float32)
        pos = np.tile(np.arange(seq, dtype=np.int64), (bsz, 1))
        node = n.make_node("RotaryEmbedding",
                           ["X", "cos_cache", "sin_cache", "position_ids"],
                           ["Y"], interleaved=0)
        graph = n.make_graph(
            [node], "rope",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [bsz, heads, seq, head]),
             n.make_tensor_value_info("position_ids", TensorProto.INT64, [bsz, seq])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [bsz, heads, seq, head])],
            initializer=[_t(cos, "cos_cache"), _t(sin, "sin_cache")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 23)]), \
            {"X": x, "position_ids": pos}, ["Y"]

    if name == "RotaryEmbeddingInterleaved":
        # interleaved=1：按偶/奇位交错旋转。
        rng = np.random.default_rng(1)
        bsz, heads, seq, head = 2, 3, 5, 8
        x = rng.standard_normal((bsz, heads, seq, head)).astype(np.float32)
        cos = rng.standard_normal((seq, head // 2)).astype(np.float32)
        sin = rng.standard_normal((seq, head // 2)).astype(np.float32)
        pos = np.tile(np.arange(seq, dtype=np.int64), (bsz, 1))
        node = n.make_node("RotaryEmbedding",
                           ["X", "cos_cache", "sin_cache", "position_ids"],
                           ["Y"], interleaved=1)
        graph = n.make_graph(
            [node], "rope_il",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [bsz, heads, seq, head]),
             n.make_tensor_value_info("position_ids", TensorProto.INT64, [bsz, seq])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [bsz, heads, seq, head])],
            initializer=[_t(cos, "cos_cache"), _t(sin, "sin_cache")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 23)]), \
            {"X": x, "position_ids": pos}, ["Y"]

    if name == "RotaryEmbeddingPartial":
        # rotary_embedding_dim=4：只旋转前 4 维，其余原样保留。
        rng = np.random.default_rng(2)
        bsz, heads, seq, head = 2, 3, 5, 8
        rot = 4
        x = rng.standard_normal((bsz, heads, seq, head)).astype(np.float32)
        cos = rng.standard_normal((seq, rot // 2)).astype(np.float32)
        sin = rng.standard_normal((seq, rot // 2)).astype(np.float32)
        pos = np.tile(np.arange(seq, dtype=np.int64), (bsz, 1))
        node = n.make_node("RotaryEmbedding",
                           ["X", "cos_cache", "sin_cache", "position_ids"],
                           ["Y"], interleaved=0, rotary_embedding_dim=rot)
        graph = n.make_graph(
            [node], "rope_part",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [bsz, heads, seq, head]),
             n.make_tensor_value_info("position_ids", TensorProto.INT64, [bsz, seq])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [bsz, heads, seq, head])],
            initializer=[_t(cos, "cos_cache"), _t(sin, "sin_cache")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 23)]), \
            {"X": x, "position_ids": pos}, ["Y"]

    if name == "RotaryEmbedding3D":
        # 3D 输入 (batch, seq, hidden)，需要 num_heads 属性。
        rng = np.random.default_rng(3)
        bsz, seq, heads, head = 2, 5, 3, 8
        x = rng.standard_normal((bsz, seq, heads * head)).astype(np.float32)
        cos = rng.standard_normal((seq, head // 2)).astype(np.float32)
        sin = rng.standard_normal((seq, head // 2)).astype(np.float32)
        pos = np.tile(np.arange(seq, dtype=np.int64), (bsz, 1))
        node = n.make_node("RotaryEmbedding",
                           ["X", "cos_cache", "sin_cache", "position_ids"],
                           ["Y"], interleaved=0, num_heads=heads)
        graph = n.make_graph(
            [node], "rope3d",
            [n.make_tensor_value_info("X", TensorProto.FLOAT, [bsz, seq, heads * head]),
             n.make_tensor_value_info("position_ids", TensorProto.INT64, [bsz, seq])],
            [n.make_tensor_value_info("Y", TensorProto.FLOAT, [bsz, seq, heads * head])],
            initializer=[_t(cos, "cos_cache"), _t(sin, "sin_cache")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", 23)]), \
            {"X": x, "position_ids": pos}, ["Y"]

    if name == "Reshape":
        x = np.random.randn(2, 3, 4).astype(np.float32)
        shape = np.array([6, 4], dtype=np.int64)
        node = n.make_node("Reshape", ["X", "shape"], ["Y"])
        graph = n.make_graph([node], "reshape",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4]),
                              n.make_tensor_value_info("shape", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "shape": shape}, ["Y"]

    if name == "Transpose":
        x = np.random.randn(2, 3, 4).astype(np.float32)
        node = n.make_node("Transpose", ["X"], ["Y"], perm=[2, 0, 1])
        graph = n.make_graph([node], "transpose",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 2, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Split":
        x = np.random.randn(2, 6).astype(np.float32)
        node = n.make_node("Split", ["X"], ["Y1", "Y2"], axis=1, num_outputs=2)
        graph = n.make_graph([node], "split",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 6])],
                             [n.make_tensor_value_info("Y1", TensorProto.FLOAT, [2, 3]),
                              n.make_tensor_value_info("Y2", TensorProto.FLOAT, [2, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y1", "Y2"]

    if name == "TopK":
        x = np.random.randn(2, 5).astype(np.float32)
        k = np.array([2], dtype=np.int64)
        node = n.make_node("TopK", ["X", "k"], ["values", "indices"], axis=-1)
        graph = n.make_graph([node], "topk",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 5]),
                              n.make_tensor_value_info("k", TensorProto.INT64, [1])],
                             [n.make_tensor_value_info("values", TensorProto.FLOAT, [2, 2]),
                              n.make_tensor_value_info("indices", TensorProto.INT64, [2, 2])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "k": k}, ["values", "indices"]

    if name == "Gather":
        x = np.random.randn(4, 3).astype(np.float32)
        idx = np.array([0, 2], dtype=np.int64)
        node = n.make_node("Gather", ["X", "indices"], ["Y"], axis=0)
        graph = n.make_graph([node], "gather",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 3]),
                              n.make_tensor_value_info("indices", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "indices": idx}, ["Y"]

    if name == "Concat":
        a = np.random.randn(2, 3).astype(np.float32)
        b = np.random.randn(2, 4).astype(np.float32)
        node = n.make_node("Concat", ["A", "B"], ["Y"], axis=1)
        graph = n.make_graph([node], "concat",
                             [n.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3]),
                              n.make_tensor_value_info("B", TensorProto.FLOAT, [2, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 7])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"A": a, "B": b}, ["Y"]

    if name == "AveragePool":
        x = np.random.randn(1, 2, 8, 8).astype(np.float32)
        node = n.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[2, 2],
                           strides=[2, 2])
        graph = n.make_graph([node], "avgpool",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 8, 8])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "MaxPool":
        x = np.random.randn(1, 2, 8, 8).astype(np.float32)
        node = n.make_node("MaxPool", ["X"], ["Y", "indices"], kernel_shape=[2, 2],
                           strides=[2, 2])
        graph = n.make_graph([node], "maxpool",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 8, 8])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 4, 4]),
                              n.make_tensor_value_info("indices", TensorProto.INT64, [1, 2, 4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y", "indices"]

    if name == "BatchNormalization":
        x = np.random.randn(2, 3, 4, 4).astype(np.float32)
        sc = np.random.randn(3).astype(np.float32)
        bi = np.random.randn(3).astype(np.float32)
        me = np.random.randn(3).astype(np.float32)
        va = np.abs(np.random.randn(3)).astype(np.float32) + 1.0
        node = n.make_node("BatchNormalization", ["X", "scale", "B", "mean", "var"],
                           ["Y"], epsilon=1e-5)
        graph = n.make_graph([node], "bn",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4, 4])],
                             initializer=[_t(sc, "scale"), _t(bi, "B"),
                                          _t(me, "mean"), _t(va, "var")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "OneHot":
        # opset >= 9: OneHot(indices, depth, values)
        x = np.array([0, 2, 1], dtype=np.int64)
        depth = np.array(3, dtype=np.int64)
        values = np.array([0.0, 1.0], dtype=np.float32)
        node = n.make_node("OneHot", ["X", "depth", "values"], ["Y"], axis=-1)
        graph = n.make_graph([node], "onehot",
                             [n.make_tensor_value_info("X", TensorProto.INT64, [3]),
                              n.make_tensor_value_info("depth", TensorProto.INT64, []),
                              n.make_tensor_value_info("values", TensorProto.FLOAT, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "depth": depth, "values": values}, ["Y"]

    if name == "Clip":
        # opset >= 11: Clip(X, min, max)，min/max 是输入张量
        x = np.random.randn(10).astype(np.float32)
        node = n.make_node("Clip", ["X", "lo", "hi"], ["Y"])
        graph = n.make_graph([node], "clip",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [10]),
                              n.make_tensor_value_info("lo", TensorProto.FLOAT, []),
                              n.make_tensor_value_info("hi", TensorProto.FLOAT, [])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [10])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "lo": np.array(-0.5, dtype=np.float32),
             "hi": np.array(0.5, dtype=np.float32)}, ["Y"]

    if name == "Sigmoid":
        x = np.random.randn(6).astype(np.float32)
        node = n.make_node("Sigmoid", ["X"], ["Y"])
        graph = n.make_graph([node], "sigmoid",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "ReduceMean":
        x = np.random.randn(2, 3, 4).astype(np.float32)
        axes = np.array([1], dtype=np.int64)
        node = n.make_node("ReduceMean", ["X", "axes"], ["Y"], keepdims=1)
        graph = n.make_graph([node], "rmean",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4]),
                              n.make_tensor_value_info("axes", TensorProto.INT64, [1])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 1, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "axes": axes}, ["Y"]

    if name == "Pad":
        x = np.random.randn(2, 3).astype(np.float32)
        pads = np.array([0, 1, 0, 1], dtype=np.int64)
        node = n.make_node("Pad", ["X", "pads"], ["Y"], mode="constant")
        graph = n.make_graph([node], "pad",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3]),
                              n.make_tensor_value_info("pads", TensorProto.INT64, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "pads": pads}, ["Y"]

    if name == "Squeeze":
        x = np.random.randn(1, 3, 1, 4).astype(np.float32)
        axes = np.array([0, 2], dtype=np.int64)
        node = n.make_node("Squeeze", ["X", "axes"], ["Y"])
        graph = n.make_graph([node], "squeeze",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 1, 4]),
                              n.make_tensor_value_info("axes", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "axes": axes}, ["Y"]

    if name == "Unsqueeze":
        x = np.random.randn(3, 4).astype(np.float32)
        axes = np.array([0], dtype=np.int64)
        node = n.make_node("Unsqueeze", ["X", "axes"], ["Y"])
        graph = n.make_graph([node], "unsqueeze",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4]),
                              n.make_tensor_value_info("axes", TensorProto.INT64, [1])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "axes": axes}, ["Y"]

    if name.startswith("Attention"):
        # ONNX Attention 是 opset 23 才进入标准的算子，本机 ORT 1.19.2
        # 没有它的 kernel，因此参考输出由 scripts/onnx_attention_ref.py
        # （复刻官方 ONNX reference implementation）生成。
        #
        # 覆盖维度：
        #   * 4D / 3D 输入
        #   * attn_mask：bool / float / 广播形状
        #   * is_causal
        #   * GQA（q_num_heads != kv_num_heads）
        #   * scale / softcap / 窗口
        #   * past_key 缓存
        suffix = name[len("Attention"):]
        bsz, q_heads, kv_heads = 2, 4, 4
        q_len, kv_len, head_dim = 8, 8, 16
        rank3 = "3D" in suffix
        use_bool_mask = "BoolMask" in suffix
        use_float_mask = "FloatMask" in suffix
        causal = "Causal" in suffix
        gqa = "GQA" in suffix
        custom_scale = "Scale" in suffix
        softcap = "Softcap" in suffix
        window = "Window" in suffix
        use_past = "Past" in suffix
        qk_mode = 3 if "QkOut" in suffix else 0

        if gqa:
            kv_heads = 2
        past_len = 4 if use_past else 0
        total_kv_len = kv_len + past_len

        np.random.seed(20240202)
        if rank3:
            q = np.random.randn(bsz, q_len, q_heads * head_dim).astype(np.float32)
            k = np.random.randn(bsz, kv_len, kv_heads * head_dim).astype(np.float32)
            v = np.random.randn(bsz, kv_len, kv_heads * head_dim).astype(np.float32)
            q_info = n.make_tensor_value_info("Q", TensorProto.FLOAT,
                                              [bsz, q_len, q_heads * head_dim])
            k_info = n.make_tensor_value_info("K", TensorProto.FLOAT,
                                              [bsz, kv_len, kv_heads * head_dim])
            v_info = n.make_tensor_value_info("V", TensorProto.FLOAT,
                                              [bsz, kv_len, kv_heads * head_dim])
        else:
            q = np.random.randn(bsz, q_heads, q_len, head_dim).astype(np.float32)
            k = np.random.randn(bsz, kv_heads, kv_len, head_dim).astype(np.float32)
            v = np.random.randn(bsz, kv_heads, kv_len, head_dim).astype(np.float32)
            q_info = n.make_tensor_value_info("Q", TensorProto.FLOAT,
                                              [bsz, q_heads, q_len, head_dim])
            k_info = n.make_tensor_value_info("K", TensorProto.FLOAT,
                                              [bsz, kv_heads, kv_len, head_dim])
            v_info = n.make_tensor_value_info("V", TensorProto.FLOAT,
                                              [bsz, kv_heads, kv_len, head_dim])

        inputs = [q_info, k_info, v_info]
        feeds = {"Q": q, "K": k, "V": v}
        node_inputs = ["Q", "K", "V"]
        attrs = {}

        if use_bool_mask or use_float_mask:
            mask = np.random.rand(bsz, 1, q_len, total_kv_len) > 0.3
            if use_float_mask:
                mask = np.where(mask, 0.0, -10000.0).astype(np.float32)
            inputs.append(n.make_tensor_value_info("mask", TensorProto.BOOL if
                                                   use_bool_mask else
                                                   TensorProto.FLOAT,
                                                   [bsz, 1, q_len, total_kv_len]))
            feeds["mask"] = mask
            node_inputs.append("mask")

        if causal:
            attrs["is_causal"] = 1
        if rank3:
            attrs["q_num_heads"] = q_heads
            attrs["kv_num_heads"] = kv_heads
        if custom_scale:
            attrs["scale"] = 0.25
        if softcap:
            attrs["softcap"] = 5.0
        if window:
            attrs["left_window_size"] = 3
            attrs["right_window_size"] = 2
        if qk_mode:
            attrs["qk_matmul_output_mode"] = qk_mode

        if use_past:
            past_k = np.random.randn(bsz, kv_heads, 4, head_dim).astype(np.float32)
            past_v = np.random.randn(bsz, kv_heads, 4, head_dim).astype(np.float32)
            if rank3:
                past_k = past_k.transpose(0, 2, 1, 3).reshape(
                    bsz, 4, kv_heads * head_dim)
                past_v = past_v.transpose(0, 2, 1, 3).reshape(
                    bsz, 4, kv_heads * head_dim)
            inputs.append(n.make_tensor_value_info(
                "past_key", TensorProto.FLOAT,
                [bsz, 4, kv_heads * head_dim] if rank3
                else [bsz, kv_heads, 4, head_dim]))
            inputs.append(n.make_tensor_value_info(
                "past_value", TensorProto.FLOAT,
                [bsz, 4, kv_heads * head_dim] if rank3
                else [bsz, kv_heads, 4, head_dim]))
            feeds["past_key"] = past_k
            feeds["past_value"] = past_v
            # ONNX 的可选输入必须用空字符串占位，否则位置会错位：
            # Attention 的输入顺序是
            #   Q, K, V, attn_mask, past_key, past_value, nonpad_kv_seqlen
            # 没有 attn_mask 时必须补 ""。
            while len(node_inputs) < 4:
                node_inputs.append("")
            node_inputs += ["past_key", "past_value"]

        outs = ["Y"]
        if qk_mode:
            outs.append("qk_matmul_output")
        node = n.make_node("Attention", node_inputs, outs, **attrs)

        if rank3:
            y_shape = [bsz, q_len, q_heads * head_dim]
        else:
            y_shape = [bsz, q_heads, q_len, head_dim]
        graph_outputs = [n.make_tensor_value_info("Y", TensorProto.FLOAT, y_shape)]
        if qk_mode:
            graph_outputs.append(n.make_tensor_value_info(
                "qk_matmul_output", TensorProto.FLOAT, y_shape))
        graph = n.make_graph([node], "attn", inputs, graph_outputs)
        # Attention-23 需要 opset >= 23。
        model = n.make_model(graph, opset_imports=[n.make_opsetid("", 23)])
        model.ir_version = 10
        # 参考输出用 Python reference 生成（ORT 1.19.2 不支持该算子）。
        _ATTENTION_REF.append({"model": model, "feeds": feeds, "outs": outs,
                               "kwargs": {
                                   "is_causal": bool(causal),
                                   "q_num_heads": q_heads if rank3 else None,
                                   "kv_num_heads": kv_heads if rank3 else None,
                                   "scale": 0.25 if custom_scale else None,
                                   "softcap": 5.0 if softcap else None,
                                   "left_window_size": 3 if window else -1,
                                   "right_window_size": 2 if window else -1,
                                   "qk_matmul_output_mode": qk_mode,
                               }})
        return model, feeds, outs

    if name == "Mish":
        x = np.random.randn(6).astype(np.float32)
        node = n.make_node("Mish", ["X"], ["Y"])
        graph = n.make_graph([node], "mish",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Gelu":
        x = np.random.randn(6).astype(np.float32)
        node = n.make_node("Gelu", ["X"], ["Y"])
        graph = n.make_graph([node], "gelu",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Elu":
        x = np.random.randn(6).astype(np.float32)
        node = n.make_node("Elu", ["X"], ["Y"], alpha=1.0)
        graph = n.make_graph([node], "elu",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "LeakyRelu":
        x = np.random.randn(6).astype(np.float32)
        node = n.make_node("LeakyRelu", ["X"], ["Y"], alpha=0.1)
        graph = n.make_graph([node], "lrelu",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "PRelu":
        x = np.random.randn(3, 4).astype(np.float32)
        w = np.random.randn(4).astype(np.float32)
        node = n.make_node("PRelu", ["X", "slope"], ["Y"])
        graph = n.make_graph([node], "prelu",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4]),
                              n.make_tensor_value_info("slope", TensorProto.FLOAT, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "slope": w}, ["Y"]

    if name == "HardSigmoid":
        x = np.random.randn(6).astype(np.float32)
        node = n.make_node("HardSigmoid", ["X"], ["Y"], alpha=0.2, beta=0.5)
        graph = n.make_graph([node], "hardsigmoid",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Expand":
        x = np.random.randn(1, 3).astype(np.float32)
        shape = np.array([2, 3], dtype=np.int64)
        node = n.make_node("Expand", ["X", "shape"], ["Y"])
        graph = n.make_graph([node], "expand",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3]),
                              n.make_tensor_value_info("shape", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "shape": shape}, ["Y"]

    if name == "Tile":
        x = np.random.randn(2, 3).astype(np.float32)
        repeats = np.array([2, 1], dtype=np.int64)
        node = n.make_node("Tile", ["X", "repeats"], ["Y"])
        graph = n.make_graph([node], "tile",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3]),
                              n.make_tensor_value_info("repeats", TensorProto.INT64, [2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "repeats": repeats}, ["Y"]

    if name == "Identity":
        x = np.random.randn(4).astype(np.float32)
        node = n.make_node("Identity", ["X"], ["Y"])
        graph = n.make_graph([node], "identity",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "CumSum":
        # opset >= 11: CumSum(X, axis)
        x = np.random.randn(5).astype(np.float32)
        node = n.make_node("CumSum", ["X", "axis"], ["Y"])
        graph = n.make_graph([node], "cumsum",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [5]),
                              n.make_tensor_value_info("axis", TensorProto.INT64, [])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "axis": np.array(0, dtype=np.int64)}, ["Y"]

    if name == "NonZero":
        x = np.array([[0, 1], [2, 0]], dtype=np.float32)
        node = n.make_node("NonZero", ["X"], ["Y"])
        graph = n.make_graph([node], "nonzero",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 2])],
                             [n.make_tensor_value_info("Y", TensorProto.INT64, [2, 2])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Range":
        start = np.array(0.0, dtype=np.float32)
        limit = np.array(5.0, dtype=np.float32)
        delta = np.array(1.0, dtype=np.float32)
        node = n.make_node("Range", ["start", "limit", "delta"], ["Y"])
        graph = n.make_graph([node], "range",
                             [n.make_tensor_value_info("start", TensorProto.FLOAT, []),
                              n.make_tensor_value_info("limit", TensorProto.FLOAT, []),
                              n.make_tensor_value_info("delta", TensorProto.FLOAT, [])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [5])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"start": start, "limit": limit, "delta": delta}, ["Y"]

    if name == "Trilu":
        x = np.random.randn(4, 4).astype(np.float32)
        node = n.make_node("Trilu", ["X"], ["Y"], upper=1)
        graph = n.make_graph([node], "trilu",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "ArgMax":
        x = np.random.randn(3, 5).astype(np.float32)
        node = n.make_node("ArgMax", ["X"], ["Y"], axis=1)
        graph = n.make_graph([node], "argmax",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [3, 5])],
                             [n.make_tensor_value_info("Y", TensorProto.INT64, [3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "ScatterND":
        data = np.zeros((3, 3), dtype=np.float32)
        idx = np.array([[0], [2]], dtype=np.int64)
        upd = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        node = n.make_node("ScatterND", ["data", "indices", "updates"], ["Y"])
        graph = n.make_graph([node], "scatternd",
                             [n.make_tensor_value_info("data", TensorProto.FLOAT, [3, 3]),
                              n.make_tensor_value_info("indices", TensorProto.INT64, [2, 1]),
                              n.make_tensor_value_info("updates", TensorProto.FLOAT, [2, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"data": data, "indices": idx, "updates": upd}, ["Y"]

    if name == "Cast":
        x = np.random.randn(4).astype(np.float32)
        node = n.make_node("Cast", ["X"], ["Y"], to=7)
        graph = n.make_graph([node], "cast",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.INT64, [4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Flatten":
        x = np.random.randn(2, 3, 4).astype(np.float32)
        node = n.make_node("Flatten", ["X"], ["Y"], axis=1)
        graph = n.make_graph([node], "flatten",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 12])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "GroupNormalization":
        x = np.random.randn(1, 4, 8, 8).astype(np.float32)
        sc = np.random.randn(4).astype(np.float32)
        bi = np.random.randn(4).astype(np.float32)
        node = n.make_node("GroupNormalization", ["X", "scale", "bias"], ["Y"],
                           num_groups=2, epsilon=1e-5)
        graph = n.make_graph([node], "gn",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8, 8])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8, 8])],
                             initializer=[_t(sc, "scale"), _t(bi, "bias")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "InstanceNormalization":
        x = np.random.randn(2, 3, 8, 8).astype(np.float32)
        sc = np.random.randn(3).astype(np.float32)
        bi = np.random.randn(3).astype(np.float32)
        node = n.make_node("InstanceNormalization", ["X", "scale", "bias"], ["Y"],
                           epsilon=1e-5)
        graph = n.make_graph([node], "in",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 8, 8])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 8, 8])],
                             initializer=[_t(sc, "scale"), _t(bi, "bias")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Resize":
        # opset 19+: Resize(X, roi, scales[, sizes])，scales/sizes 只能给一个
        x = np.random.randn(1, 1, 4, 4).astype(np.float32)
        roi = np.array([], dtype=np.float32)
        scales = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
        node = n.make_node("Resize", ["X", "roi", "scales"], ["Y"],
                           mode="nearest", coordinate_transformation_mode="asymmetric",
                           nearest_mode="floor")
        graph = n.make_graph([node], "resize",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4]),
                              n.make_tensor_value_info("roi", TensorProto.FLOAT, [0]),
                              n.make_tensor_value_info("scales", TensorProto.FLOAT, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 8, 8])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "roi": roi, "scales": scales}, ["Y"]

    if name == "Upsample":
        x = np.random.randn(1, 1, 4, 4).astype(np.float32)
        scales = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
        node = n.make_node("Upsample", ["X", "scales"], ["Y"], mode="nearest")
        graph = n.make_graph([node], "upsample",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4]),
                              n.make_tensor_value_info("scales", TensorProto.FLOAT, [4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 8, 8])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x, "scales": scales}, ["Y"]

    if name == "GlobalAveragePool":
        x = np.random.randn(2, 3, 4, 4).astype(np.float32)
        node = n.make_node("GlobalAveragePool", ["X"], ["Y"])
        graph = n.make_graph([node], "gap",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 1, 1])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "Mean":
        a = np.random.randn(2, 3).astype(np.float32)
        b = np.random.randn(2, 3).astype(np.float32)
        node = n.make_node("Mean", ["A", "B"], ["Y"])
        graph = n.make_graph([node], "mean",
                             [n.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3]),
                              n.make_tensor_value_info("B", TensorProto.FLOAT, [2, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"A": a, "B": b}, ["Y"]

    if name == "Sum":
        a = np.random.randn(2, 3).astype(np.float32)
        b = np.random.randn(2, 3).astype(np.float32)
        node = n.make_node("Sum", ["A", "B"], ["Y"])
        graph = n.make_graph([node], "sum",
                             [n.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3]),
                              n.make_tensor_value_info("B", TensorProto.FLOAT, [2, 3])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"A": a, "B": b}, ["Y"]

    if name == "Hardmax":
        x = np.random.randn(2, 4).astype(np.float32)
        node = n.make_node("Hardmax", ["X"], ["Y"], axis=-1)
        graph = n.make_graph([node], "hardmax",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "LogSoftmax":
        x = np.random.randn(2, 4).astype(np.float32)
        node = n.make_node("LogSoftmax", ["X"], ["Y"], axis=-1)
        graph = n.make_graph([node], "logsoftmax",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "ConvTranspose":
        x = np.random.randn(1, 3, 4, 4).astype(np.float32)
        w = np.random.randn(3, 4, 3, 3).astype(np.float32)
        node = n.make_node("ConvTranspose", ["X", "W"], ["Y"], kernel_shape=[3, 3],
                           pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1],
                           output_padding=[0, 0], group=1)
        graph = n.make_graph([node], "convt",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 4, 4])],
                             initializer=[_t(w, "W")])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "ScatterElements":
        data = np.zeros((3, 4), dtype=np.float32)
        idx = np.array([[0, 1, 2, 3]], dtype=np.int64)
        upd = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        node = n.make_node("ScatterElements", ["data", "indices", "updates"], ["Y"],
                           axis=1)
        graph = n.make_graph([node], "scatterelem",
                             [n.make_tensor_value_info("data", TensorProto.FLOAT, [3, 4]),
                              n.make_tensor_value_info("indices", TensorProto.INT64, [1, 4]),
                              n.make_tensor_value_info("updates", TensorProto.FLOAT, [1, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"data": data, "indices": idx, "updates": upd}, ["Y"]

    if name == "DepthToSpace":
        x = np.random.randn(1, 4, 2, 2).astype(np.float32)
        node = n.make_node("DepthToSpace", ["X"], ["Y"], blocksize=2, mode="DCR")
        graph = n.make_graph([node], "d2s",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 2, 2])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 4, 4])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "SpaceToDepth":
        x = np.random.randn(1, 1, 4, 4).astype(np.float32)
        node = n.make_node("SpaceToDepth", ["X"], ["Y"], blocksize=2)
        graph = n.make_graph([node], "s2d",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 2, 2])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    if name == "LpPool":
        x = np.random.randn(1, 2, 4, 4).astype(np.float32)
        node = n.make_node("LpPool", ["X"], ["Y"], kernel_shape=[2, 2], p=2)
        graph = n.make_graph([node], "lppool",
                             [n.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 4, 4])],
                             [n.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 2, 2])])
        return n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)]), \
            {"X": x}, ["Y"]

    # ---- RNN 系列 ----
    #
    # LSTM / GRU / RNN 的 ONNX 权重布局与 ATen 完全不同（gate 顺序、
    # bias 的 Wb/Rb 拆分都不同），这里生成覆盖各种属性的模型，
    # 用来验证 C++ 导入器的权重重组逻辑。
    if name.startswith(("LSTM", "GRU", "RNN")):
        # 名字后缀：Fwd / Rev / Bi / Clip / Lbr / SeqLens / Peephole
        suffix = name[len("LSTM"):] if name.startswith("LSTM") else \
            name[len("GRU"):] if name.startswith("GRU") else name[len("RNN"):]
        base = ("LSTM" if name.startswith("LSTM")
                else "GRU" if name.startswith("GRU") else "RNN")
        n_gates = {"LSTM": 4, "GRU": 3, "RNN": 1}[base]
        seq, batch, ins, hid = 5, 3, 4, 6
        direction = ("reverse" if suffix.startswith("Rev")
                     else "bidirectional" if suffix.startswith("Bi")
                     else "forward")
        nd = 2 if direction == "bidirectional" else 1
        has_clip = "Clip" in suffix
        lbr = 1 if "Lbr" in suffix else 0
        use_seqlens = "SeqLens" in suffix
        use_peephole = "Peephole" in suffix

        np.random.seed(20240101)
        W = np.random.randn(nd, n_gates * hid, ins).astype(np.float32)
        R = np.random.randn(nd, n_gates * hid, hid).astype(np.float32)
        B = np.random.randn(nd, 2 * n_gates * hid).astype(np.float32)
        X = np.random.randn(seq, batch, ins).astype(np.float32)
        init_h = np.random.randn(nd, batch, hid).astype(np.float32)
        init_c = np.random.randn(nd, batch, hid).astype(np.float32)
        P = np.random.randn(nd, 3 * hid).astype(np.float32)
        if use_seqlens:
            seq_lens = np.array([2, seq, 3], dtype=np.int32)
        else:
            seq_lens = np.array([seq] * batch, dtype=np.int32)

        # sequence_lens / initial_h / initial_c 都是可选输入。
        # ONNX 用空字符串表示「省略的可选输入」，这样后面的位置不会错位。
        # 只有需要覆盖对应语义的用例才提供它们，这样能同时验证
        # 「可选输入缺省」与「变长序列」两条路径。
        args = ["X", "W", "R", "B"]
        inits = [n.make_tensor_value_info("X", TensorProto.FLOAT, [seq, batch, ins])]
        if use_seqlens:
            args.append("sequence_lens")
            inits.append(n.make_tensor_value_info("sequence_lens",
                                                  TensorProto.INT32, [batch]))
        else:
            args.append("")
        args.append("initial_h")
        inits.append(n.make_tensor_value_info("initial_h", TensorProto.FLOAT,
                                              [nd, batch, hid]))
        outs = ["Y", "Y_h"]
        if base == "LSTM":
            args.append("initial_c")
            inits.append(n.make_tensor_value_info("initial_c", TensorProto.FLOAT,
                                                  [nd, batch, hid]))
            outs.append("Y_c")
        if use_peephole:
            args.append("P")
            inits.append(n.make_tensor_value_info("P", TensorProto.FLOAT,
                                                  [nd, 3 * hid]))
        kw = dict(direction=direction, hidden_size=hid)
        if has_clip:
            kw["clip"] = 0.5
        if base == "GRU":
            kw["linear_before_reset"] = lbr
        node = n.make_node(base, args, outs, **kw)
        graph = n.make_graph(
            [node], base.lower(),
            inits,
            [n.make_tensor_value_info("Y", TensorProto.FLOAT,
                                      [seq, nd, batch, hid]),
             n.make_tensor_value_info("Y_h", TensorProto.FLOAT,
                                      [nd, batch, hid])] +
            ([n.make_tensor_value_info("Y_c", TensorProto.FLOAT,
                                       [nd, batch, hid])]
             if base == "LSTM" else []),
            initializer=[n.make_tensor("W", TensorProto.FLOAT, list(W.shape),
                                       W.flatten()),
                         n.make_tensor("R", TensorProto.FLOAT, list(R.shape),
                                       R.flatten()),
                         n.make_tensor("B", TensorProto.FLOAT, list(B.shape),
                                       B.flatten())] +
            ([n.make_tensor("P", TensorProto.FLOAT, list(P.shape), P.flatten())]
             if use_peephole else []))
        model = n.make_model(graph, opset_imports=[n.make_opsetid("", OPSET)])
        feeds = {"X": X, "initial_h": init_h}
        if use_seqlens:
            feeds["sequence_lens"] = seq_lens
        if base == "LSTM":
            feeds["initial_c"] = init_c
        if use_peephole:
            feeds["P"] = P
        return model, feeds, outs

    return None, None, None


ALL_CASES = [
    "Where", "Det", "Einsum", "EyeLike", "EyeLikeK0", "GlobalLpPool",
    "GridSample", "AffineGrid", "BitShift", "HammingWindow", "HannWindow",
    "BlackmanWindow", "MaxUnpool", "Col2Im", "NegativeLogLikelihoodLoss",
    "SoftmaxCrossEntropyLoss", "Shrink", "CenterCropPad", "Scaler",
    "Normalizer", "NormalizerMax", "Binarizer", "Imputer",
    "ArrayFeatureExtractor", "LinearRegressor",
    # 基础算子回归
    "Conv", "MatMul", "Softmax", "Gemm", "LayerNormalization", "Reshape",
    # Transformer 归一化 / 位置编码（opset 17 / 23）
    "LayerNormalization3Out", "RMSNormalization", "RMSNormalizationAxis0",
    "RotaryEmbedding", "RotaryEmbeddingInterleaved",
    "RotaryEmbeddingPartial", "RotaryEmbedding3D",
    "Transpose", "Split", "TopK", "Gather", "Concat", "AveragePool",
    "MaxPool", "BatchNormalization", "OneHot", "Clip", "Sigmoid",
    "ReduceMean", "Pad", "Squeeze", "Unsqueeze", "Attention", "Mish",
    "Gelu", "Elu", "LeakyRelu", "PRelu", "HardSigmoid", "Expand", "Tile",
    "Identity", "CumSum", "NonZero", "Range", "Trilu", "ArgMax", "ScatterND",
    "Cast", "Flatten", "GroupNormalization", "InstanceNormalization", "Resize",
    "Upsample", "GlobalAveragePool", "Mean", "Sum", "Hardmax", "LogSoftmax",
    "ConvTranspose", "ScatterElements", "DepthToSpace", "SpaceToDepth",
    "LpPool",
    # Attention 系列（opset 23+，用 Python reference 生成参考值）
    "Attention", "Attention3D", "AttentionBoolMask", "AttentionFloatMask",
    "AttentionCausal", "Attention3DCausal", "AttentionGQA", "Attention3DGQA",
    "AttentionScale", "AttentionSoftcap", "AttentionWindow",
    "AttentionCausalWindow", "AttentionPast", "AttentionCausalPast",
    "AttentionGQAQkOut", "Attention3DFloatMask",
    # RNN 系列
    "LSTMFwd", "LSTMRev", "LSTMBi", "LSTMClip", "LSTMBiClip", "LSTMSeqLens",
    "LSTMPeephole", "GRUFwd", "GRURev", "GRUBi", "GRUClip", "GRUBiClip",
    "GRULbr", "GRUBiLbr", "GRUSeqLens", "RNNFwd", "RNNRev", "RNNBi",
    "RNNClip", "RNNSeqLens",
]



def _resolve_opset(model, default: int, max_supported: int = ORT_MAX_OPSET) -> int:
    """按 ONNX 官方 schema 的 since_version 选择可用到的最高 opset。

    onnxruntime 1.31 官方支持到 opset 25，因此这里把每个算子的
    最新可用版本裁剪到 max_supported。
    """
    versions = [default]
    for node in model.graph.node:
        domain = node.domain or ""
        cands = [s.since_version for s in onnx.defs.get_all_schemas_with_history()
                 if s.name == node.op_type and s.domain == domain
                 and s.since_version <= max_supported]
        if cands:
            versions.append(max(cands))
    return max(versions)


def _pick_opset(model, default: int):
    """为模型选出 onnxruntime 真正实现得了的最高 opset。

    onnx 的 schema 列表会领先于 onnxruntime 的实际 kernel 实现
    （例如 GlobalLpPool 在 opset 22 换了新语义但 ORT 还没跟进，
    Attention 需要 opset 23+），所以这里用真实模型逐个 opset 实测，
    而不只看 schema 表。
    """
    so = ort.SessionOptions()
    so.log_severity_level = 3
    candidates = set()
    for node in model.graph.node:
        domain = node.domain or ""
        for s in onnx.defs.get_all_schemas_with_history():
            if s.name == node.op_type and s.domain == domain \
                    and s.since_version <= ORT_MAX_OPSET:
                candidates.add(s.since_version)
    candidates.add(default)
    # 从高到低试，第一个能被 ORT 加载的就是最好的版本。
    for v in sorted(candidates, reverse=True):
        model.opset_import[0].version = v
        try:
            ort.InferenceSession(model.SerializeToString(), so,
                                 providers=["CPUExecutionProvider"])
            return v
        except Exception:
            continue
    model.opset_import[0].version = default
    return default


def _write_flat(path: str, feeds: dict, outs: list, ref: list) -> None:
    """写一个简单的扁平二进制格式，供 C++ 校验程序读取。

    布局（小端）：
        magic  "ONNXREF\\0"          8 字节
        u32    n_inputs
        u32    n_outputs
        重复 n_inputs 次：
            u32 name_len, name 字节
            u32 dtype            (1=float32, 2=float64, 3=int64, 4=int32, 5=bool, 6=float16)
            u32 ndim
            i64 dim[ndim]
            原始数据（行主序，C 序）
        重复 n_outputs 次：
            u32 name_len, name 字节
            u32 dtype, u32 ndim, i64 dim[ndim], 原始数据
    """
    DTYPES = {
        np.dtype(np.float32): 1, np.dtype(np.float64): 2,
        np.dtype(np.int64): 3, np.dtype(np.int32): 4,
        np.dtype(np.bool_): 5, np.dtype(np.float16): 6,
        np.dtype(np.uint8): 7, np.dtype(np.int8): 8,
        np.dtype(np.uint16): 9, np.dtype(np.int16): 10,
        np.dtype(np.uint32): 11, np.dtype(np.uint64): 12,
    }

    def put_tensor(f, name, arr):
        # 注意：不能直接用 np.ascontiguousarray —— 它会把 **0 维**数组
        # 提升成 1 维 (1,)，导致 C++ 侧读到的形状和 ORT 的真实输出不一致
        # （例如 NLLLoss 的标量输出会被记成 shape=[1]）。
        # 这里显式处理：0 维保持 0 维，其余情况再 ascontiguousarray。
        a = np.asarray(arr)
        if a.ndim > 0:
            a = np.ascontiguousarray(a)
        else:
            a = a.reshape(())
        nb = name.encode("utf-8")
        f.write(struct.pack("<I", len(nb)))
        f.write(nb)
        f.write(struct.pack("<I", DTYPES[a.dtype]))
        f.write(struct.pack("<I", a.ndim))
        for d in a.shape:
            f.write(struct.pack("<q", int(d)))
        f.write(a.tobytes(order="C"))

    with open(path, "wb") as f:
        f.write(b"ONNXREF\0")
        f.write(struct.pack("<II", len(feeds), len(outs)))
        for k, v in feeds.items():
            put_tensor(f, k, v)
        for i, o in enumerate(ref):
            put_tensor(f, outs[i], o)


# 只作为「常量参数」使用的输入名（例如 shape / axes / pads / k 等）。
# 这些在真实 torch.onnx.export 出来的模型里都是 initializer。
_CONST_INPUT_NAMES = {
    "shape", "axes", "pads", "k", "depth", "values", "target", "labels",
    "image_shape", "block_shape", "roi", "scales", "sizes", "lo", "hi",
    "axis", "indices", "I", "slope",
    # 窗口类算子的长度参数（ONNX 里是标量张量输入）。
    "size",
    # Range 的三个参数在 ONNX 里是标量张量，但可以作为数据输入；
    # 这里保持为输入（ONNX 规范允许），不挪进 initializer。
}


def _split_initializers(model, feeds: dict) -> dict:
    """把常量型输入从 graph.input 移到 initializer。

    torch.onnx 导出的模型里只有真正的「数据输入」才留在 graph.input，
    其余（例如 Reshape 的 shape、Gather 的 indices）都作为 initializer。
    我们的 C++ 导入器按同样的约定实现，所以这里让测试模型保持一致。

    返回仍然需要作为 feed 传入的字典。
    """
    graph = model.graph
    remaining = dict(feeds)
    keep = []
    for vi in list(graph.input):
        if vi.name in _CONST_INPUT_NAMES and vi.name in feeds:
            arr = np.asarray(feeds[vi.name])
            graph.input.remove(vi)
            remaining.pop(vi.name, None)
            if any(t.name == vi.name for t in graph.initializer):
                continue
            graph.initializer.append(numpy_helper.from_array(arr, vi.name))
            continue
        keep.append(vi)
    del graph.input[:]
    graph.input.extend(keep)
    return remaining


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/onnx_ops")
    ap.add_argument("--only", default=None,
                    help="逗号分隔的用例名")
    ap.add_argument("--tolerance", type=float, default=1e-4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cases = ALL_CASES
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        cases = [c for c in cases if c in want]

    manifest = {}
    for case in cases:
        model, feeds, outs = build(case)
        if model is None:
            print(f"skip {case}: no builder")
            continue
        # 使用 onnxruntime 1.31 支持的最新 IR version。
        model.ir_version = ORT_MAX_IR_VERSION
        # 手工指定的 opset 优先（属性风格 vs 输入风格差异较大）；
        # 未指定的按 ONNX 官方 schema 自动选取 <= ORT_MAX_OPSET 的最新版本，
        # 并且用 ORT 实测确认该版本真的有 kernel 实现。
        if case in OPSETS:
            opset = OPSETS[case]
        else:
            opset = _pick_opset(model, OPSET)
        model.opset_import[0].version = opset
        # 和真实 torch.onnx.export 一样，把「常量型」的输入放进
        # initializer，而不是留在 graph.input 里。torch.onnx 导出的模型里
        # 只有真正的数据输入才留在 graph.input。
        feeds_t = _split_initializers(model, feeds)
        path = os.path.join(args.out, f"{case}.onnx")
        onnx.save(model, path)
        # 用 onnxruntime 跑参考输出。
        # 例外：Attention（opset 23+）本机 ORT 没有 kernel，
        # 改用 Python reference implementation 生成参考值。
        if case.startswith("Attention"):
            import onnx_attention_ref
            spec = _ATTENTION_REF[-1]
            mask = spec["feeds"].get("mask")
            kw = dict(spec["kwargs"])
            if mask is not None:
                kw["attn_mask"] = mask
            if "past_key" in spec["feeds"]:
                kw["past_key"] = spec["feeds"]["past_key"]
                kw["past_value"] = spec["feeds"]["past_value"]
            y, pk, pv, qk = onnx_attention_ref.attention(
                spec["feeds"]["Q"], spec["feeds"]["K"], spec["feeds"]["V"], **kw)
            ref = [y]
            if len(spec["outs"]) > 1:
                ref.append(qk)
        else:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(path, so,
                                        providers=["CPUExecutionProvider"])
            ref = sess.run(outs, feeds_t)
        npz = os.path.join(args.out, f"{case}.npz")
        np.savez(npz, **{f"in_{k}": v for k, v in feeds.items()},
                 **{f"out_{i}": v for i, v in enumerate(ref)},
                 out_names=np.array(outs))
        # 额外的扁平二进制格式，方便 C++ 校验程序直接读取（不需要 numpy）。
        # 注意：只写「真正的数据输入」feeds_t，因为常量型输入已经被
        # _split_initializers 挪进 graph.initializer，不再是 forward 的入参。
        _write_flat(os.path.join(args.out, f"{case}.bin"), feeds_t, outs, ref)
        manifest[case] = {"onnx": f"{case}.onnx", "npz": f"{case}.npz",
                           "bin": f"{case}.bin",
                           "outputs": outs}
        print(f"ok {case}: outputs={[o.shape for o in ref]}")

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n生成 {len(manifest)} 个用例 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
