#!/usr/bin/env python3
"""用 ORT 1.28（项目真正使用的运行时，org.bytedeco:onnxruntime）的原生库
验证我们 C++ 端实现的 int4（MatMulNBits）量化。

为什么不用 python 的 onnxruntime 包
----------------------------------
本机 pip 装的 onnxruntime 是 1.19，它的 opset 表里还没有 MatMulNBits
（报 "No Op registered for MatMulNBits with domain_version of 21"）。
而项目实际用的是 org.bytedeco:onnxruntime（ORT 1.28），那个版本支持。

所以这里用 ctypes 直接加载 ORT 1.28 的 libonnxruntime.1.dylib，调它的 C API。

用法
----
    python3 scripts/ort_verify_int4.py /tmp/int4_cpp.onnx
"""
import ctypes
import os
import sys
import zipfile

import numpy as np

ORT_LIB = os.path.expanduser(
    "~/.m2/repository/org/bytedeco/onnxruntime/1.28.0-1.5.14/"
    "onnxruntime-1.28.0-1.5.14-macosx-arm64.jar")
WORK = "/tmp/ort128"


def prepare_lib():
    target = os.path.join(
        WORK, "org/bytedeco/onnxruntime/macosx-arm64/libonnxruntime.1.dylib")
    if not os.path.exists(target):
        print("从 jar 解出 ORT 原生库 ...")
        os.makedirs(WORK, exist_ok=True)
        with zipfile.ZipFile(ORT_LIB) as z:
            for n in z.namelist():
                if "macosx-arm64" in n and n.endswith(".dylib"):
                    z.extract(n, WORK)
    return target


class OrtError(Exception):
    pass


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "/tmp/int4_cpp.onnx"
    K, N = 64, 8

    lib = ctypes.CDLL(prepare_lib())

    class OrtApiBase(ctypes.Structure):
        _fields_ = [("GetApi", ctypes.c_void_p),
                    ("GetVersionString", ctypes.c_void_p)]

    lib.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)
    base = lib.OrtGetApiBase().contents

    get_api = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint)(base.GetApi)
    version = ctypes.CFUNCTYPE(ctypes.c_char_p)(base.GetVersionString)()
    print("ORT 版本:", version.decode())

    # OrtApi 的版本号随 ORT 版本递增（1.8 -> 8, 1.14 -> 14, 1.17 -> 17,
    # 1.20 -> 20, 1.28 -> 23）。这里从高往低探测，找到第一个能返回
    # 非空指针的版本。
    api = None
    api_ver = None
    for v in range(30, 0, -1):
        try:
            p = get_api(v)
        except Exception:
            continue
        if p:
            api = ctypes.cast(p, ctypes.c_void_p).value
            api_ver = v
            break
    if not api:
        print("找不到可用的 OrtApi 版本")
        return 1
    print("OrtApi 版本:", api_ver)

    def fn(offset, restype, *argtypes):
        return ctypes.CFUNCTYPE(restype, *argtypes)(api + offset)

    # OrtApi 是纯结构体，函数按固定顺序排列（ORT 1.x 的布局在 1.8~1.28
    # 之间没有变化过）。
    CreateEnv = fn(0, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p)
    CreateSessionOptions = fn(8, ctypes.c_void_p)
    SetGraphOpt = fn(24, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    CreateSession = fn(32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                       ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p,
                       ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    Run = fn(64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
             ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_void_p),
             ctypes.c_size_t, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
             ctypes.POINTER(ctypes.c_void_p))
    CreateTensor = fn(120, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64),
                      ctypes.c_size_t, ctypes.c_int,
                      ctypes.POINTER(ctypes.c_void_p))
    GetTensorData = fn(176, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_void_p))
    CreateCpuMemoryInfo = fn(192, ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int)
    GetErrorMessage = fn(196, ctypes.c_char_p, ctypes.c_void_p)
    ReleaseValue = fn(256, None, ctypes.c_void_p)
    ReleaseSession = fn(240, None, ctypes.c_void_p)
    ReleaseSessionOptions = fn(248, None, ctypes.c_void_p)
    ReleaseEnv = fn(232, None, ctypes.c_void_p)
    GetAllocator = fn(288, ctypes.c_void_p, ctypes.c_void_p)

    def check(st, what):
        if st:
            raise OrtError(f"{what} 失败: {GetErrorMessage(st).decode()}")

    env = ctypes.c_void_p()
    check(CreateEnv(3, b"int4verify"), "CreateEnv")
    opts = ctypes.c_void_p()
    check(CreateSessionOptions(), "CreateSessionOptions")
    SetGraphOpt(opts, 0)
    sess = ctypes.c_void_p()
    check(CreateSession(env, model.encode(), None, 0, b"int4verify", opts,
                        ctypes.byref(sess)), "CreateSession")
    print("模型加载成功:", model)

    meminfo = ctypes.c_void_p()
    check(CreateCpuMemoryInfo(ctypes.byref(meminfo), 0, 0, 0, 0),
          "CreateCpuMemoryInfo")
    alloc = GetAllocator(opts)

    M = 5
    rng = np.random.RandomState(7)
    x = (rng.randn(M, K) * 0.5).astype(np.float32)
    shape = (ctypes.c_int64 * 2)(M, K)
    inp = ctypes.c_void_p()
    check(CreateTensor(alloc, x.ctypes.data_as(ctypes.c_void_p), x.nbytes,
                       shape, 2, 1, ctypes.byref(inp)),
          "CreateTensorWithDataAsOrtValue")

    in_names = (ctypes.c_char_p * 1)(b"x")
    out_names = (ctypes.c_char_p * 1)(b"y")
    out = ctypes.c_void_p()
    check(Run(sess, None, in_names, ctypes.byref(inp), 1, out_names, 1,
              ctypes.byref(out)), "Run")
    print("推理成功")

    data = ctypes.c_void_p()
    check(GetTensorData(out, ctypes.byref(data)), "GetTensorMutableData")
    y = np.ctypeslib.as_array(
        ctypes.cast(data, ctypes.POINTER(ctypes.c_float)), shape=(M, N)).copy()
    print("输出[0][:6] =", y[0][:6])

    w = np.fromfile("/tmp/int4_ref_weight.bin", dtype=np.float32).reshape(K, N)
    ref = x @ w
    err = float(np.abs(y - ref).max())
    scale = float(np.abs(ref).max())
    rel = err / scale if scale > 0 else 0.0
    print(f"\nvs fp32 参考: maxAbsErr={err:.6f}  量级={scale:.4f}  相对={rel:.3%}")
    ok = rel < 0.35
    print("PASS: int4 推理数值误差在预期范围内" if ok
          else "FAIL: 误差超出预期")

    ReleaseValue(out)
    ReleaseValue(inp)
    ReleaseSession(sess)
    ReleaseSessionOptions(opts)
    ReleaseEnv(env)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OrtError as e:
        print("ERROR:", e)
        sys.exit(1)
