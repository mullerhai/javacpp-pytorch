#!/usr/bin/env python3
"""自研 ONNX→ATen 导入器的数值交叉验证。

用 onnxruntime 作为参考实现，对比自研导入器（onnx_import_impl.h）的输出。

用法:
    python3 scripts/onnx_import_verify_num.py <model_dir> [--batch N] [--seq N]
"""
import argparse
import itertools
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort

RUNNER = "/tmp/onnx_import_run"
STRESS_DIR = "/tmp/mf_onnx_stress"


def initializer_names(onnx_path):
    """ONNX 规范里 initializer 常常同时列在 graph.input。

    这些是「权重」而不是真正的输入；ORT 会把它们当可选输入，
    我们必须**跳过**，否则随机输入会覆盖权重，验证就失去意义。
    """
    try:
        import onnx
        m = onnx.load(onnx_path, load_external_data=False)
        return {i.name for i in m.graph.initializer}
    except Exception:      # noqa: BLE001
        return set()


def make_input(sess, meta, batch, seq):
    """按单个输入的 dtype/形状造一个随机输入。"""
    shape = []
    for i, d in enumerate(meta.shape):
        if isinstance(d, int) and d > 0:
            shape.append(d)
        elif i == 1:
            shape.append(seq)
        else:
            shape.append(batch)
    return make_input_with_shape(sess, meta, shape)


def make_input_with_shape(sess, meta, shape, valmax=8):
    """按给定的形状造一个随机输入（dtype 由输入元信息决定）。

    valmax 是「取值上界（不含）」：
      * 整型输入通常当「词表 id」用，要落在 embedding 表大小内；
        表最少的模型只有 2~4 行，所以 valmax 要能取到很小。
      * 浮点输入有些模型会当「类别下标」用（Cast/Clip），
        所以也用小整数（浮点表示），比随机正态安全。
    """
    rng = np.random.default_rng(1234 + abs(hash(meta.name)) % 10000)
    # meta.type 形如 "tensor(float)" / "tensor(int64)"
    mtype = meta.type.replace("tensor(", "").replace(")", "")
    if mtype in ("int32", "int64"):
        arr = rng.integers(0, max(1, valmax), size=shape).astype(
            np.int32 if mtype == "int32" else np.int64)
    else:
        arr = rng.integers(0, max(1, valmax) + 1, size=shape).astype(np.float32)
    return arr


# 候选序列长度：不少模型对 seq 有下限要求
# （例如把 input 切成 [0:8] / [8:16] 两段再 Reshape，
#   seq < 16 时第二段是空的，ORT 会直接报 Reshape 失败）。
SEQ_CANDIDATES = [16, 20, 32, 64, 8, 4, 2, 1, 100, 128]

# 各动态维的候选取值。
#
# ★ 为什么需要这么多候选 ★
#
# 有相当一批模型在图内部对输入形状有**硬约束**，例如：
#   * GCN      : Reshape(x, [12, 8])   → batch*seq 必须 == 96
#   * GAT      : Reshape(x, [12, 8])   → 同上
#   * TransformerLayer : MatMul(x, w^T) → seq 必须 == 4
#   * ATKT     : Gather(x, ids)       → ids 必须落在 embedding 表内
#
# 旧版只试 (batch=4, seq∈SEQ_CANDIDATES) 共 10 种组合，
# 对上面这些模型**一个都试不中**，于是 ORT 参考实现自己就跑不起来，
# 结果这些模型既没法验证导入器、也没法区分是导入器的锅还是测试的锅。
#
# 现在改成对每个动态维独立枚举候选值，直到 ORT 跑通。
DIM_CANDIDATES = [4, 8, 12, 16, 2, 1, 24, 32, 20, 3, 6, 64, 5, 10, 48, 96, 128]

# 取值上界（不含）的候选。
#
# 有些模型的 embedding 表只有 2~4 行（例如 ATKT 的表是 33 行但
# Gather 的下标来自另一个更小的表），取值太大就会
# "indices element out of data bounds"。
# 所以把「取值上界」也作为搜索维度，从小到大试。
VALMAX_CANDIDATES = [2, 4, 8, 16]


def find_working_shape(sess, batch, skip=()):
    """挑一个 ORT 能跑通的输入形状，返回 (feeds, ref)。

    策略：
      1. 先试「一维变化 + 大值域」的快路径（老逻辑，覆盖绝大多数模型）；
      2. 再试「各动态维独立枚举 + 大值域」；
      3. 最后把「取值上界」也作为搜索维度（小值域优先）。
    """
    metas = [m for m in sess.get_inputs() if m.name not in skip]
    last_err = None
    for seq in SEQ_CANDIDATES:
        feeds = {m.name: make_input(sess, m, batch, seq) for m in metas}
        try:
            ref = sess.run(None, feeds)
            return feeds, ref
        except Exception as e:      # noqa: BLE001
            last_err = e

    ndyn = max((len(m.shape) for m in metas), default=0)

    # ---- 全量枚举各动态维 ----
    tried = 0
    for combo in itertools.product(DIM_CANDIDATES, repeat=ndyn):
        tried += 1
        if tried > 20000:
            break
        feeds = {}
        for m in metas:
            dims = []
            for i, d in enumerate(m.shape):
                if isinstance(d, int) and d > 0:
                    dims.append(d)
                else:
                    dims.append(combo[i] if i < len(combo) else batch)
            feeds[m.name] = make_input_with_shape(sess, m, dims)
        try:
            ref = sess.run(None, feeds)
            return feeds, ref
        except Exception as e:      # noqa: BLE001
            last_err = e

    # ---- 形状 + 取值上界 一起枚举 ----
    # 顺序：小值域优先（索引越界是常见的失败原因），
    # 但每个值域内部还是先试「一维变化」的快路径。
    tried = 0
    for valmax in VALMAX_CANDIDATES:
        for seq in SEQ_CANDIDATES:
            feeds = {m.name: make_input_with_shape(sess, m, _shape_of(m, batch, seq), valmax)
                     for m in metas}
            try:
                ref = sess.run(None, feeds)
                return feeds, ref
            except Exception as e:      # noqa: BLE001
                last_err = e
        for combo in itertools.product(DIM_CANDIDATES, repeat=ndyn):
            tried += 1
            if tried > 20000:
                break
            feeds = {}
            for m in metas:
                dims = []
                for i, d in enumerate(m.shape):
                    if isinstance(d, int) and d > 0:
                        dims.append(d)
                    else:
                        dims.append(combo[i] if i < len(combo) else batch)
                feeds[m.name] = make_input_with_shape(sess, m, dims, valmax)
            try:
                ref = sess.run(None, feeds)
                return feeds, ref
            except Exception as e:      # noqa: BLE001
                last_err = e
    raise RuntimeError(f"ORT 对所有候选 seq 都失败：{last_err}")


def _shape_of(meta, batch, seq):
    """按 (batch, seq) 规则推出某个输入的形状。"""
    shape = []
    for i, d in enumerate(meta.shape):
        if isinstance(d, int) and d > 0:
            shape.append(d)
        elif i == 1:
            shape.append(seq)
        else:
            shape.append(batch)
    return shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="模型目录或 .onnx 路径")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    onnx_path = args.model
    if os.path.isdir(onnx_path):
        onnx_path = os.path.join(onnx_path, "model.onnx")
    tag = os.path.basename(os.path.dirname(os.path.abspath(onnx_path)))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    skip = initializer_names(onnx_path)
    feeds, ref = find_working_shape(sess, args.batch, skip=skip)

    with tempfile.TemporaryDirectory() as td:
        in_paths, out_paths = [], []
        for k, (name, arr) in enumerate(feeds.items()):
            p = os.path.join(td, f"in{k}.npy")
            np.save(p, arr)
            in_paths.append(p)
        for k in range(len(ref)):
            out_paths.append(os.path.join(td, f"out{k}.npy"))
        r = subprocess.run([RUNNER, onnx_path] + in_paths + ["--out"] + out_paths,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[失败] {tag}: {r.stdout.strip()}")
            return 1
        got = [np.load(p) for p in out_paths]

    ok = True
    for k, (g, rf) in enumerate(zip(got, ref)):
        if g.shape != rf.shape:
            print(f"[形状不符] {tag} 输出{k}: ref={rf.shape} got={g.shape}")
            ok = False
            continue
        # ★ NaN 要逐位置比较 ★
        #
        # 有些模型在这组随机输入下**本来就会产生 NaN**
        # （例如 BSTEncoderLayer 里有全 -inf 的注意力 mask，
        #   softmax 之后就是 NaN）——ORT 参考值自己也是 NaN。
        #
        # 这种情况不是导入器的错，只要 NaN 的**位置完全一致**就算通过；
        # 只有 NaN 位置不一致才是真的算错了。
        if g.dtype.kind == "f" and rf.dtype.kind == "f":
            gn = np.isnan(g)
            rn = np.isnan(rf)
            if not np.array_equal(gn, rn):
                n_ref = int(rn.sum())
                n_got = int(gn.sum())
                print(f"[FAIL] {tag} 输出{k} NaN 位置不一致: "
                      f"ref 有 {n_ref} 个 NaN，got 有 {n_got} 个")
                ok = False
                return 1
            # NaN 位置一致的区域不参与数值比对。
            mask = ~rn
            if not mask.any():
                continue
            g = g[mask]
            rf = rf[mask]
        diff = np.abs(g.astype(np.float64) - rf.astype(np.float64))
        max_abs = float(diff.max()) if diff.size else 0.0
        scale = float(np.abs(rf).max()) + 1e-9 if rf.size else 1e-9
        rel = max_abs / scale
        if not (rel < args.tol):
            print(f"[FAIL] {tag} 输出{k}  maxAbs={max_abs:.3e} rel={rel:.3e}")
            ok = False
            return 1
    print(f"[PASS] {tag}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
