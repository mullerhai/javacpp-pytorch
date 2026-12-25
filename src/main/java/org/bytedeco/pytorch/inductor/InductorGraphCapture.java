package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.c10.*;
import org.bytedeco.pytorch.autograd.*;

import java.io.File;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.LongArrayRef;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;

/**
 * TorchScript 图 → Inductor IR 的捕获器。
 *
 * <p>这是 Java 版 inductor 的「前端」，对应 Python 侧
 * {@code torch._inductor.lowering} 之前的准备工作：把 TorchScript Graph
 * 变成一份与框架无关的、静态形状的 IR。
 *
 * <p><b>为什么不用 graph_node_list 迭代器</b>：JavaCPP 对
 * {@code graph_node_list_iterator} 的绑定有缺陷，{@code increment()} 每次
 * 返回新对象、底层指针不推进，导致无限循环。改用
 * {@link JavaGraphWalker} 的反向回溯（从输出出发沿 {@code value.node()} 后序遍历），
 * 得到的顺序天然是拓扑序（生产者在前）。
 *
 * <p><b>捕获内容</b>：
 * <ul>
 *   <li>图输入（跳过 {@code self} 这个 ClassType）</li>
 *   <li>张量常量（{@code prim::Constant}）→ {@link InductorIr.Buffer#constantData}</li>
 *   <li>标量常量（int / double）</li>
 *   <li>list / tuple 容器（{@code aten::cat} 的输入等）</li>
 *   <li>aten 算子节点 → {@link InductorIr.Node}</li>
 *   <li>图输出（tuple 展开成多个）</li>
 * </ul>
 *
 * <p><b>形状传播</b>：IR 里每个张量 value 都带静态 shape，这样 codegen
 * 才能预分配输出缓冲（{@code *_out} 变体需要）。
 */
public final class InductorGraphCapture {

    private InductorGraphCapture() { }

    /** 捕获结果。 */
    public static final class Capture {
        public final InductorIr.Graph graph;
        /**
         * 常量张量的字节数据（CPU 连续），key = 常量名。
         *
         * <p><b>可能为 null</b> —— 当捕获走「磁盘后备」路径时
         * （{@link #captureToDisk}），常量数据直接写进
         * {@link InductorConstStore}，堆里不再保留副本。
         */
        public final Map<String, byte[]> constantBytes;
        /** 磁盘后备的常量存储（captureToDisk 时非 null）。 */
        public final InductorConstStore constStore;
        public final int numInputs;
        public final int numOutputs;

        Capture(InductorIr.Graph g, Map<String, byte[]> bytes,
                InductorConstStore store, int numIn, int numOut) {
            this.graph = g;
            this.constantBytes = bytes;
            this.constStore = store;
            this.numInputs = numIn;
            this.numOutputs = numOut;
        }
    }

    /**
     * 捕获 TorchScript 图（常量放内存）。
     *
     * <p>小模型用这个；大模型请用 {@link #captureToDisk}，
     * 否则 1GB+ 的权重会把堆撑爆。
     *
     * @param graph       目标图
     * @param inputShapes 每个图输入的静态形状（可为 null 表示未知）
     * @param inputDtypes 每个图输入的 dtype（可为 null 表示默认 float32）
     */
    public static Capture capture(Graph graph,
                                  List<int[]> inputShapes,
                                  List<InductorIr.DType> inputDtypes)
            throws java.io.IOException {
        return captureInternal(graph, inputShapes, inputDtypes, null);
    }

    /**
     * 捕获 TorchScript 图，**常量直接流式写到磁盘**。
     *
     * <p>大模型（权重 &gt; 几百 MB）必须走这条路：常量的字节不会在堆里
     * 常驻，堆占用降到「单个常量」级别。
     *
     * <p>调用方负责关闭返回的 {@link Capture#constStore}。
     *
     * @param graph       目标图
     * @param inputShapes 每个图输入的静态形状
     * @param inputDtypes 每个图输入的 dtype
     * @param storeDir    常量 blob 的输出目录
     * @param prefix      常量 blob 文件名前缀
     */
    public static Capture captureToDisk(Graph graph,
                                        List<int[]> inputShapes,
                                        List<InductorIr.DType> inputDtypes,
                                        File storeDir,
                                        String prefix) throws java.io.IOException {
        InductorConstStore store = InductorConstStore.open(storeDir, prefix);
        try {
            Capture c = captureInternal(graph, inputShapes, inputDtypes, store);
            return c;
        } catch (Throwable t) {
            try {
                store.close();
            } catch (Throwable ignore) {
                // ignore
            }
            throw t;
        }
    }

    /** 捕获的内部实现：{@code store} 非 null 时常量写磁盘。 */
    private static Capture captureInternal(Graph graph,
                                           List<int[]> inputShapes,
                                           List<InductorIr.DType> inputDtypes,
                                           InductorConstStore store)
            throws java.io.IOException {
        InductorIr.Graph ir = new InductorIr.Graph();
        Map<String, byte[]> constBytes = store != null ? null : new HashMap<>();
        Map<Long, InductorIr.Value> valueMap = new HashMap<>();

        // ---- 1. 图输入 ------------------------------------------------
        int inputIdx = 0;
        ValueArrayRef gInputs = graph.inputs();
        for (int i = 0; i < gInputs.size(); i++) {
            Value v = gInputs.get(i);
            if (v == null || v.isNull()) {
                continue;
            }
            String tn = typeName(v);
            // 第一个输入通常是 self（模块本身），类型是 ClassType，跳过。
            if ("ClassType".equals(tn)) {
                continue;
            }
            if (!"TensorType".equals(tn)) {
                continue;
            }
            InductorIr.Value iv = ir.newValue(InductorIr.Value.Kind.TENSOR);
            iv.name = "arg" + inputIdx;
            iv.isGraphInput = true;
            if (inputShapes != null && inputIdx < inputShapes.size()) {
                iv.shape = inputShapes.get(inputIdx);
            }
            if (inputDtypes != null && inputIdx < inputDtypes.size()) {
                iv.dtype = inputDtypes.get(inputIdx);
            }
            valueMap.put(v.unique(), iv);
            ir.inputs.add(new InductorIr.Buffer(iv, iv.name));
            inputIdx++;
        }

        // ---- 2. 遍历节点（拓扑序）-------------------------------------
        List<JitNode> ordered = JavaGraphWalker.collectReachable(graph);

        for (JitNode node : ordered) {
            if (node == null || node.isNull()) {
                continue;
            }
            String kind = JavaGraphWalker.kindOf(node);

            if (kind.startsWith("prim::Param")) {
                continue;
            }
            if (kind.startsWith("prim::Constant")) {
                captureConstant(node, ir, valueMap, constBytes, store);
                continue;
            }
            if (kind.contains("ListConstruct")) {
                captureContainer(node, ir, valueMap);
                continue;
            }
            if (kind.contains("TupleConstruct")) {
                captureContainer(node, ir, valueMap);
                continue;
            }
            if (kind.startsWith("prim::ListUnpack")
                    || kind.startsWith("prim::TupleUnpack")) {
                captureUnpack(node, ir, valueMap);
                continue;
            }
            if (kind.startsWith("prim::If") || kind.startsWith("prim::Loop")
                    || kind.startsWith("prim::With")
                    || kind.startsWith("prim::GetAttr")
                    || kind.startsWith("prim::SetAttr")) {
                // 控制流 / 属性访问：静态 shape 的推理图一般不含，
                // 遇到就跳过（codegen 会把结果置空并报错）。
                continue;
            }
            if (!kind.startsWith("aten::")) {
                continue;
            }
            captureAtenNode(node, kind, ir, valueMap);
        }

        // ---- 2.5 动态位置 / 动态缓存长度重写 -------------------------
        //
        // ★ 为什么必须做这一步 ★
        //
        // KV cache 解码图的 trace 是 forwardCached(ids, positionOffset=P)，
        // 于是「RoPE 表取第几行」被烘焙成了常量 P。解码时 positionOffset
        // 每步 +1，烘焙死就意味着编译产物只能跑固定历史长度。
        //
        // 实测（InductorPositionProbe）：
        //   P=8    pt2 vs eager(offset=8) : maxdiff = 0.000e+00  ✓
        //   P=16   pt2 vs eager(offset=16): maxdiff = 2.273e+00  ✗
        //
        // 这里把 112 个 RoPE narrow 的 start 换成运行期值
        // （= past KV 张量的长度维）。
        InductorDynamicRewrite.Stats rwStats =
                InductorDynamicRewrite.rewrite(ir, null);
        if (rwStats.ok) {
            System.out.printf("  ✓ 动态化: 改写 %d/%d 个 RoPE narrow（长度来源 = 输入 #%d）%n",
                    rwStats.rewrittenNarrows, rwStats.ropeNarrows,
                    rwStats.sourceInputIndex);
        } else {
            System.out.println("  ⚠ 动态化跳过: " + rwStats.reason);
        }

        // ---- 3. 图输出 ------------------------------------------------
        int numOut = 0;
        ValueArrayRef gOutputs = graph.outputs();
        for (int i = 0; i < gOutputs.size(); i++) {
            Value v = gOutputs.get(i);
            if (v == null || v.isNull()) {
                continue;
            }
            String tn = typeName(v);
            if ("TupleType".equals(tn) || "ListType".equals(tn)) {
                List<InductorIr.Value> elems = containerElements(v, valueMap);
                for (InductorIr.Value e : elems) {
                    e.isGraphOutput = true;
                    ir.outputs.add(new InductorIr.Buffer(e, "output" + numOut));
                    numOut++;
                }
            } else {
                InductorIr.Value ov = valueMap.get(v.unique());
                if (ov == null) {
                    continue;
                }
                ov.isGraphOutput = true;
                ir.outputs.add(new InductorIr.Buffer(ov, "output" + numOut));
                numOut++;
            }
        }

        // ---- 3.6 公共子表达式消除（CSE）--------------------------------
        //
        // ★ 为什么需要 ★
        //
        // 编译出的 C++ 里 RoPE 表的行选择是 112 次 aten::narrow：
        //   28 层 × 2（q/k）× 2（cos/sin）
        // 但 cos 表 / sin 表**全层共用同一张**，
        // 所以 112 次 narrow 完全可以合并成 2 次。
        //
        // MPS 上每个 kernel 的启动开销 ≈ 20~50 µs，
        // 112 次 ≈ 3.4 ms/token（占单步 16ms 的 20%）。
        //
        // 合并后省掉 110 次 kernel 启动。
        InductorCse.Stats cse = InductorCse.run(ir);
        if (cse.eliminated > 0) {
            System.out.printf("  ✓ CSE: %d → %d 节点（消除 %d 个，%s）%n",
                    cse.original, cse.remaining, cse.eliminated, cse.note);
            // 打印按 kind 的明细（top 5）
            cse.byKind.entrySet().stream()
                    .sorted((a, b) -> b.getValue() - a.getValue())
                    .limit(5)
                    .forEach(e -> System.out.printf("      %s × %d%n",
                            e.getKey(), e.getValue()));
        } else {
            System.out.println("  ⚠ CSE 未消除任何节点: " + cse.note);
        }

        // ---- 4. present K/V 提升为图输出 ----------------------------
        //
        // ★ 为什么需要 ★
        //
        // 解码图要能增量解码，就必须把「这一步新算出来的 K/V」交回调用方，
        // 否则下一步没法把历史喂回去 —— 也就是图输出必须是
        //   logits + present_key_0..L-1 + present_value_0..L-1
        // 而不只是 logits。
        //
        // present K/V 在图里就是 attention 里 cat(pastK, newK, dim=2)
        // 的**第 2 个元素**（新算出来的那份）。
        InductorKvOutputs.Result kv = InductorKvOutputs.find(graph);
        int promoted = 0;
        for (Value pv : kv.presents) {
            InductorIr.Value iv = valueMap.get(pv.unique());
            if (iv == null) {
                continue;
            }
            // 已经作为图输出了就跳过
            if (iv.isGraphOutput) {
                continue;
            }
            iv.isGraphOutput = true;
            ir.outputs.add(new InductorIr.Buffer(iv, "present" + promoted));
            promoted++;
        }
        if (promoted > 0) {
            System.out.printf("  ✓ 提升 %d 个 present K/V 为图输出（cat 节点 %d 个）%n",
                    promoted, kv.catNodes);
        } else {
            System.out.println("  ⚠ 未找到 present K/V: " + kv.note);
        }

        return new Capture(ir, constBytes, store, inputIdx, numOut);
    }

    // ------------------------------------------------------------------
    // 内部
    // ------------------------------------------------------------------

    /** 捕获常量节点。 */
    private static void captureConstant(JitNode node, InductorIr.Graph ir,
                                        Map<Long, InductorIr.Value> valueMap,
                                        Map<String, byte[]> constBytes,
                                        InductorConstStore store) {
        Value out = node.outputs().size() > 0 ? node.outputs().get(0) : null;
        if (out == null || out.isNull()) {
            return;
        }
        String tn = typeName(out);

        // ★ None 常量 ★
        //
        // 图里 optional 参数「没给值」时，producer 是一个
        //   prim::Constant  ← **没有** value 属性
        // （不是 prim::Constant[value=None]）。
        //
        // 所以不能靠读属性判断，只能靠**输出类型**：
        // NoneType 的输出就是这个「空的 None」。
        if ("NoneType".equals(tn)) {
            InductorIr.Value iv = ir.newValue(InductorIr.Value.Kind.NONE);
            iv.name = "k" + ir.nextValueId();
            valueMap.put(out.unique(), iv);
            return;
        }

        // ★ Device 常量 ★
        //
        // aten::arange 的 device:Device? 参数。
        // Device 在 TorchScript 里存成**字符串**属性（如 "mps:0"），
        // 因为 torch::jit::AttributeKind 没有 Device 这一项。
        if ("Device".equals(tn) || "DeviceType".equals(tn)) {
            InductorIr.Value iv = ir.newValue(InductorIr.Value.Kind.DEVICE);
            iv.name = "k" + ir.nextValueId();
            try {
                if (node.hasAttributeS("value")) {
                    org.bytedeco.pytorch.c10.Symbol sym =
                            org.bytedeco.pytorch.c10.Symbol.attr("value");
                    org.bytedeco.javacpp.BytePointer bp = node.s(sym);
                    if (bp != null) {
                        String ds = bp.getString();
                        int colon = ds.indexOf(':');
                        String tn2 = colon >= 0 ? ds.substring(0, colon) : ds;
                        int idx = -1;
                        if (colon >= 0) {
                            try {
                                idx = Integer.parseInt(ds.substring(colon + 1));
                            } catch (NumberFormatException ignore) {
                                idx = -1;
                            }
                        }
                        iv.deviceType = deviceTypeOrdinal(tn2);
                        iv.deviceIndex = idx;
                    }
                }
            } catch (Throwable e) {
                constantFailures.add(node.kind() + " :: device 读取失败: " + e);
            }
            valueMap.put(out.unique(), iv);
            return;
        }

        if ("TensorType".equals(tn)) {
            try {
                Tensor t = node.t(Symbol.attr("value"));
                if (t == null || t.isNull() || !t.defined()) {
                    constantFailures.add(node.kind() + " :: tensor null/undefined");
                    return;
                }
                // 统一搬到 CPU，导出时由运行期 H2D 拷贝。
                Tensor cpu = t.device().is_cpu() ? t : t.cpu();
                int nd = (int) cpu.dim();
                int[] shape = new int[nd];
                LongArrayRef szRef = cpu.sizes();
                for (int i = 0; i < nd; i++) {
                    shape[i] = (int) szRef.at(i);
                }
                InductorIr.DType dt = dtypeOf(cpu.scalar_type());
                // ★ nbytes 必须自己算，不要用 cpu.element_size() ★
                //
                // JavaCPP 的 Tensor.element_size() 对 BFloat16 / Half 返回
                // **1**（不是 2），导致 nbytes 只有真实字节数的一半：
                //   "字节数不匹配: 155582464 != 311164928"
                // 于是常量捕获全部失败，codegen 出来的常量表是空的。
                //
                // 正确做法：按 dtype 直接给出元素宽度。
                long nbytes = cpu.numel() * elementWidth(cpu.scalar_type());
                if (nbytes > Integer.MAX_VALUE) {
                    constantFailures.add(node.kind() + " :: 单个常量超过 2GB，不支持");
                    return;
                }
                // storage_offset（元素数）—— 常量表的 offset 字段要用它。
                // 独立分配的权重通常是 0。
                //
                // ★ 用 __dispatch_storage_offset() ★
                // JavaCPP 的 Tensor 绑定里没有公开的 storage_offset()，
                // 但有 at::Tensor::__dispatch_storage_offset()（ATen 内部
                // 的 dispatch 入口，等价于 tensor.storage_offset()）。
                long storageOffset = 0;
                try {
                    storageOffset = cpu.__dispatch_storage_offset();
                } catch (Throwable ignore) {
                    storageOffset = 0;
                }

                String name = "tensor_constant_" + ir.constants.size();

                if (store != null) {
                    // ---- 磁盘后备路径：直接流式写盘，堆里不落地 ----
                    final Tensor fc = cpu;
                    InductorConstStore.Entry e = store.appendStreaming(
                            name, nbytes,
                            (out2, len) -> streamRawBytes(fc, out2, len));

                    InductorIr.Value iv = ir.newValue(InductorIr.Value.Kind.TENSOR);
                    iv.name = name;
                    iv.shape = shape;
                    iv.dtype = dt;
                    valueMap.put(out.unique(), iv);

                    InductorIr.Buffer buf = new InductorIr.Buffer(iv, name);
                    buf.constantOffset = e.offset;
                    buf.constantSize = e.size;
                    buf.constantStorageOffset = storageOffset;
                    buf.constantShape = shape;
                    buf.constantDtype = dt;
                    // ★ 诊断：记录前几个常量的 dtype ★
                    //
                    // 之前出现过「所有常量的 dtype 都是 0（uint8）」的
                    // bug —— 症状是运行期报
                    //   "Failed to create function state object for: rms_norm_uchar"
                    // （uchar = uint8），因为 dispatcher 按张量的实际
                    // dtype 找 kernel，而常量张量的 dtype 标错了。
                    if (DEBUG_TYPES && ir.constants.size() < 5) {
                        System.out.println("[InductorGraphCapture] const "
                                + name + " scalar_type=" + cpu.scalar_type()
                                + " → dt=" + dt
                                + " shape=" + java.util.Arrays.toString(shape)
                                + " nbytes=" + nbytes);
                    }
                    ir.constants.put(name, buf);
                    return;
                }

                // ---- 内存路径（小模型）----
                byte[] bytes = new byte[(int) nbytes];
                // ★ 不能用 const_data_ptr().asBuffer() ★
                // const_data_ptr() 返回的是无类型 Pointer，JavaCPP 侧
                // 不知道 capacity，asBuffer() 得到的 buffer 长度为 0，
                // 读的时候抛 BufferUnderflowException。
                //
                // ★ 也不能用 data_ptr_byte() ★
                // data_ptr_byte() 会做 dtype 检查，遇到 BFloat16 直接抛
                // "expected scalar type Byte but found BFloat16"。
                //
                // 正确做法：把张量 view 成一个「字节宽度相同」的整数类型
                // （bfloat16/float16 -> int16，float32 -> int32，
                //   int64 -> int64，bool/uint8/int8 -> int8），
                // 再用对应宽度的 typed pointer 逐个读出来，
                // 最后按 little-endian 拼成原始字节。
                if (!readRawBytes(cpu, bytes)) {
                    constantFailures.add(node.kind() + " :: 原始字节读取失败 (dtype="
                            + cpu.scalar_type() + ")");
                    return;
                }

                InductorIr.Value iv = ir.newValue(InductorIr.Value.Kind.TENSOR);
                iv.name = name;
                iv.shape = shape;
                iv.dtype = dt;
                valueMap.put(out.unique(), iv);

                InductorIr.Buffer buf = new InductorIr.Buffer(iv, name);
                buf.constantData = bytes;
                buf.constantSize = bytes.length;
                buf.constantStorageOffset = storageOffset;
                buf.constantShape = shape;
                buf.constantDtype = dt;
                ir.constants.put(name, buf);
                constBytes.put(name, bytes);
            } catch (Throwable e) {
                // 常量读取失败：跳过（记录原因便于排查）
                constantFailures.add(node.kind() + " :: " + e);
            }
            return;
        }

        // 标量常量
        InductorIr.Value iv = ir.newValue(kindOfType(tn));
        iv.name = "k" + ir.nextValueId();
        readScalarConst(node, iv);
        valueMap.put(out.unique(), iv);
    }

    /**
     * 读取 {@code prim::Constant} 节点的标量值（int / float / bool）。
     *
     * <p>★ 为什么不能用 {@code node.ival(attr("value"))} ★
     *
     * <p>TorchScript 里 int / float / bool 常量<b>不是</b> IValue，
     * 它们是独立的属性类型（{@code IntAttr} / {@code DoubleAttr} /
     * {@code BoolAttr}）。对它们调 {@code ival()} 会直接抛异常。
     *
     * <p>正确做法是先看属性类型，再按类型取：
     * <pre>
     *   node.kindOfS("value")  →  JitAttributeKind
     *   node.i(sym)           →  long      (IntAttr)
     *   node.f(sym)           →  double    (DoubleAttr)
     *   node.is(sym)          →  LongVector(IntsAttr)
     * </pre>
     *
     * <p>这与 {@code org.bytedeco.pytorch.onnx.AtenConst} 的做法一致。
     * 早期版本这里用 {@code ival()} 且吞掉异常，于是
     * <b>所有 int / float / bool 常量都静默变成 0</b> ——
     * transpose 的维度、slice 的区间、to 的 dtype 全是错的，
     * 而且不报错，只是算错。
     */
    private static void readScalarConst(JitNode node, InductorIr.Value iv) {
        try {
            if (!node.hasAttributeS("value")) {
                return;
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("value");
            org.bytedeco.pytorch.global.torch.JitAttributeKind k =
                    node.kindOfS("value");
            if (k == null) {
                return;
            }
            switch (k.toString()) {
                case "i": {
                    long v = node.i(sym);
                    iv.intConst = v;
                    iv.doubleConst = v;
                    break;
                }
                case "f": {
                    double v = node.f(sym);
                    iv.doubleConst = v;
                    iv.intConst = (long) v;
                    break;
                }
                case "b": {
                    // bool 常量在 TorchScript 里存成 IValue
                    // （JitNode 没有 b(Symbol) 访问器）。
                    IValue ivl = node.ival(sym);
                    if (ivl != null && !ivl.isNull() && ivl.isBool()) {
                        iv.intConst = ivl.toBool() ? 1 : 0;
                        iv.doubleConst = ivl.toBool() ? 1 : 0;
                    }
                    break;
                }
                case "s": {
                    // ★ Device 常量在 TorchScript 里存成**字符串** ★
                    //
                    // aten::arange 的 device:Device? 参数，producer 是
                    //   prim::Constant[value="mps:0"]      ← 字符串！
                    // 而不是 Device 属性（torch::jit::AttributeKind 也没有
                    // Device 这一项，只有 f/fs/c/cs/i/is/s/ss/t/ts/g/gs/ty/tys/ival）。
                    //
                    // 格式是 "<device_type>:<index>"，index 可省略。
                    org.bytedeco.javacpp.BytePointer bp = node.s(sym);
                    String ds = bp == null ? "" : bp.getString();
                    int colon = ds.indexOf(':');
                    String typeName = colon >= 0 ? ds.substring(0, colon) : ds;
                    int idx = -1;
                    if (colon >= 0) {
                        try {
                            idx = Integer.parseInt(ds.substring(colon + 1));
                        } catch (NumberFormatException ignore) {
                            idx = -1;
                        }
                    }
                    iv.deviceType = deviceTypeOrdinal(typeName);
                    iv.deviceIndex = idx;
                    break;
                }
                case "ival": {
                    // IValue 属性：bool / Device / int / double。
                    //
                    // ★ torch::jit::AttributeKind 没有独立的 Device 类型 ★
                    //   （枚举只有 f/fs/c/cs/i/is/s/ss/t/ts/g/gs/ty/tys/ival）
                    // 所以 Device 只能以 IValue 形式存 —— 必须先判 isDevice()，
                    // 不能直接 isBool()（否则会误判）。
                    IValue v = node.ival(sym);
                    if (v == null || v.isNull()) {
                        return;
                    }
                    if (v.isDevice()) {
                        org.bytedeco.pytorch.Device dev = v.toDevice();
                        iv.deviceType = (int) dev.type().ordinal();
                        iv.deviceIndex = dev.index();
                    } else if (v.isBool()) {
                        iv.intConst = v.toBool() ? 1 : 0;
                        iv.doubleConst = v.toBool() ? 1 : 0;
                    } else if (v.isInt()) {
                        iv.intConst = v.toInt();
                        iv.doubleConst = v.toInt();
                    } else if (v.isDouble()) {
                        iv.doubleConst = v.toDouble();
                    }
                    break;
                }
                case "is": {
                    // int 列表常量（有些 shape 直接以 IntsAttr 存）
                    org.bytedeco.pytorch.LongVector lv = node.is(sym);
                    if (lv == null || lv.isNull()) {
                        return;
                    }
                    int n = (int) lv.size();
                    int[] arr = new int[n];
                    for (int i = 0; i < n; i++) {
                        arr[i] = (int) lv.get(i);
                    }
                    iv.intList = arr;
                    break;
                }
                default:
                    break;
            }
        } catch (Throwable e) {
            constantFailures.add(node.kind() + " :: 标量常量读取失败: " + e);
        }
    }

    /**
     * 捕获 list / tuple 容器节点。
     *
     * <p>★ 为什么必须真的把列表内容抓出来 ★
     *
     * <p>这个图里有一大类 aten 算子的参数是「列表」：
     * <pre>
     *   aten::view(Tensor, int[])          —— 目标 shape
     *   aten::expand(Tensor, int[], bool) —— 目标 shape
     *   aten::reshape(Tensor, int[])      —— 目标 shape
     *   aten::rms_norm(Tensor, int[], Tensor?, float?)
     *   aten::cat(Tensor[], int)          —— 待拼接的张量列表
     * </pre>
     *
     * <p>早期版本这里只建了一个空的 {@code UNKNOWN} 值，
     * 列表内容全丢。结果：
     * <ul>
     *   <li>codegen 拿到 {@code UNKNOWN} 参数 → 整个节点跳过
     *       （实测 2006 节点里跳过 481 个）；</li>
     *   <li>下游算子拿到的是未赋值的 {@code nullptr} 句柄 → 运行期
     *       段错误在 {@code aoti_torch_new_tensor_handle}。</li>
     * </ul>
     *
     * <p>现在这里把列表内容真的抓出来：
     * <ul>
     *   <li>元素全是 int → {@link InductorIr.Value.Kind#INT_LIST}；</li>
     *   <li>元素是张量 → {@link InductorIr.Value.Kind#TENSOR_LIST}。</li>
     * </ul>
     */
    private static void captureContainer(JitNode node, InductorIr.Graph ir,
                                         Map<Long, InductorIr.Value> valueMap) {
        Value out = node.outputs().size() > 0 ? node.outputs().get(0) : null;
        if (out == null || out.isNull()) {
            return;
        }
        // 列表里的元素（构造器的输入）
        ValueArrayRef ins = node.inputs();

        // 先看元素类型：全是 int → INT_LIST
        boolean allInt = ins.size() > 0;
        for (int i = 0; i < ins.size(); i++) {
            Value e = ins.get(i);
            if ("IntType".equals(typeName(e))) {
                continue;
            }
            allInt = false;
            break;
        }

        if (allInt) {
            InductorIr.Value iv =
                    ir.newValue(InductorIr.Value.Kind.INT_LIST);
            iv.name = "ilist" + ir.nextValueId();
            int[] vals = new int[(int) ins.size()];
            for (int i = 0; i < ins.size(); i++) {
                vals[i] = (int) intValueOf(ins.get(i));
            }
            iv.intList = vals;
            valueMap.put(out.unique(), iv);
            return;
        }

        // 否则按张量列表处理（cat 的输入就是这种）
        InductorIr.Value iv =
                ir.newValue(InductorIr.Value.Kind.TENSOR_LIST);
        iv.name = "tlist" + ir.nextValueId();
        for (int i = 0; i < ins.size(); i++) {
            Value e = ins.get(i);
            InductorIr.Value ev = valueMap.get(e.unique());
            if (ev == null) {
                // 元素本身还没被捕获 —— 按类型建一个占位值。
                ev = ir.newValue(kindOfType(typeName(e)));
                ev.name = "telem" + ir.nextValueId();
                valueMap.put(e.unique(), ev);
            }
            iv.tensorListNames.add(ev.name);
            // 同时把元素登记进 valueMap（列表展开时要用）
            valueMap.put(e.unique(), ev);
        }
        valueMap.put(out.unique(), iv);
    }

    /**
     * 取一个「常量 int」value 的整数值。
     *
     * <p>Trace 图里的常量 int 有两种来源：
     * <ul>
     *   <li>{@code prim::Constant} 节点（带 {@code value} 属性）；</li>
     *   <li>更早的 {@code prim::ListConstruct} 里内联的常量。</li>
     * </ul>
     * 两种都要能取到值，否则 shape 列表会变成全 0。
     */
    private static long intValueOf(Value v) {
        if (v == null || v.isNull()) {
            return 0;
        }
        JitNode prod = v.node();
        if (prod == null || prod.isNull()) {
            return 0;
        }
        String pk = JavaGraphWalker.kindOf(prod);
        if (!pk.startsWith("prim::Constant")) {
            return 0;
        }
        try {
            if (!prod.hasAttributeS("value")) {
                return 0;
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("value");
            org.bytedeco.pytorch.global.torch.JitAttributeKind k =
                    prod.kindOfS("value");
            if (k == null) {
                return 0;
            }
            switch (k.toString()) {
                case "i":
                    return prod.i(sym);
                case "f":
                    return (long) prod.f(sym);
                case "b":
                    // bool 常量是 IValue（JitNode 无 b(Symbol) 访问器）
                    try {
                        IValue ivl = prod.ival(sym);
                        if (ivl != null && !ivl.isNull() && ivl.isBool()) {
                            return ivl.toBool() ? 1 : 0;
                        }
                    } catch (Throwable ignore) {
                        // ignore
                    }
                    return 0;
                default:
                    return 0;
            }
        } catch (Throwable ignore) {
            return 0;
        }
    }

    /** 捕获 ListUnpack / TupleUnpack：把容器展开成多个独立 value。 */
    private static void captureUnpack(JitNode node, InductorIr.Graph ir,
                                       Map<Long, InductorIr.Value> valueMap) {
        ValueArrayRef outs = node.outputs();
        ValueArrayRef ins = node.inputs();
        if (ins.size() < 1) {
            return;
        }
        Value src = ins.get(0);
        List<InductorIr.Value> elems = containerElements(src, valueMap);
        for (int i = 0; i < outs.size(); i++) {
            Value o = outs.get(i);
            if (o == null || o.isNull()) {
                continue;
            }
            if (i < elems.size()) {
                valueMap.put(o.unique(), elems.get(i));
            } else {
                InductorIr.Value iv = ir.newValue(InductorIr.Value.Kind.UNKNOWN);
                iv.name = "unpack" + ir.nextValueId();
                valueMap.put(o.unique(), iv);
            }
        }
    }

    /** 捕获 aten 节点。 */
    private static void captureAtenNode(JitNode node, String kind,
                                         InductorIr.Graph ir,
                                         Map<Long, InductorIr.Value> valueMap) {
        InductorIr.Node n = ir.addNode(kind);

        // ★ 记下 schema 的 overload 名 ★
        //
        // dispatcher 找 schema 时 overload 名必须精确匹配
        // （findSchemaOrThrow("aten::transpose", "") 会抛异常，
        //  它只有 "int" 这个 overload）。
        //
        // 两个来源：
        //   1) 节点自己的 schema（最权威）—— JavaGraphWalker.overloadName
        //   2) kind 里的后缀（aten::transpose.int → "int"）
        n.overload = JavaGraphWalker.overloadName(node);
        if (n.overload.isEmpty()) {
            int dot = kind.lastIndexOf('.');
            if (dot > 0) {
                n.overload = kind.substring(dot + 1);
            }
        }

        ValueArrayRef ins = node.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            InductorIr.Value iv = valueMap.get(v.unique());
            if (iv == null) {
                // 输入还没有被捕获（可能是常量 list / 未知值）。
                iv = ir.newValue(kindOfType(typeName(v)));
                iv.name = "v" + ir.nextValueId();
                valueMap.put(v.unique(), iv);
            }
            n.inputs.add(iv);
        }

        ValueArrayRef outs = node.outputs();
        for (int i = 0; i < outs.size(); i++) {
            Value v = outs.get(i);
            String tn = typeName(v);
            InductorIr.Value iv = ir.newValue(kindOfType(tn));
            iv.name = "t" + ir.nextValueId();
            iv.producer = n;
            valueMap.put(v.unique(), iv);
            n.outputs.add(iv);
        }
    }

    /** 取 list / tuple 容器的元素。 */
    private static List<InductorIr.Value> containerElements(
            Value v, Map<Long, InductorIr.Value> valueMap) {
        List<InductorIr.Value> out = new ArrayList<>();
        if (v == null || v.isNull()) {
            return out;
        }
        JitNode prod = v.node();
        if (prod == null || prod.isNull()) {
            return out;
        }
        String pk = JavaGraphWalker.kindOf(prod);
        if (!pk.contains("Construct") && !"prim::Constant".equals(pk)) {
            return out;
        }
        if ("prim::Constant".equals(pk)) {
            // 常量 tuple：元素是张量常量
            try {
                IValue ivl = prod.ival(Symbol.attr("value"));
                if (ivl != null && !ivl.isNull() && ivl.isTuple()) {
                    org.bytedeco.pytorch.c10.TupleElements elems =
                            ivl.toTupleRef().elements();
                    for (int ei = 0; ei < elems.size(); ei++) {
                        IValue e = elems.get(ei);
                        if (e.isTensor()) {
                            Tensor t = e.toTensor();
                            int nd = (int) t.dim();
                            int[] shape = new int[nd];
                            LongArrayRef sz = t.sizes();
                            for (int k = 0; k < nd; k++) {
                                shape[k] = (int) sz.at(k);
                            }
                            InductorIr.Value ev =
                                    new InductorIr.Value(valueMap.size(),
                                            InductorIr.Value.Kind.TENSOR);
                            ev.name = "constelem" + ev.id;
                            ev.shape = shape;
                            ev.dtype = dtypeOf(t.scalar_type());
                            out.add(ev);
                        }
                    }
                }
            } catch (Throwable e) {
                // ignore
            }
            return out;
        }
        ValueArrayRef pe = prod.inputs();
        for (int i = 0; i < pe.size(); i++) {
            Value e = pe.get(i);
            InductorIr.Value ev = valueMap.get(e.unique());
            if (ev == null) {
                ev = new InductorIr.Value(valueMap.size(), kindOfType(typeName(e)));
                ev.name = "elem" + ev.id;
                valueMap.put(e.unique(), ev);
            }
            out.add(ev);
        }
        return out;
    }

    // ------------------------------------------------------------------
    // 类型工具
    // ------------------------------------------------------------------

    static String typeName(Value v) {
        try {
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp == null || tp.isNull()) {
                return "UnknownType";
            }
            // 注意：Type.TypePtr.get() 返回 Type（不是指针），所以是 tp.get().kind()。
            //
            // ★ 为什么不用 kind() ★
            // JavaCPP 的 Type.kind() 在 trace 出来的图上会返回 null / 抛异常
            // （TorchScript 的 traced value 类型是 "Tensor"/"int"/"bool" 这类
            //  字符串形态，kind() 的 C++ 侧转换对它们不友好）。
            // 但 Type.str() 稳定返回字符串形式，所以我们走 str() 再归一化。
            org.bytedeco.pytorch.Type t = tp.get();
            if (t == null) {
                return "UnknownType";
            }
            String s = t.str() == null ? null : t.str().getString();
            if (s == null || s.isEmpty()) {
                // 兜底：再试一次 kind()
                try {
                    org.bytedeco.pytorch.global.torch.TypeKind k = t.kind();
                    if (k != null) {
                        String n = k.name();
                        return n == null ? "UnknownType" : n;
                    }
                } catch (Throwable ignore) {
                    // fallthrough
                }
                return "UnknownType";
            }
            return normalizeTypeString(s);
        } catch (Throwable e) {
            if (DEBUG_TYPES) {
                e.printStackTrace();
            }
            return "UnknownType";
        }
    }

    /**
     * 把 TorchScript 的类型字符串归一化成 {@link torch.TypeKind} 的名字。
     *
     * <p>trace 出来的图上常见的形态：
     * <pre>
     *   "Tensor"        -&gt; TensorType
     *   "int"           -&gt; IntType
     *   "float"         -&gt; FloatType
     *   "bool"          -&gt; BoolType
     *   "str"           -&gt; StringType
     *   "Qwen3ForCausalLM" -&gt; ClassType
     *   "Tensor[]"      -&gt; ListType
     *   "(Tensor, Tensor)" -&gt; TupleType
     * </pre>
     * 已经带 "Type" 后缀的（"TensorType"、"IntType"…）原样返回。
     */
    static String normalizeTypeString(String s) {
        String t = s.trim();
        // 去掉可能的前缀空格和参数
        if (t.endsWith("Type")) {
            // "TensorType" 之类
            if (t.equals("TensorType") || t.equals("IntType") || t.equals("FloatType")
                    || t.equals("BoolType") || t.equals("StringType")
                    || t.equals("NumberType") || t.equals("ClassType")
                    || t.equals("ListType") || t.equals("TupleType")
                    || t.equals("NoneType")) {
                return t;
            }
        }
        if (t.startsWith("Tensor")) {
            // Tensor / Tensor? / Tensor[]
            return t.contains("[]") ? "ListType" : "TensorType";
        }
        if (t.startsWith("int")) {
            return "IntType";
        }
        if (t.startsWith("float") || t.startsWith("double")) {
            return "FloatType";
        }
        if (t.startsWith("bool")) {
            return "BoolType";
        }
        if (t.startsWith("str")) {
            return "StringType";
        }
        if (t.startsWith("None")) {
            return "NoneType";
        }
        // ★ Device 类型 ★
        //
        // aten::arange 的 device:Device? 参数，trace 图上类型是 "Device"。
        // 不处理的话会落到 UnknownType → 该节点被跳过。
        if (t.startsWith("Device")) {
            return "DeviceType";
        }
        if (t.startsWith("(")) {
            return "TupleType";
        }
        if (t.startsWith("[")) {
            return "ListType";
        }
        // 其它：类名（Module 类）视为 ClassType
        if (!t.isEmpty() && Character.isUpperCase(t.charAt(0))) {
            return "ClassType";
        }
        return "UnknownType";
    }

    /**
     * 把 CPU 张量的原始字节**流式**写进 {@code out}（little-endian 顺序）。
     *
     * <p>与 {@link #readRawBytes} 的区别：这个版本不要求先把整个张量
     * 读进堆里的 {@code byte[]}，而是分块（1MB）写出。
     * 这样单个 600MB 的 embedding 表也只占 1MB 堆。
     *
     * <p>技术要点：和 {@code readRawBytes} 一样，先把张量 view 成
     * 同宽度的整数类型，再用 typed pointer 分块读出。
     *
     * @param cpu    CPU 张量
     * @param out    目标流
     * @param length 期望写出的字节数（必须等于 numel * element_size）
     */
    /**
     * 张量元素的字节宽度。
     *
     * <p>★ 不要用 {@code Tensor.element_size()} ★
     * JavaCPP 的绑定里它对 BFloat16 / Half 返回 1（真实值是 2），
     * 会让所有字节数算成一半。
     */
    static int elementWidth(org.bytedeco.pytorch.global.torch.ScalarType st) {
        // ★ intern()：JavaCPP 的 native 返回值按 ordinal 映射，
        // 直接 switch 会全部落到 case Byte（ordinal 0）。
        // 详见 dtypeOf() 的注释。
        switch (st == null ? null : st.intern()) {
            case BFloat16:
            case Half:    return 2;
            case Float:   return 4;
            case Double:  return 8;
            case Long:    return 8;
            case Int:
            case Float8_e4m3fn:
            case Float8_e5m2: return 4;
            case Short:   return 2;
            case Bool:
            case Byte:
            case Char:    return 1;
            default:
                return 4;
        }
    }

    private static void streamRawBytes(Tensor cpu, java.io.OutputStream out,
                                       long length) throws java.io.IOException {
        // ★ intern()：JavaCPP 的 native 返回值按 ordinal 映射，
        // 直接 switch 会全部落到 case Byte（ordinal 0）。
        // 详见 dtypeOf() 的注释。
        org.bytedeco.pytorch.global.torch.ScalarType st =
                cpu.scalar_type() == null ? null : cpu.scalar_type().intern();
        long n = cpu.numel();

        // 每个元素的字节宽度
        int width;
        switch (st) {
            case BFloat16:
            case Half:    width = 2; break;
            case Float:   width = 4; break;
            case Double:  width = 8; break;
            case Long:    width = 8; break;
            case Int:     width = 4; break;
            case Short:   width = 2; break;
            case Bool:
            case Byte:
            case Char:    width = 1; break;
            default:
                throw new java.io.IOException("不支持的常量 dtype: " + st);
        }
        if (n * width != length) {
            System.err.println("[DEBUG streamRawBytes] st=" + st
                    + " ord=" + st.ordinal() + " n=" + n
                    + " width=" + width + " length=" + length
                    + " elementWidth=" + elementWidth(st)
                    + " numel=" + cpu.numel());
            throw new java.io.IOException("字节数不匹配: n*width=" + (n * width)
                    + " length=" + length + " st=" + st + " n=" + n
                    + " width=" + width + " esz=" + cpu.element_size());
        }

        // 每块处理多少个元素 —— 控制在 ~1MB
        long perChunk = Math.max(1, (1 << 20) / width);
        byte[] buf = new byte[(int) Math.min(perChunk * width, 1 << 20)];

        switch (st) {
            case BFloat16:
            case Half: {
                Tensor v = cpu.view(torch.kShort());
                org.bytedeco.javacpp.ShortPointer p = v.data_ptr_short();
                long done = 0;
                while (done < n) {
                    int cnt = (int) Math.min(perChunk, n - done);
                    for (int i = 0; i < cnt; i++) {
                        short s = p.get(done + i);
                        buf[2 * i] = (byte) (s & 0xFF);
                        buf[2 * i + 1] = (byte) ((s >> 8) & 0xFF);
                    }
                    out.write(buf, 0, cnt * 2);
                    done += cnt;
                }
                break;
            }
            case Float: {
                Tensor v = cpu.view(torch.kInt());
                org.bytedeco.javacpp.IntPointer p = v.data_ptr_int();
                long done = 0;
                while (done < n) {
                    int cnt = (int) Math.min(perChunk, n - done);
                    for (int i = 0; i < cnt; i++) {
                        int x = p.get(done + i);
                        buf[4 * i] = (byte) (x & 0xFF);
                        buf[4 * i + 1] = (byte) ((x >> 8) & 0xFF);
                        buf[4 * i + 2] = (byte) ((x >> 16) & 0xFF);
                        buf[4 * i + 3] = (byte) ((x >> 24) & 0xFF);
                    }
                    out.write(buf, 0, cnt * 4);
                    done += cnt;
                }
                break;
            }
            case Long: {
                Tensor v = cpu.view(torch.kLong());
                org.bytedeco.javacpp.LongPointer p = v.data_ptr_long();
                long done = 0;
                while (done < n) {
                    int cnt = (int) Math.min(perChunk, n - done);
                    for (int i = 0; i < cnt; i++) {
                        long x = p.get(done + i);
                        for (int k = 0; k < 8; k++) {
                            buf[8 * i + k] = (byte) ((x >> (8 * k)) & 0xFF);
                        }
                    }
                    out.write(buf, 0, cnt * 8);
                    done += cnt;
                }
                break;
            }
            case Int: {
                Tensor v = cpu.view(torch.kInt());
                org.bytedeco.javacpp.IntPointer p = v.data_ptr_int();
                long done = 0;
                while (done < n) {
                    int cnt = (int) Math.min(perChunk, n - done);
                    for (int i = 0; i < cnt; i++) {
                        int x = p.get(done + i);
                        for (int k = 0; k < 4; k++) {
                            buf[4 * i + k] = (byte) ((x >> (8 * k)) & 0xFF);
                        }
                    }
                    out.write(buf, 0, cnt * 4);
                    done += cnt;
                }
                break;
            }
            case Bool:
            case Byte:
            case Char: {
                Tensor v = cpu.view(torch.kChar());
                org.bytedeco.javacpp.BytePointer p = v.data_ptr_char();
                long done = 0;
                while (done < n) {
                    int cnt = (int) Math.min(perChunk, n - done);
                    for (int i = 0; i < cnt; i++) {
                        buf[i] = p.get(done + i);
                    }
                    out.write(buf, 0, cnt);
                    done += cnt;
                }
                break;
            }
            default:
                throw new java.io.IOException("不支持的常量 dtype: " + st);
        }
    }

    /**
     * 把 CPU 张量的原始字节读进 {@code dst}（little-endian 顺序）。
     *
     * <p>为什么要这么绕：JavaCPP 生成的 typed accessor（{@code data_ptr_byte()} 等）
     * 会做 dtype 检查，bfloat16 / float16 直接抛异常；而无类型的
     * {@code const_data_ptr().asBuffer()} 因为没有 capacity 信息，buffer 长度是 0。
     *
     * <p>解法：把张量 {@code view} 成同宽度的整数类型，再用对应宽度的
     * integer pointer 读出来。这样对任意 dtype 都成立，且不丢字节。
     *
     * @return 成功返回 true；失败返回 false
     */
    private static boolean readRawBytes(Tensor cpu, byte[] dst) {
        try {
            // ★ intern()：JavaCPP 的 native 返回值按 ordinal 映射，
            // 直接 switch 会全部落到 case Byte（ordinal 0），
            // 于是 bf16 张量被当成 1 字节元素读 —— 字节数会算错一半。
            // 详见 dtypeOf() 的注释。
            org.bytedeco.pytorch.global.torch.ScalarType st =
                    cpu.scalar_type() == null ? null : cpu.scalar_type().intern();
            long n = cpu.numel();
            switch (st) {
                case BFloat16:
                case Half: {
                    Tensor v = cpu.view(torch.kShort());
                    org.bytedeco.javacpp.ShortPointer p = v.data_ptr_short();
                    if (p == null || p.isNull()) return false;
                    for (long i = 0; i < n; i++) {
                        short s = p.get(i);
                        dst[(int) (2 * i)] = (byte) (s & 0xFF);
                        dst[(int) (2 * i + 1)] = (byte) ((s >> 8) & 0xFF);
                    }
                    return true;
                }
                case Float: {
                    Tensor v = cpu.view(torch.kInt());
                    org.bytedeco.javacpp.IntPointer p = v.data_ptr_int();
                    if (p == null || p.isNull()) return false;
                    for (long i = 0; i < n; i++) {
                        int x = p.get(i);
                        dst[(int) (4 * i)] = (byte) (x & 0xFF);
                        dst[(int) (4 * i + 1)] = (byte) ((x >> 8) & 0xFF);
                        dst[(int) (4 * i + 2)] = (byte) ((x >> 16) & 0xFF);
                        dst[(int) (4 * i + 3)] = (byte) ((x >> 24) & 0xFF);
                    }
                    return true;
                }
                case Long: {
                    Tensor v = cpu.view(torch.kLong());
                    org.bytedeco.javacpp.LongPointer p = v.data_ptr_long();
                    if (p == null || p.isNull()) return false;
                    for (long i = 0; i < n; i++) {
                        long x = p.get(i);
                        for (int k = 0; k < 8; k++) {
                            dst[(int) (8 * i + k)] = (byte) ((x >> (8 * k)) & 0xFF);
                        }
                    }
                    return true;
                }
                case Int: {
                    Tensor v = cpu.view(torch.kInt());
                    org.bytedeco.javacpp.IntPointer p = v.data_ptr_int();
                    if (p == null || p.isNull()) return false;
                    for (long i = 0; i < n; i++) {
                        int x = p.get(i);
                        for (int k = 0; k < 4; k++) {
                            dst[(int) (4 * i + k)] = (byte) ((x >> (8 * k)) & 0xFF);
                        }
                    }
                    return true;
                }
                case Bool:
                case Byte:
                case Char: {
                    // bool 是 1 字节；byte/char 也是 1 字节
                    Tensor v = cpu.view(torch.kChar());
                    org.bytedeco.javacpp.BytePointer p = v.data_ptr_char();
                    if (p == null || p.isNull()) return false;
                    for (long i = 0; i < n; i++) {
                        dst[(int) i] = p.get(i);
                    }
                    return true;
                }
                default:
                    return false;
            }
        } catch (Throwable e) {
            return false;
        }
    }

    /** 调试开关：类型探测失败时打印异常。 */
    public static boolean DEBUG_TYPES =
            Boolean.getBoolean("inductor.debugTypes");

    /** 常量捕获失败的原因（调试用）。 */
    public static final List<String> constantFailures =
            new java.util.ArrayList<>();

    /**
     * 设备类型名 → {@code c10::DeviceType} 的序号。
     *
     * <p>★ 序号必须跟 {@code torch/headeronly/core/DeviceType.h} 一致 ★
     * <pre>
     *   CPU=0  CUDA=1  MKLDNN=2  OPENGL=3  OPENCL=4  IDEEP=5  HIP=6
     *   FPGA=7  MAIA=8  XLA=9  Vulkan=10  Metal=11  XPU=12  MPS=13
     *   Meta=14  HPU=15  ...
     * </pre>
     * 注意 MPS = 13（不是 4），Meta = 14（不是 2）。
     */
    static int deviceTypeOrdinal(String name) {
        if (name == null) {
            return 0;
        }
        switch (name) {
            case "cpu":   return 0;
            case "cuda":  return 1;
            case "xpu":   return 12;
            case "mps":   return 13;
            case "meta":  return 14;
            default:      return 0;
        }
    }

    static InductorIr.Value.Kind kindOfType(String typeName) {
        switch (typeName) {
            case "TensorType":
                return InductorIr.Value.Kind.TENSOR;
            case "IntType":
                return InductorIr.Value.Kind.INT;
            case "FloatType":
                return InductorIr.Value.Kind.FLOAT;
            case "BoolType":
                return InductorIr.Value.Kind.BOOL;
            case "NoneType":
                // optional 参数没给值（图里是 None）
                return InductorIr.Value.Kind.NONE;
            case "DeviceType":
            case "Device":
                // Device 参数（arange 的 device:Device?）
                return InductorIr.Value.Kind.DEVICE;
            default:
                return InductorIr.Value.Kind.UNKNOWN;
        }
    }

    /**
     * ScalarType → {@link InductorIr.DType}。
     *
     * <p>★ 必须先 {@code intern()} ★
     *
     * <p>JavaCPP 把 native 返回的 {@code c10::ScalarType} 映射成 Java 枚举时，
     * 是按**数组下标**取的，而不是按枚举的真实数值：
     * <pre>
     *   torch.kBFloat16()          → ScalarType.BFloat16（ordinal 15）
     *   但 native 返回的 ScalarType → 永远是 values()[0] = Byte（ordinal 0）
     * </pre>
     * 实测：
     * <pre>
     *   st = torch.kBFloat16();
     *   st.ordinal() == 0        ← 错的
     *   st.value    == 15       ← 对的
     *   st.intern() == BFloat16 ← 对的
     * </pre>
     *
     * <p>所以 {@code switch (st) { case BFloat16: ... } } 是**永远匹配不到**的
     * —— 它会落到 {@code case Byte}（因为 ordinal 0）。
     *
     * <p>这个 bug 的症状非常隐蔽：
     * <ul>
     *   <li>所有 bf16 权重被标成 uint8；</li>
     *   <li>运行期 dispatcher 按张量实际 dtype 找 kernel，找不到 →
     *       {@code "Failed to create function state object for: rms_norm_uchar"}；</li>
     *   <li>而且**不报错**，只是算错 / 崩。</li>
     * </ul>
     */
    static InductorIr.DType dtypeOf(org.bytedeco.pytorch.global.torch.ScalarType st) {
        if (st == null) {
            return InductorIr.DType.FLOAT32;
        }
        // ★ intern() 才是对的：它按 value 字段找回真正的枚举常量 ★
        org.bytedeco.pytorch.global.torch.ScalarType t = st.intern();
        switch (t) {
            case Float:    return InductorIr.DType.FLOAT32;
            case Double:   return InductorIr.DType.FLOAT64;
            case Half:     return InductorIr.DType.FLOAT16;
            case Long:     return InductorIr.DType.INT64;
            case Int:      return InductorIr.DType.INT32;
            case Short:    return InductorIr.DType.INT16;
            case Char:     return InductorIr.DType.INT8;
            case Byte:     return InductorIr.DType.UINT8;
            case Bool:     return InductorIr.DType.BOOL;
            case BFloat16: return InductorIr.DType.BFLOAT16;
            default:       return InductorIr.DType.FLOAT32;
        }
    }
}
