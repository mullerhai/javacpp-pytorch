package org.bytedeco.pytorch.serving.onnxruntime;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.javacpp.SizeTPointer;
import org.bytedeco.onnxruntime.Env;
import org.bytedeco.onnxruntime.MemoryInfo;
import org.bytedeco.onnxruntime.OrtAllocator;
import org.bytedeco.onnxruntime.OrtApi;
import org.bytedeco.onnxruntime.OrtMemoryInfo;
import org.bytedeco.onnxruntime.OrtRunOptions;
import org.bytedeco.onnxruntime.OrtSession;
import org.bytedeco.onnxruntime.OrtStatus;
import org.bytedeco.onnxruntime.OrtTensorTypeAndShapeInfo;
import org.bytedeco.onnxruntime.OrtTypeInfo;
import org.bytedeco.onnxruntime.OrtValue;
import org.bytedeco.onnxruntime.Session;
import org.bytedeco.onnxruntime.SessionOptions;
import org.bytedeco.onnxruntime.Value;
import org.bytedeco.onnxruntime.global.onnxruntime;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 基于 <b>JavaCPP 的 ONNX Runtime</b>（{@code org.bytedeco:onnxruntime}）的运行时门面。
 *
 * <h2>为什么用 javacpp 而不是官方 {@code com.microsoft.onnxruntime}</h2>
 *
 * <ul>
 *   <li>官方 Java 包只有高层推理接口，<b>不暴露</b>任何 ONNX 算子定义 /
 *       OpSchema / ModelProto 结构，无法做「按官方 schema 映射构造算子」；
 *       而 {@code org.bytedeco:onnx} 提供了完整的官方 {@code OpSchemaRegistry}。</li>
 *   <li>官方 Java 包与 javacpp preset 自带的 {@code ai.onnxruntime.**} 同名类
 *       冲突（66 个类重名），同时引入会导致类初始化失败。</li>
 *   <li>javacpp 绑定的是 ORT 的 <b>C++ API</b>（{@code Ort::}），除了推理，
 *       还能拿到 {@code KernelRegistry}（注册自定义算子）、{@code OpSchema}、
 *       {@code OperatorSet} 等底层能力。</li>
 * </ul>
 *
 * <h2>指针语义要点（实测踩过的坑）</h2>
 *
 * <ul>
 *   <li>{@code OrtValue} 在 javacpp 里是 {@code @Opaque} 的 {@code OrtValue*}，
 *       它<b>本身不是</b>张量数据指针；真正的数据指针要用
 *       {@link OrtApi#GetTensorMutableData} 取。</li>
 *   <li>取到的裸地址必须用 {@code new FloatPointer(pointer)} 包装（复用地址）；
 *       用 {@code new FloatPointer(long)} 会被当成「要分配的字节数」，
 *       直接抛 {@code OutOfMemoryError}。</li>
 *   <li>{@code PointerPointer.put(i, p)} 写入的是 {@code p.address()}；
 *       而 {@code PointerPointer.get(i)} 返回的 {@code Pointer} 的
 *       {@code address()} 才是槽位里存的<b>值</b>。</li>
 *   <li>C API 约定：成功返回 {@code nullptr} 的 {@code OrtStatus}，非空即错误。</li>
 * </ul>
 */
public final class OrtRuntime implements OrtRuntimeBackend {

    private final Env env;
    private final Session session;
    private final OrtApi api;
    private final MemoryInfo cpuMemoryInfo;
    private final OrtMemoryInfo cpuMemoryInfoC;
    private final List<NodeInfo> inputInfos;
    private final List<NodeInfo> outputInfos;
    private boolean closed;

    private OrtRuntime(Env env, Session session, OrtApi api,
                       MemoryInfo cpuMemoryInfo, OrtMemoryInfo cpuMemoryInfoC,
                       List<NodeInfo> inputInfos, List<NodeInfo> outputInfos) {
        this.env = env;
        this.session = session;
        this.api = api;
        this.cpuMemoryInfo = cpuMemoryInfo;
        this.cpuMemoryInfoC = cpuMemoryInfoC;
        this.inputInfos = inputInfos;
        this.outputInfos = outputInfos;
    }

    // =================================================================
    // 构造
    // =================================================================

    /**
     * 从模型文件加载会话（CPU 执行）。
     *
     * <p><b>注意</b>：JavaCPP preset 在 macOS ARM64 上会因 oneDNN 的 JIT 崩溃
     * （{@code bad err=11 in Xbyak::Error}），与模型无关。
     * 跨平台场景请用 {@link OfficialOrtRuntime}。</p>
     */
    public static OrtRuntime load(String modelPath) throws ONNXException {
        return load(modelPath, 1, 1);
    }

    /**
     * 从模型文件加载会话。
     *
     * @param modelPath        模型路径
     * @param intraOpThreads   单 op 内并行线程数（<=0 表示用默认值）
     * @param interOpThreads   op 间并行线程数（<=0 表示用默认值）
     */
    public static OrtRuntime load(String modelPath, int intraOpThreads, int interOpThreads)
            throws ONNXException {
        return load(modelPath, intraOpThreads, interOpThreads, null);
    }

    /**
     * 从模型文件加载会话，可指定执行后端（execution provider）。
     *
     * @param provider "CoreMLExecutionProvider" = 走 Apple GPU（Neural Engine /
     *                GPU）；null / "CPUExecutionProvider" = 纯 CPU。
     */
    public static OrtRuntime load(String modelPath, int intraOpThreads, int interOpThreads,
                                  String provider) throws ONNXException {
        OrtApi api = ortApi();
        Env env = new Env();
        try {
            SessionOptions opts = new SessionOptions();
            if (intraOpThreads > 0) opts.SetIntraOpNumThreads(intraOpThreads);
            if (interOpThreads > 0) opts.SetInterOpNumThreads(interOpThreads);
            // ★ Apple GPU（CoreML EP）★
            //
            // CoreML EP 把 ONNX 子图编译成 CoreML 模型，交给
            // Neural Engine / GPU 跑 —— 这是 macOS 上唯一能真正
            // 用上 GPU 的 ONNX 路径（MPS 不参与 ORT 计算）。
            if (provider != null && !provider.isEmpty()
                    && !provider.toLowerCase(java.util.Locale.ROOT)
                            .contains("cpu")) {
                try {
                    opts.AppendExecutionProvider(provider);
                } catch (Throwable t) {
                    System.err.println("[ONNX] 注册 " + provider + " 失败，回退 CPU: " + t);
                }
            }
            Session session = new Session(env, new BytePointer(modelPath), opts);
            return build(env, session, api);
        } catch (Throwable t) {
            throw new ONNXException("加载 ONNX 模型失败: " + modelPath + " (" + t + ")", t);
        }
    }

    /** 从模型字节加载会话（内存模型，不需要落盘）。 */
    public static OrtRuntime loadFromBytes(byte[] modelBytes, int intraOpThreads, int interOpThreads)
            throws ONNXException {
        OrtApi api = ortApi();
        Env env = new Env();
        try {
            SessionOptions opts = new SessionOptions();
            if (intraOpThreads > 0) opts.SetIntraOpNumThreads(intraOpThreads);
            if (interOpThreads > 0) opts.SetInterOpNumThreads(interOpThreads);
            Session session = new Session(env,
                    new BytePointer(modelBytes), modelBytes.length, opts);
            return build(env, session, api);
        } catch (Throwable t) {
            throw new ONNXException("从字节加载 ONNX 模型失败 (" + t + ")", t);
        }
    }

    private static OrtRuntime build(Env env, Session session, OrtApi api) throws ONNXException {
        MemoryInfo mem = new MemoryInfo("Cpu", onnxruntime.OrtArenaAllocator,
                0, onnxruntime.OrtMemTypeDefault);
        OrtMemoryInfo memC = mem.asOrtMemoryInfo();
        OrtSession handle = session.asOrtSession();
        List<NodeInfo> inInfos = queryIoInfos(api, handle, true);
        List<NodeInfo> outInfos = queryIoInfos(api, handle, false);
        return new OrtRuntime(env, session, api, mem, memC, inInfos, outInfos);
    }

    private static OrtApi ortApi() {
        OrtApi api = onnxruntime.GetApi();
        if (api == null || api.isNull()) {
            throw new IllegalStateException(
                    "无法获取 ONNX Runtime 的 OrtApi —— 原生库是否已加载？");
        }
        return api;
    }

    // =================================================================
    // 元信息
    // =================================================================

    @Override
    public String name() {
        return "javacpp(org.bytedeco.onnxruntime)";
    }

    /** 图输入名（按 ORT 顺序）。 */
    @Override
    public List<String> getInputNames() {
        List<String> names = new ArrayList<>();
        for (NodeInfo ni : inputInfos) names.add(ni.getTypeString());
        return names;
    }

    /** 图输出名（按 ORT 顺序）。 */
    @Override
    public List<String> getOutputNames() {
        List<String> names = new ArrayList<>();
        for (NodeInfo ni : outputInfos) names.add(ni.getTypeString());
        return names;
    }

    /** 输入元信息（名字 / shape / 元素类型）。 */
    @Override
    public List<NodeInfo> getInputInfos() {
        return inputInfos;
    }

    /** 输出元信息（名字 / shape / 元素类型）。 */
    @Override
    public List<NodeInfo> getOutputInfos() {
        return outputInfos;
    }

    /**
     * 通过 {@code OrtApi::SessionGetInputCount / SessionGetOutputCount}、
     * {@code SessionGetInputName}、{@code SessionGetInputTypeInfo} 取名字与类型信息。
     */
    private static List<NodeInfo> queryIoInfos(OrtApi api, OrtSession handle, boolean input)
            throws ONNXException {
        List<NodeInfo> infos = new ArrayList<>();
        try {
            SizeTPointer count = new SizeTPointer(1);
            OrtStatus cntSt = input ? api.SessionGetInputCount(handle, count)
                                    : api.SessionGetOutputCount(handle, count);
            if (cntSt != null) {
                throw new ONNXException("读取模型 IO 数量失败: "
                        + api.GetErrorMessage().call(cntSt).getString());
            }
            long n = count.get(0);
            OrtAllocator allocator = new OrtAllocator();
            if (api.GetAllocatorWithDefaultOptions(allocator) != null) {
                throw new ONNXException("获取 ORT 默认分配器失败");
            }
            for (long i = 0; i < n; i++) {
                String name;
                BytePointer namePtr = new BytePointer();
                OrtStatus nameSt = input
                        ? api.SessionGetInputName(handle, i, allocator, namePtr)
                        : api.SessionGetOutputName(handle, i, allocator, namePtr);
                name = (nameSt == null) ? namePtr.getString()
                        : ((input ? "input_" : "output_") + i);

                long[] shape = new long[0];
                ONNXTensorType elemType = ONNXTensorType.UNKNOWN;
                PointerPointer typeInfoPtr = new PointerPointer(1);
                OrtStatus tiSt = input
                        ? api.SessionGetInputTypeInfo(handle, i, typeInfoPtr)
                        : api.SessionGetOutputTypeInfo(handle, i, typeInfoPtr);
                if (tiSt == null && typeInfoPtr.get(0) != null) {
                    OrtTypeInfo ti = new OrtTypeInfo(typeInfoPtr.get(0));
                    PointerPointer tensorInfoPtr = new PointerPointer(1);
                    if (api.CastTypeInfoToTensorInfo(ti, tensorInfoPtr) == null
                            && tensorInfoPtr.get(0) != null) {
                        OrtTensorTypeAndShapeInfo tsi =
                                new OrtTensorTypeAndShapeInfo(tensorInfoPtr.get(0));
                        SizeTPointer dimCount = new SizeTPointer(1);
                        if (api.GetDimensionsCount(tsi, dimCount) == null) {
                            long dc = dimCount.get(0);
                            long[] dims = new long[(int) dc];
                            if (dc > 0 && api.GetDimensions(tsi, dims, dc) == null) {
                                shape = dims;
                            }
                        }
                        org.bytedeco.javacpp.IntPointer et = new org.bytedeco.javacpp.IntPointer(1);
                        if (api.GetTensorElementType(tsi, et) == null) {
                            elemType = ONNXTensorType.fromValue(et.get(0));
                        }
                    }
                }
                infos.add(new NodeInfo(name, shape, elemType));
            }
        } catch (ONNXException e) {
            throw e;
        } catch (Throwable t) {
            throw new ONNXException("读取模型 IO 元信息失败: " + t, t);
        }
        return infos;
    }

    // =================================================================
    // 推理
    // =================================================================

    /**
     * 跑一次推理。
     *
     * @param inputs  输入张量（名字 -> 数据 + shape）
     * @return        输出张量（名字 -> 数据 + shape）
     */
    @Override
    public Map<String, OrtTensor> run(Map<String, OrtTensor> inputs) throws ONNXException {
        checkNotClosed();
        if (inputs == null || inputs.isEmpty()) {
            throw new IllegalArgumentException("inputs 不能为空");
        }
        try {
            int n = inputs.size();
            PointerPointer inNames = new PointerPointer(n);
            PointerPointer inVals = new PointerPointer(n);
            // ORT 的 CreateTensorWithDataAsOrtValue 不复制数据，只持有指针。
            // 必须把持有 native 内存的 Pointer 一直保活到 Run 结束之后，
            // 否则 javacpp 传入 Java 数组时用的临时 buffer 会被释放，
            // ORT 读到已释放内存（Gather 的 idx=-4722… 之类的垃圾值）。
            List<OrtTensor.Holder> holders = new ArrayList<>(n);
            int i = 0;
            for (Map.Entry<String, OrtTensor> e : inputs.entrySet()) {
                inNames.put(i, new BytePointer(e.getKey()));
                OrtTensor.Holder h = e.getValue().toOrtValue(this);
                holders.add(h);
                inVals.put(i, h.value.asOrtValue());
                i++;
            }
            int outCount = outputInfos.size();
            PointerPointer outNames = new PointerPointer(outCount);
            PointerPointer outVals = new PointerPointer(outCount);
            for (int k = 0; k < outCount; k++) {
                outNames.put(k, new BytePointer(outputInfos.get(k).getTypeString()));
                outVals.put(k, null);
            }
            OrtStatus st = api.Run(session.asOrtSession(), new OrtRunOptions(),
                    inNames, inVals, n, outNames, outCount, outVals);
            if (st != null) {
                throw new ONNXException("ONNX Runtime 推理失败: "
                        + api.GetErrorMessage().call(st).getString());
            }
            Map<String, OrtTensor> out = new LinkedHashMap<>();
            for (int k = 0; k < outCount; k++) {
                OrtValue ov = new OrtValue(outVals.get(k));
                out.put(outputInfos.get(k).getTypeString(), readTensor(ov));
            }
            // 保持引用直到推理结束，避免 GC 提前回收输入 buffer
            if (!holders.isEmpty()) {
                holders.get(0).owner.getPointer();
            }
            return out;
        } catch (ONNXException e) {
            throw e;
        } catch (Throwable t) {
            throw new ONNXException("ONNX Runtime 推理异常: " + t, t);
        }
    }

    /** 从 OrtValue 读出张量（按张量自身的元素类型）。 */
    private OrtTensor readTensor(OrtValue value) {
        PointerPointer raw = new PointerPointer(1);
        OrtStatus st = api.GetTensorMutableData(value, raw);
        if (st != null) {
            throw new ONNXException("读取张量数据失败: "
                    + api.GetErrorMessage().call(st).getString());
        }
        Pointer p = raw.get(0);
        // 注意：必须用 new FloatPointer(pointer) 包装（复用已有地址），
        // 不能用 new FloatPointer(long)（那会被当成要分配的字节数）。
        long[] shape = currentShape(value);
        long numel = 1;
        for (long d : shape) numel *= d;
        int n = (int) numel;
        if (n <= 0) n = 0;
        ONNXTensorType et = currentElementType(value);
        return new OrtTensor(copyOut(p, n, et), shape, et);
    }

    /** 取输出张量的元素类型。 */
    private ONNXTensorType currentElementType(OrtValue value) {
        try {
            PointerPointer tiPtr = new PointerPointer(1);
            if (api.GetTensorTypeAndShape(value, tiPtr) == null && tiPtr.get(0) != null) {
                OrtTensorTypeAndShapeInfo tsi = new OrtTensorTypeAndShapeInfo(tiPtr.get(0));
                org.bytedeco.javacpp.IntPointer et = new org.bytedeco.javacpp.IntPointer(1);
                if (api.GetTensorElementType(tsi, et) == null) {
                    return ONNXTensorType.fromValue(et.get(0));
                }
            }
        } catch (Throwable ignored) {
        }
        return ONNXTensorType.FLOAT;
    }

    /** 按元素类型把原生内存读成 Java 数组。 */
    private static Object copyOut(Pointer p, int n, ONNXTensorType type) {
        switch (type) {
            case INT64: {
                long[] out = new long[n];
                new org.bytedeco.javacpp.LongPointer(p).get(out);
                return out;
            }
            case INT32: {
                int[] out = new int[n];
                new org.bytedeco.javacpp.IntPointer(p).get(out);
                return out;
            }
            case DOUBLE: {
                double[] out = new double[n];
                new org.bytedeco.javacpp.DoublePointer(p).get(out);
                return out;
            }
            case BOOL: {
                byte[] out = new byte[n];
                new org.bytedeco.javacpp.BytePointer(p).get(out);
                return out;
            }
            case INT8: {
                byte[] out = new byte[n];
                new org.bytedeco.javacpp.BytePointer(p).get(out);
                return out;
            }
            default: {
                float[] out = new float[n];
                new org.bytedeco.javacpp.FloatPointer(p).get(out);
                return out;
            }
        }
    }

    /** 取输出张量的 shape（走 TypeInfo）。 */
    private long[] currentShape(OrtValue value) {
        try {
            PointerPointer tiPtr = new PointerPointer(1);
            if (api.GetTensorTypeAndShape(value, tiPtr) == null && tiPtr.get(0) != null) {
                OrtTensorTypeAndShapeInfo tsi = new OrtTensorTypeAndShapeInfo(tiPtr.get(0));
                SizeTPointer dc = new SizeTPointer(1);
                if (api.GetDimensionsCount(tsi, dc) == null && dc.get(0) > 0) {
                    long[] dims = new long[(int) dc.get(0)];
                    if (api.GetDimensions(tsi, dims, dc.get(0)) == null) {
                        return dims;
                    }
                }
            }
        } catch (Throwable ignored) {
        }
        return new long[0];
    }

    // =================================================================
    // 生命周期
    // =================================================================

    private void checkNotClosed() {
        if (closed) throw new IllegalStateException("会话已关闭");
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        try { session.close(); } catch (Throwable ignored) { }
        try { env.close(); } catch (Throwable ignored) { }
    }

    /**
     * 一张张量（数据 + shape + 元素类型）。
     *
     * <p>数据可以是 {@code float[]} / {@code long[]} / {@code int[]} / {@code double[]}
     * / {@code byte[]}（bool）。推荐场景里特征索引是 {@code int64}，
     * 必须保留原始 dtype —— 喂错 dtype，ORT 会直接报
     * "Unexpected input data type. Actual: (tensor(float)), expected: (tensor(int64))"。
     */
    public static final class OrtTensor {
        public final Object data;
        public final long[] shape;
        /** 元素类型；{@code null} 表示按数据类���推断。 */
        public final ONNXTensorType type;

        public OrtTensor(float[] data, long[] shape) {
            this(data, shape, ONNXTensorType.FLOAT);
        }

        public OrtTensor(long[] data, long[] shape) {
            this(data, shape, ONNXTensorType.INT64);
        }

        public OrtTensor(int[] data, long[] shape) {
            this(data, shape, ONNXTensorType.INT32);
        }

        public OrtTensor(double[] data, long[] shape) {
            this(data, shape, ONNXTensorType.DOUBLE);
        }

        public OrtTensor(byte[] data, long[] shape) {
            this(data, shape, ONNXTensorType.BOOL);
        }

        public OrtTensor(Object data, long[] shape, ONNXTensorType type) {
            this.data = data;
            this.shape = shape;
            this.type = type;
        }

        /** 按数据类��推断元素类型。 */
        public static ONNXTensorType inferType(Object data) {
            if (data instanceof float[]) return ONNXTensorType.FLOAT;
            if (data instanceof long[]) return ONNXTensorType.INT64;
            if (data instanceof int[]) return ONNXTensorType.INT32;
            if (data instanceof double[]) return ONNXTensorType.DOUBLE;
            if (data instanceof byte[]) return ONNXTensorType.BOOL;
            if (data instanceof short[]) return ONNXTensorType.INT16;
            return ONNXTensorType.FLOAT;
        }

        /**
         * 转成 ORT 的 Value（按声明的元素类型创建张量）。
         *
         * <p><b>关键</b>：ORT 的 {@code CreateTensorWithDataAsOrtValue} <b>不复制</b>数据，
         * 只是记住用户 buffer 的指针。所以必须用 {@code *Pointer} 显式持有 native 内存，
         * 并且在 {@code Run} 完成之前保持该 Pointer 存活 —— 否则 javacpp 传入 Java 数组时
         * 分配的临时 native buffer 会在调用返回后被释放，ORT 读到的是已释放内存
         * （表现为 Gather 的 "indices element out of data bounds, idx=-4722…"，即垃圾值）。
         *
         * <p>返回的 {@link Holder} 里 {@code owner} 就是持有内存的那个 Pointer。</p>
         */
        Holder toOrtValue(OrtRuntime rt) {
            ONNXTensorType t = type != null ? type : inferType(data);
            Pointer owner;
            Pointer shapeOwner;
            Value value;
            org.bytedeco.javacpp.LongPointer shapePtr =
                    new org.bytedeco.javacpp.LongPointer(shape);
            shapeOwner = shapePtr;
            long n = shape.length > 0 ? shape[0] : 0;
            for (int k = 1; k < shape.length; k++) n *= shape[k];

            if (data instanceof float[]) {
                float[] f = (float[]) data;
                owner = new org.bytedeco.javacpp.FloatPointer(f);
                value = Value.CreateTensorFloat(rt.cpuMemoryInfoC,
                        (org.bytedeco.javacpp.FloatPointer) owner, f.length,
                        shapePtr, shape.length);
            } else if (data instanceof long[]) {
                long[] l = (long[]) data;
                owner = new org.bytedeco.javacpp.LongPointer(l);
                value = Value.CreateTensorLong(rt.cpuMemoryInfoC,
                        (org.bytedeco.javacpp.LongPointer) owner, l.length,
                        shapePtr, shape.length);
            } else if (data instanceof int[]) {
                int[] i = (int[]) data;
                owner = new org.bytedeco.javacpp.IntPointer(i);
                value = Value.CreateTensorInt(rt.cpuMemoryInfoC,
                        (org.bytedeco.javacpp.IntPointer) owner, i.length,
                        shapePtr, shape.length);
            } else if (data instanceof double[]) {
                double[] d = (double[]) data;
                owner = new org.bytedeco.javacpp.DoublePointer(d);
                value = Value.CreateTensorDouble(rt.cpuMemoryInfoC,
                        (org.bytedeco.javacpp.DoublePointer) owner, d.length,
                        shapePtr, shape.length);
            } else if (data instanceof byte[]) {
                byte[] b = (byte[]) data;
                owner = new org.bytedeco.javacpp.BytePointer(b);
                value = Value.CreateTensorByte(rt.cpuMemoryInfoC,
                        (org.bytedeco.javacpp.BytePointer) owner, b.length,
                        shapePtr, shape.length);
            } else if (data instanceof short[]) {
                short[] s = (short[]) data;
                owner = new org.bytedeco.javacpp.ShortPointer(s);
                value = Value.CreateTensorShort(rt.cpuMemoryInfoC,
                        (org.bytedeco.javacpp.ShortPointer) owner, s.length,
                        shapePtr, shape.length);
            } else {
                throw new UnsupportedOperationException(
                        "不支持的 ONNX 张量数据类型: "
                                + (data == null ? "null" : data.getClass().getSimpleName()));
            }
            return new Holder(value, owner, shapeOwner);
        }

        /** ORT Value + 持有其数据内存的 Pointer。 */
        static final class Holder {
            final Value value;
            final Pointer owner;
            final Pointer shapeOwner;

            Holder(Value value, Pointer owner, Pointer shapeOwner) {
                this.value = value;
                this.owner = owner;
                this.shapeOwner = shapeOwner;
            }
        }

        @Override
        public String toString() {
            return "shape=" + Arrays.toString(shape) + " type=" + type + " data="
                    + (data instanceof float[] ? Arrays.toString((float[]) data)
                                               : String.valueOf(data));
        }
    }
}
