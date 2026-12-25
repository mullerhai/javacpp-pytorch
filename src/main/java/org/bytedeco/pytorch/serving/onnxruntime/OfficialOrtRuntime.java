package org.bytedeco.pytorch.serving.onnxruntime;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.ShortBuffer;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 基于<b>官方</b> ONNX Runtime Java 包（{@code com.microsoft.onnxruntime}）的推理后端。
 *
 * <h2>为什么默认用官方包而不是 JavaCPP preset</h2>
 *
 * <p>JavaCPP preset（{@code org.bytedeco:onnxruntime 1.28}）在 macOS Apple Silicon
 * 上<b>加载任何模型都会 SIGABRT</b>：</p>
 *
 * <pre>{@code
 * bad err=11 in Xbyak::Error
 * }</pre>
 *
 * <p>根因是 preset 的 {@code @Properties(inherit=)} 链里带着 oneDNN（dnnl 3.13），
 * 而 oneDNN 在 macOS ARM64 上做 JIT 汇编（Xbyak）时直接 abort。这**与模型无关**
 * —— 连 {@code [1,4] + 1} 的玩具模型都加载不了。</p>
 *
 * <p>官方包自带一份**不含 oneDNN** 的 ORT 原生库
 * （{@code ai/onnxruntime/native/osx-aarch64/libonnxruntime.dylib}），
 * 在同一台机器上加载 + 推理完全正常。</p>
 *
 * <h2>类路径冲突</h2>
 *
 * <p>官方 jar 与 JavaCPP preset jar <b>都带</b> {@code ai/onnxruntime.**} 包。
 * 官方 jar 必须排在 classpath <b>前面</b>，否则官方类会被 preset 的同名类遮蔽，
 * 表现为 {@code NoClassDefFoundError} 或 preset 版的 dnnl 崩溃。
 * 依赖顺序在 {@code pom.xml} 里通过声明次序控制。</p>
 *
 * <h2>算子 schema 映射怎么办</h2>
 *
 * <p>不受影响 —— 「按官方 schema 映射构造算子」由 C++ 侧的
 * {@code org.bytedeco:onnx}（{@code OpSchemaRegistry}）承担，
 * 那部分只解析 protobuf，不需要 ORT 运行时。</p>
 *
 * @see OrtRuntimeBackend
 * @see OrtRuntime JavaCPP 版后端
 */
public final class OfficialOrtRuntime implements OrtRuntimeBackend {

    private final OrtEnvironment env;
    private final OrtSession session;
    private final List<NodeInfo> inputInfos;
    private final List<NodeInfo> outputInfos;
    private boolean closed;

    private OfficialOrtRuntime(OrtEnvironment env, OrtSession session,
                              List<NodeInfo> inputInfos,
                              List<NodeInfo> outputInfos) {
        this.env = env;
        this.session = session;
        this.inputInfos = inputInfos;
        this.outputInfos = outputInfos;
    }

    // =================================================================
    // 构造
    // =================================================================

    /**
     * 从模型文件加载会话（CPU 执行）。
     *
     * @param modelPath        模型路径
     * @param intraOpThreads   单 op 内并行线程数（<=0 表示用默认值）
     * @param interOpThreads   op 间并行线程数（<=0 表示用默认值）
     */
    public static OfficialOrtRuntime load(String modelPath, int intraOpThreads,
                                          int interOpThreads) throws ONNXException {
        return load(modelPath, intraOpThreads, interOpThreads, false);
    }

    /**
     * 从模型文件加载会话，可选择是否启用 <b>CoreML 执行后端</b>（Apple GPU）。
     *
     * <p>★ 为什么 CoreML ★：ONNX Runtime 在 macOS 上唯一能真正用上
     * Apple GPU / Neural Engine 的路径就是 CoreML EP —— MPS 不参与
     * ORT 的计算，CoreML 会把 ONNX 子图编译成 CoreML 模型交给
     * Metal / ANE 执行。</p>
     *
     * @param useCoreML true = 注册 CoreMLExecutionProvider
     */
    public static OfficialOrtRuntime load(String modelPath, int intraOpThreads,
                                          int interOpThreads, boolean useCoreML)
            throws ONNXException {
        try {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
            if (intraOpThreads > 0) opts.setIntraOpNumThreads(intraOpThreads);
            if (interOpThreads > 0) opts.setInterOpNumThreads(interOpThreads);
            if (useCoreML) {
                try {
                    opts.addCoreML();
                    System.out.println("[ONNX] 已注册 CoreMLExecutionProvider"
                            + "（Apple GPU / Neural Engine）");
                } catch (Throwable t) {
                    System.err.println("[ONNX] 注册 CoreML 失败，回退 CPU: " + t);
                }
            }
            OrtSession session = env.createSession(modelPath, opts);
            return build(env, session);
        } catch (OrtException e) {
            throw new ONNXException("加载 ONNX 模型失败: " + modelPath
                    + " (" + e.getMessage() + ")", e);
        } catch (Throwable t) {
            throw new ONNXException("加载 ONNX 模型失败: " + modelPath + " (" + t + ")", t);
        }
    }

    public static OfficialOrtRuntime load(String modelPath) throws ONNXException {
        return load(modelPath, 1, 1);
    }

    /** 从模型字节加载会话（内存模型，不需要落盘）。 */
    public static OfficialOrtRuntime loadFromBytes(byte[] modelBytes,
                                                   int intraOpThreads,
                                                   int interOpThreads)
            throws ONNXException {
        try {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
            if (intraOpThreads > 0) opts.setIntraOpNumThreads(intraOpThreads);
            if (interOpThreads > 0) opts.setInterOpNumThreads(interOpThreads);
            OrtSession session = env.createSession(modelBytes, opts);
            return build(env, session);
        } catch (Throwable t) {
            throw new ONNXException("从字节加载 ONNX 模型失败 (" + t + ")", t);
        }
    }

    private static OfficialOrtRuntime build(OrtEnvironment env, OrtSession session)
            throws ONNXException, OrtException {
        List<NodeInfo> in = new ArrayList<>();
        for (Map.Entry<String, ai.onnxruntime.NodeInfo> e : session.getInputInfo().entrySet()) {
            in.add(toNodeInfo(e.getKey(), e.getValue()));
        }
        List<NodeInfo> out = new ArrayList<>();
        for (Map.Entry<String, ai.onnxruntime.NodeInfo> e : session.getOutputInfo().entrySet()) {
            out.add(toNodeInfo(e.getKey(), e.getValue()));
        }
        return new OfficialOrtRuntime(env, session, in, out);
    }

    private static NodeInfo toNodeInfo(String name, ai.onnxruntime.NodeInfo src)
            throws ONNXException {
        ai.onnxruntime.ValueInfo info = src.getInfo();
        if (!(info instanceof ai.onnxruntime.TensorInfo)) {
            throw new ONNXException("模型 IO 不是张量类型: " + name
                    + " (" + info.getClass().getSimpleName() + ")");
        }
        ai.onnxruntime.TensorInfo ti = (ai.onnxruntime.TensorInfo) info;
        ONNXTensorType et = fromJavaType(ti.type);
        return new NodeInfo(name, ti.getShape(), et);
    }

    /**
     * 把官方 API 的 {@code OnnxJavaType} 映射到本项目的 {@link ONNXTensorType}。
     *
     * <p>官方用「Java 类型」描述（{@code FLOAT} / {@code INT64} …），
     * 而 ONNX 的元素类型编号是另一套（{@code FLOAT} = 1、{@code INT64} = 7 …），
     * 两者不能直接换算，必须逐个映射。</p>
     */
    private static ONNXTensorType fromJavaType(ai.onnxruntime.OnnxJavaType t) {
        if (t == null) return ONNXTensorType.UNKNOWN;
        switch (t) {
            case FLOAT:    return ONNXTensorType.FLOAT;
            case DOUBLE:   return ONNXTensorType.DOUBLE;
            case INT64:    return ONNXTensorType.INT64;
            case INT32:    return ONNXTensorType.INT32;
            case INT16:    return ONNXTensorType.INT16;
            case INT8:     return ONNXTensorType.INT8;
            case UINT8:    return ONNXTensorType.UINT8;
            case BOOL:     return ONNXTensorType.BOOL;
            case STRING:   return ONNXTensorType.STRING;
            case BFLOAT16: return ONNXTensorType.BFLOAT16;
            case FLOAT16:  return ONNXTensorType.FLOAT16;
            default:       return ONNXTensorType.UNKNOWN;
        }
    }

    // =================================================================
    // 元信息
    // =================================================================

    @Override
    public String name() {
        return "official(com.microsoft.onnxruntime)";
    }

    @Override
    public List<String> getInputNames() {
        List<String> names = new ArrayList<>();
        for (NodeInfo ni : inputInfos) names.add(ni.getTypeString());
        return names;
    }

    @Override
    public List<String> getOutputNames() {
        List<String> names = new ArrayList<>();
        for (NodeInfo ni : outputInfos) names.add(ni.getTypeString());
        return names;
    }

    @Override
    public List<NodeInfo> getInputInfos() {
        return inputInfos;
    }

    @Override
    public List<NodeInfo> getOutputInfos() {
        return outputInfos;
    }

    // =================================================================
    // 推理
    // =================================================================

    @Override
    public Map<String, OrtRuntime.OrtTensor> run(Map<String, OrtRuntime.OrtTensor> inputs)
            throws ONNXException {
        if (closed) throw new IllegalStateException("会话已关闭");
        if (inputs == null || inputs.isEmpty()) {
            throw new IllegalArgumentException("inputs 不能为空");
        }
        try {
            Map<String, OnnxTensor> feeds = new LinkedHashMap<>();
            for (Map.Entry<String, OrtRuntime.OrtTensor> e : inputs.entrySet()) {
                feeds.put(e.getKey(), toOnnxTensor(this.env, e.getValue()));
            }
            Map<String, OrtRuntime.OrtTensor> out = new LinkedHashMap<>();
            try (OrtSession.Result r = session.run(feeds)) {
                for (Map.Entry<String, OnnxValue> e : r) {
                    out.put(e.getKey(), fromOnnxValue(e.getValue()));
                }
            }
            return out;
        } catch (OrtException e) {
            throw new ONNXException("ONNX Runtime 推理失败: " + e.getMessage(), e);
        } catch (Throwable t) {
            throw new ONNXException("ONNX Runtime 推理异常: " + t, t);
        }
    }

    /** 把项目的 OrtTensor 转成官方 API 的 OnnxTensor。 */
    private static OnnxTensor toOnnxTensor(OrtEnvironment env, OrtRuntime.OrtTensor t)
            throws OrtException {
        Object data = t.data;
        long[] shape = t.shape != null && t.shape.length > 0 ? t.shape : new long[]{1L};
        ONNXTensorType et = t.type != null ? t.type : OrtRuntime.OrtTensor.inferType(data);
        switch (et) {
            case FLOAT: {
                float[] f = (float[]) data;
                return OnnxTensor.createTensor(env, FloatBuffer.wrap(f), shape);
            }
            case DOUBLE: {
                double[] d = (double[]) data;
                return OnnxTensor.createTensor(env, java.nio.DoubleBuffer.wrap(d), shape);
            }
            case INT64: {
                long[] l = (long[]) data;
                return OnnxTensor.createTensor(env, LongBuffer.wrap(l), shape);
            }
            case INT32: {
                int[] i = (int[]) data;
                return OnnxTensor.createTensor(env, IntBuffer.wrap(i), shape);
            }
            case INT16: {
                short[] s = (short[]) data;
                return OnnxTensor.createTensor(env, ShortBuffer.wrap(s), shape);
            }
            case BOOL: {
                byte[] b = (byte[]) data;
                return OnnxTensor.createTensor(env, ByteBuffer.wrap(b), shape);
            }
            default:
                throw new ONNXException("官方 ORT 后端暂不支持的元素类型: " + et);
        }
    }

    /** 把官方 API 的输出转回项目的 OrtTensor。 */
    private static OrtRuntime.OrtTensor fromOnnxValue(OnnxValue v) throws OrtException {
        if (!(v instanceof OnnxTensor)) {
            throw new ONNXException("ONNX 输出不是张量: " + v.getType());
        }
        OnnxTensor t = (OnnxTensor) v;
        Object raw = t.getValue();
        long[] shape = t.getInfo().getShape();
        ONNXTensorType et = fromJavaType(t.getInfo().type);
        // 官方 API 的 getValue() 对多维张量返回的是嵌套数组（Object[]），
        // 这里统一拍平成一维，与 JavaCPP 后端保持一致的语义。
        Object flat = flatten(raw);
        return new OrtRuntime.OrtTensor(flat, shape, et);
    }

    /** 把嵌套数组拍平成一维 typed array。 */
    private static Object flatten(Object raw) {
        if (raw instanceof float[]) return raw;
        if (raw instanceof double[]) return raw;
        if (raw instanceof long[]) return raw;
        if (raw instanceof int[]) return raw;
        if (raw instanceof short[]) return raw;
        if (raw instanceof byte[]) return raw;
        if (raw instanceof Object[]) {
            Object[] arr = (Object[]) raw;
            if (arr.length == 0) return new float[0];
            Object first = flatten(arr[0]);
            if (first instanceof float[]) {
                float[] out = new float[arr.length * ((float[]) first).length];
                int off = 0;
                for (Object o : arr) {
                    float[] f = (float[]) flatten(o);
                    System.arraycopy(f, 0, out, off, f.length);
                    off += f.length;
                }
                return out;
            }
            if (first instanceof long[]) {
                long[] out = new long[arr.length * ((long[]) first).length];
                int off = 0;
                for (Object o : arr) {
                    long[] f = (long[]) flatten(o);
                    System.arraycopy(f, 0, out, off, f.length);
                    off += f.length;
                }
                return out;
            }
            if (first instanceof int[]) {
                int[] out = new int[arr.length * ((int[]) first).length];
                int off = 0;
                for (Object o : arr) {
                    int[] f = (int[]) flatten(o);
                    System.arraycopy(f, 0, out, off, f.length);
                    off += f.length;
                }
                return out;
            }
            if (first instanceof double[]) {
                double[] out = new double[arr.length * ((double[]) first).length];
                int off = 0;
                for (Object o : arr) {
                    double[] f = (double[]) flatten(o);
                    System.arraycopy(f, 0, out, off, f.length);
                    off += f.length;
                }
                return out;
            }
            if (first instanceof short[]) {
                short[] out = new short[arr.length * ((short[]) first).length];
                int off = 0;
                for (Object o : arr) {
                    short[] f = (short[]) flatten(o);
                    System.arraycopy(f, 0, out, off, f.length);
                    off += f.length;
                }
                return out;
            }
            if (first instanceof byte[]) {
                byte[] out = new byte[arr.length * ((byte[]) first).length];
                int off = 0;
                for (Object o : arr) {
                    byte[] f = (byte[]) flatten(o);
                    System.arraycopy(f, 0, out, off, f.length);
                    off += f.length;
                }
                return out;
            }
        }
        throw new ONNXException("无法识别的 ONNX 输出结构: "
                + (raw == null ? "null" : raw.getClass().getName()));
    }

    // =================================================================
    // 生命周期
    // =================================================================

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        try { session.close(); } catch (Throwable ignored) { }
    }
}
