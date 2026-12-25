package org.bytedeco.pytorch.serving.onnxruntime;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.options.ONNXOptions;

import org.bytedeco.pytorch.serving.onnxruntime.OfficialOrtRuntime;
import org.bytedeco.pytorch.serving.onnxruntime.OrtRuntimeBackend;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaValidator;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.from_blob;
import static org.bytedeco.pytorch.global.torch.kCPU;

/**
 * ONNX Runtime session wrapper for JavaCPP PyTorch.
 *
 * <h2>运行时实现</h2>
 *
 * <p>底层用 <b>JavaCPP 的 ONNX Runtime</b>（{@code org.bytedeco:onnxruntime}），
 * 它绑定的是 ORT 的 C++ API（{@code Ort::}），包含<b>全部官方原生算子</b>
 * （Attention、RMSNormalization、ScatterND、GridSample …），并且和
 * {@code org.bytedeco:onnx} 的官方 {@code OpSchemaRegistry} 配套，
 * 可以做到「按官方 schema 映射构造 / 校验算子」。
 *
 * <p>不再使用官方 {@code com.microsoft.onnxruntime}：它的 Java 包不暴露任何
 * 算子定义，且与 JavaCPP preset 自带的 {@code ai.onnxruntime.**} 有 66 个同名类冲突。
 *
 * <h2>Supported Operations</h2>
 *
 * <ul>
 *   <li>Model loading from file/path/bytes</li>
 *   <li>Session creation with configurable execution providers</li>
 *   <li>Inference with {@link Tensor} inputs</li>
 *   <li>Conversion between JavaCPP {@link Tensor} and ONNX tensors</li>
 *   <li>Input/output metadata extraction</li>
 *   <li>nn.Module wrapper creation</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Load model
 * ONNXSession session = ONNXSession.load("model.onnx");
 *
 * // Get metadata
 * ONNXModelInfo info = session.getModelInfo();
 * System.out.println("Inputs: " + info.getInputNames());
 * System.out.println("Outputs: " + info.getOutputNames());
 *
 * // Run inference with Tensor
 * Tensor input = ...; // JavaCPP Tensor
 * Map<String, Tensor> inputs = new HashMap<>();
 * inputs.put(info.getInputNames().get(0), input);
 * Map<String, Tensor> outputs = session.run(inputs);
 *
 * // Convert to PyTorch nn.Module wrapper
 * org.bytedeco.pytorch.nn.Module module = session.toModule();
 *
 * session.close();
 * }</pre>
 *
 * @see <a href="https://onnxruntime.ai/docs/">ONNX Runtime Documentation</a>
 */
public class ONNXSession implements AutoCloseable {

    private final OrtRuntimeBackend runtime;
    private final ONNXModelInfo modelInfo;
    private final ONNXOptions options;
    private boolean closed;

    private ONNXSession(OrtRuntimeBackend runtime, ONNXModelInfo modelInfo, ONNXOptions options) {
        this.runtime = runtime;
        this.modelInfo = modelInfo;
        this.options = options;
        this.closed = false;
    }

    /**
     * Load an ONNX model from file (default options).
     */
    public static ONNXSession load(String path) throws ONNXException {
        return load(Path.of(path), new ONNXOptions());
    }

    public static ONNXSession load(Path path) throws ONNXException {
        return load(path, new ONNXOptions());
    }

    public static ONNXSession load(String path, ONNXOptions options) throws ONNXException {
        return load(Path.of(path), options);
    }

    public static ONNXSession load(Path path, ONNXOptions options) throws ONNXException {
        Objects.requireNonNull(path, "path");
        if (!Files.exists(path)) {
            throw new IllegalArgumentException("Model file not found: " + path);
        }
        validateSchemaIfRequested(path.toString(), options);
        OrtRuntimeBackend rt = createBackend(path.toString(), options);
        return new ONNXSession(rt, extractModelInfo(rt), options);
    }

    /**
     * 加载前按需用官方 ONNX schema 校验模型。
     *
     * <p>校验走 {@link ONNXSchemaMapper}，数据源是 javacpp
     * {@code org.bytedeco:onnx} 的官方 {@code OpSchemaRegistry}：
     * 算子是否存在、opset 是否够、输入 / 输出个数、属性是否合法。
     * 这样「模型加载失败」能在加载前就给出更精确的原因。</p>
     */
    private static void validateSchemaIfRequested(String path, ONNXOptions options) {
        if (options == null || !options.isValidateSchema()) {
            return;
        }
        ONNXSchemaValidator.Result r =
                ONNXSchemaMapper.getInstance().validate(path);
        if (r.isValid()) {
            if (options.isVerbose()) {
                System.out.println("[ONNX 加载校验] 通过: "
                        + r.getNodeCount() + " 个节点");
            }
            return;
        }
        if (options.isSchemaStrict()) {
            throw new ONNXException("[ONNX 加载校验] 模型不符合官方 ONNX schema:\n"
                    + r.getReport());
        }
        System.err.println("[ONNX 加载校验] 警告（未中断加载）:\n" + r.getReport());
    }

    /**
     * 按 {@link ONNXOptions#getBackend()} 创建推理后端。
     *
     * <p>{@link ONNXOptions.Backend#AUTO} 会先试官方包，失败再试 JavaCPP。</p>
     */
    private static OrtRuntimeBackend createBackend(String modelPath, ONNXOptions options)
            throws ONNXException {
        ONNXOptions.Backend backend = options != null
                ? options.getBackend() : ONNXOptions.Backend.OFFICIAL;
        int intra = threads(options != null ? options.getIntraOpNumThreads() : 0);
        int inter = threads(options != null ? options.getInterOpNumThreads() : 0);
        // ★ 执行后端 ★
        //
        // CoreML EP（Apple GPU）只在 JavaCPP preset 上可用 —— 官方包
        // （com.microsoft.onnxruntime）不暴露 addCoreMLProvider。
        // 有 CoreML 需求时优先走 JavaCPP 后端。
        String provider = options != null && options.getProviders() != null
                && !options.getProviders().isEmpty()
                ? options.getProviders().get(0) : null;
        boolean wantGpu = provider != null
                && !provider.toLowerCase(java.util.Locale.ROOT).contains("cpu");

        // ★ CoreML（Apple GPU）走官方包 ★
        //
        // 官方包（ai.onnxruntime）才有 addCoreML()；
        // JavaCPP preset 的 CoreML EP 在 macOS 上加载不了
        // （preset 依赖 jniOpenCL，macOS 上没有这个 native 库）。
        boolean wantCoreML = wantGpu
                && provider.toLowerCase(java.util.Locale.ROOT).contains("coreml");

        switch (backend) {
            case OFFICIAL:
                if (wantCoreML) {
                    return OfficialOrtRuntime.load(modelPath, intra, inter, true);
                }
                return OfficialOrtRuntime.load(modelPath, intra, inter);
            case JAVACPP:
                return OrtRuntime.load(modelPath, intra, inter, provider);
            case AUTO:
            default: {
                if (wantCoreML) {
                    return OfficialOrtRuntime.load(modelPath, intra, inter, true);
                }
                try {
                    return OfficialOrtRuntime.load(modelPath, intra, inter);
                } catch (ONNXException e) {
                    // 官方包不可用时回退到 JavaCPP preset。
                    return OrtRuntime.load(modelPath, intra, inter);
                }
            }
        }
    }

    /**
     * Load an ONNX model from raw bytes.
     */
    public static ONNXSession load(byte[] modelBytes) throws ONNXException {
        return load(modelBytes, new ONNXOptions());
    }

    public static ONNXSession load(byte[] modelBytes, ONNXOptions options) throws ONNXException {
        Objects.requireNonNull(modelBytes, "modelBytes");
        ONNXOptions.Backend backend = options != null
                ? options.getBackend() : ONNXOptions.Backend.OFFICIAL;
        int intra = threads(options != null ? options.getIntraOpNumThreads() : 0);
        int inter = threads(options != null ? options.getInterOpNumThreads() : 0);
        OrtRuntimeBackend rt;
        if (backend == ONNXOptions.Backend.JAVACPP) {
            rt = OrtRuntime.loadFromBytes(modelBytes, intra, inter);
        } else {
            rt = OfficialOrtRuntime.loadFromBytes(modelBytes, intra, inter);
        }
        return new ONNXSession(rt, extractModelInfo(rt), options);
    }

    /** 把 &lt;=0 的线程数规整成 ORT 的默认值（0 表示交给 ORT 自己决定）。 */
    private static int threads(int n) {
        return n > 0 ? n : 0;
    }

    private static ONNXModelInfo extractModelInfo(OrtRuntimeBackend rt) {
        ONNXModelInfo.Builder builder = new ONNXModelInfo.Builder();
        List<String> inNames = new ArrayList<>();
        for (NodeInfo ni : rt.getInputInfos()) {
            inNames.add(ni.getTypeString());
            builder.addInput(new ONNXTensorInfo(ni.getTypeString(),
                    ni.getElementType().typeName(), ni.getShape(), ni.getElementType()));
        }
        builder.inputNames(inNames);

        List<String> outNames = new ArrayList<>();
        for (NodeInfo ni : rt.getOutputInfos()) {
            outNames.add(ni.getTypeString());
            builder.addOutput(new ONNXTensorInfo(ni.getTypeString(),
                    ni.getElementType().typeName(), ni.getShape(), ni.getElementType()));
        }
        builder.outputNames(outNames);
        return builder.build();
    }

    /**
     * Run inference with named Tensor inputs.
     */
    public Map<String, Tensor> run(Map<String, Tensor> inputs) throws ONNXException {
        checkNotClosed();
        Objects.requireNonNull(inputs, "inputs");
        if (inputs.isEmpty()) {
            throw new IllegalArgumentException("inputs cannot be empty");
        }

        Map<String, OrtRuntime.OrtTensor> ortInputs = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> entry : inputs.entrySet()) {
            ortInputs.put(entry.getKey(), toOrtTensor(entry.getValue()));
        }

        Map<String, OrtRuntime.OrtTensor> raw = runtime.run(ortInputs);
        Map<String, Tensor> outputs = new LinkedHashMap<>();
        for (Map.Entry<String, OrtRuntime.OrtTensor> e : raw.entrySet()) {
            outputs.put(e.getKey(), fromOrtTensor(e.getValue()));
        }
        return outputs;
    }

    /**
     * Run inference with single tensor input (uses first input name).
     */
    public Tensor run(Tensor input) throws ONNXException {
        String inputName = modelInfo.getInputNames().get(0);
        Map<String, Tensor> inputs = new HashMap<>();
        inputs.put(inputName, input);
        Map<String, Tensor> outputs = run(inputs);
        return outputs.values().iterator().next();
    }

    /**
     * 直接用 ORT 张量跑推理（不经过 JavaCPP {@link Tensor} 转换）。
     *
     * <p>纯 ONNX 推理场景下更高效：省掉「ORT 张量 -&gt; torch 张量 -&gt; ORT 张量」
     * 的来回拷贝。返回的也是 ORT 张量，形状 / dtype 与输入一致。</p>
     *
     * @param inputs 输入张量（名字 -&gt; 数据 + shape）
     * @return       输出张量（名字 -&gt; 数据 + shape）
     */
    public Map<String, OrtRuntime.OrtTensor> runOrt(Map<String, OrtRuntime.OrtTensor> inputs)
            throws ONNXException {
        checkNotClosed();
        Objects.requireNonNull(inputs, "inputs");
        if (inputs.isEmpty()) {
            throw new IllegalArgumentException("inputs cannot be empty");
        }
        return runtime.run(inputs);
    }

    // ------------------------------------------------------------------
    // Tensor <-> ORT 张量
    // ------------------------------------------------------------------

    /**
     * 把 JavaCPP {@link Tensor} 转成 ORT 张量。
     *
     * <p>保持张量的原始 dtype —— 推荐场景里特征索引是 {@code int64}，
     * 喂成 float32 会被 ORT 拒绝：
     * "Unexpected input data type. Actual: (tensor(float)), expected: (tensor(int64))"。
     */
    public static OrtRuntime.OrtTensor toOrtTensor(Tensor tensor) throws ONNXException {
        Objects.requireNonNull(tensor, "tensor");
        long[] shape = new long[(int) tensor.dim()];
        for (int i = 0; i < shape.length; i++) {
            shape[i] = tensor.size(i);
        }
        long numel = tensor.numel();
        int n = (int) numel;
        if (n <= 0) {
            return new OrtRuntime.OrtTensor(new float[0], shape, ONNXTensorType.FLOAT);
        }
        // 必须按张量真实 dtype 分派，否则像特征索引这种 Long 张量会被当成
        // Float 读，data_ptr_float() 会抛 "expected scalar type Float but found Long"。
        //
        // **注意**：JavaCPP 生成的 C++ 枚举（如 c10::ScalarType）是用复制构造器
        // 造出来的，Java 侧的 enum 实例 **不是** values() 里的那些常量，
        // 所以 `==` 与 `switch` 全部失效（name() 返回 null、ordinal() 恒为 0）。
        // 必须先调 intern() 拿到规范常量再比较。
        org.bytedeco.pytorch.global.torch.ScalarType st = tensor.scalar_type().intern();
        switch (st) {
            case Float:
            case Half:
            case BFloat16: {
                // Half / BFloat16 没有对应的 data_ptr，先转成 Float。
                Tensor cpu = tensor.contiguous().cpu();
                if (cpu.scalar_type().intern()
                        != org.bytedeco.pytorch.global.torch.ScalarType.Float) {
                    cpu = cpu.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
                }
                FloatPointer ptr = cpu.data_ptr_float();
                float[] data = new float[n];
                for (int i = 0; i < n; i++) data[i] = ptr.get(i);
                return new OrtRuntime.OrtTensor(data, shape, ONNXTensorType.FLOAT);
            }
            case Double: {
                Tensor cpu = tensor.contiguous().cpu();
                DoublePointer ptr = cpu.data_ptr_double();
                double[] data = new double[n];
                for (int i = 0; i < n; i++) data[i] = ptr.get(i);
                return new OrtRuntime.OrtTensor(data, shape, ONNXTensorType.DOUBLE);
            }
            case Long: {
                Tensor cpu = tensor.contiguous().cpu();
                LongPointer ptr = cpu.data_ptr_long();
                long[] data = new long[n];
                for (int i = 0; i < n; i++) data[i] = ptr.get(i);
                return new OrtRuntime.OrtTensor(data, shape, ONNXTensorType.INT64);
            }
            case Int: {
                Tensor cpu = tensor.contiguous().cpu();
                IntPointer ptr = cpu.data_ptr_int();
                int[] data = new int[n];
                for (int i = 0; i < n; i++) data[i] = ptr.get(i);
                return new OrtRuntime.OrtTensor(data, shape, ONNXTensorType.INT32);
            }
            case Bool: {
                Tensor cpu = tensor.contiguous().cpu();
                BytePointer ptr = cpu.data_ptr_byte();
                byte[] data = new byte[n];
                for (int i = 0; i < n; i++) data[i] = ptr.get(i);
                return new OrtRuntime.OrtTensor(data, shape, ONNXTensorType.BOOL);
            }
            default:
                throw new ONNXException("暂不支持的 ONNX 输入 dtype: " + st
                        + "（当前只支持 float32 / float64 / int64 / int32 / bool）");
        }
    }

    /** 把 ORT 张量转回 JavaCPP {@link Tensor}（保留元素类型）。 */
    public static Tensor fromOrtTensor(OrtRuntime.OrtTensor t) throws ONNXException {
        Object data = t.data;
        if (data == null) {
            throw new ONNXException("ONNX 输出张量为空");
        }
        TensorOptions opt = new TensorOptions().device(new DeviceOptional(new Device(kCPU())));
        long[] shape = t.shape != null && t.shape.length > 0
                ? t.shape : new long[]{1L};

        if (data instanceof float[]) {
            float[] f = (float[]) data;
            return from_blob(new FloatPointer(f), shape, opt).clone();
        }
        if (data instanceof long[]) {
            long[] l = (long[]) data;
            return from_blob(new LongPointer(l), shape, opt).clone();
        }
        if (data instanceof int[]) {
            int[] i = (int[]) data;
            return from_blob(new IntPointer(i), shape, opt).clone();
        }
        if (data instanceof double[]) {
            double[] d = (double[]) data;
            return from_blob(new DoublePointer(d), shape, opt).clone();
        }
        if (data instanceof byte[]) {
            byte[] b = (byte[]) data;
            return from_blob(new org.bytedeco.javacpp.BytePointer(b), shape, opt).clone();
        }
        throw new ONNXException("暂不支持的 ONNX 输出类型: "
                + data.getClass().getSimpleName());
    }

    /**
     * Convert ONNX session to PyTorch {@code nn.Module} wrapper.
     *
     * <p>This creates a wrapper module that delegates forward() to the ONNX session.
     */
    public Module toModule() {
        checkNotClosed();
        return new ONNXModuleWrapper(this);
    }

    /**
     * Get model metadata.
     */
    public ONNXModelInfo getModelInfo() {
        return modelInfo;
    }

    /**
     * Get input names.
     */
    public List<String> getInputNames() {
        return modelInfo.getInputNames();
    }

    /**
     * Get output names.
     */
    public List<String> getOutputNames() {
        return modelInfo.getOutputNames();
    }

    /**
     * Get the underlying ONNX Runtime backend.
     */
    public OrtRuntimeBackend getOrtRuntime() {
        return runtime;
    }

    /**
     * Get the name of the active inference backend.
     */
    public String getBackendName() {
        return runtime.name();
    }

    /** 供子类/包装器内部使用。 */
    Map<String, Tensor> runInternal(Map<String, Tensor> inputs) throws ONNXException {
        return run(inputs);
    }

    private void checkNotClosed() {
        if (closed) {
            throw new IllegalStateException("ONNXSession has been closed");
        }
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            try {
                runtime.close();
            } catch (Exception e) {
                System.err.println("Error closing ONNX session: " + e.getMessage());
            }
        }
    }
}
