package org.bytedeco.pytorch.nn.options;

import java.util.ArrayList;
import java.util.List;

/**
 * Options for ONNX Runtime session configuration.
 *
 * <p>本项目支持<b>两种</b> ONNX Runtime 推理后端，用 {@link #backend} 选择：</p>
 *
 * <table border="1">
 *   <caption>两种后端对比</caption>
 *   <tr><th></th><th>{@link Backend#OFFICIAL}</th><th>{@link Backend#JAVACPP}</th></tr>
 *   <tr><td>实现</td><td>{@code com.microsoft.onnxruntime}</td>
 *       <td>{@code org.bytedeco:onnxruntime}（JavaCPP preset）</td></tr>
 *   <tr><td>macOS ARM64</td><td><b>可用</b></td>
 *       <td>不可用：oneDNN JIT 崩溃
 *           （{@code bad err=11 in Xbyak::Error}）</td></tr>
 *   <tr><td>Linux / Windows</td><td>可用</td><td>可用</td></tr>
 *   <tr><td>暴露 ORT C++ API</td><td>否</td><td>是</td></tr>
 * </table>
 *
 * <p><b>默认用 {@link Backend#OFFICIAL}</b> —— 它在所有已验证平台上都能跑。
 * 需要 ORT C++ API（KernelRegistry / OpSchema）时才需要 JavaCPP 后端，
 * 但那部分能力由 C++ 侧的 {@code org.bytedeco:onnx} 承担，不依赖推理后端。</p>
 *
 * <p>这里的常量取值与 ORT C API 一致：
 * <ul>
 *   <li>图优化级别：{@code GraphOptimizationLevel}（ORT_ALL_OPT = 99）</li>
 *   <li>执行模式：{@code ExecutionMode}（ORT_SEQUENTIAL = 0 / ORT_PARALLEL = 1）</li>
 * </ul>
 */
public class ONNXOptions {

    /**
     * ONNX Runtime 推理后端。
     */
    public enum Backend {
        /**
         * 官方 {@code com.microsoft.onnxruntime}（默认）。
         *
         * <p>自带不含 oneDNN 的原生库，macOS ARM64 上稳定可用。</p>
         */
        OFFICIAL,
        /**
         * JavaCPP preset {@code org.bytedeco:onnxruntime}。
         *
         * <p>暴露 ORT 的 C++ API，但在 macOS ARM64 上会因 oneDNN JIT 崩溃。</p>
         */
        JAVACPP,
        /**
         * 自动选择：优先 {@link #OFFICIAL}，失败时回退 {@link #JAVACPP}。
         */
        AUTO
    }

    /**
     * Graph optimization level.
     */
    public enum GraphOptimizationLevel {
        NO_OPT(0),
        BASIC_OPT(1),
        EXTENDED_OPT(2),
        FULL_OPT(3),
        ALL_OPT(99);

        /** ORT 的 {@code GraphOptimizationLevel} 数值。 */
        private final int level;

        GraphOptimizationLevel(int level) {
            this.level = level;
        }

        public int toORTLevel() {
            switch (this) {
                case NO_OPT:       return 0;
                case BASIC_OPT:    return 1;
                case EXTENDED_OPT: return 2;
                // ORT 里 FULL_OPT(3) 与 LAYOUT_OPT(3) 同值。
                case FULL_OPT:     return 3;
                case ALL_OPT:      return 99;
                default:           return 99;
            }
        }

        public static GraphOptimizationLevel fromORTLevel(int level) {
            switch (level) {
                case 0:  return NO_OPT;
                case 1:  return BASIC_OPT;
                case 2:  return EXTENDED_OPT;
                case 3:  return FULL_OPT;
                case 99: return ALL_OPT;
                default: return ALL_OPT;
            }
        }
    }

    private List<String> providers = new ArrayList<>();
    private int deviceId = 0;
    private long gpuMemLimit = -1;
    private int interOpNumThreads = 0;
    private int intraOpNumThreads = 0;
    private GraphOptimizationLevel graphOptimizationLevel = GraphOptimizationLevel.ALL_OPT;
    private boolean parallelExecution = true;
    private boolean enableTelemetry = false;
    /** 推理后端；默认官方包（跨平台可用）。 */
    private Backend backend = Backend.OFFICIAL;
    /**
     * 加载前是否用官方 ONNX schema 校验模型。
     *
     * <p>校验走 {@code org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper}，
     * 数据源是 javacpp {@code org.bytedeco:onnx} 的官方
     * {@code OpSchemaRegistry}：算子是否存在、opset 是否够、
     * 输入 / 输出个数、属性是否合法。</p>
     */
    private boolean validateSchema = false;
    /** 校验不通过时是否抛异常（true）还是只打印警告（false）。 */
    private boolean schemaStrict = true;
    /** 是否打印校验 / 调试信息。 */
    private boolean verbose = false;

    public ONNXOptions() {}

    /**
     * Get the inference backend.
     */
    public Backend getBackend() {
        return backend;
    }

    /**
     * Set the inference backend.
     */
    public ONNXOptions backend(Backend backend) {
        this.backend = backend != null ? backend : Backend.OFFICIAL;
        return this;
    }

    /**
     * Use the official {@code com.microsoft.onnxruntime} backend.
     */
    public ONNXOptions useOfficialBackend() {
        return backend(Backend.OFFICIAL);
    }

    /**
     * Use the JavaCPP preset {@code org.bytedeco:onnxruntime} backend.
     */
    public ONNXOptions useJavaCppBackend() {
        return backend(Backend.JAVACPP);
    }

    /**
     * Get execution providers.
     */
    public List<String> getProviders() {
        return providers;
    }

    /**
     * Set execution providers.
     */
    public ONNXOptions providers(List<String> providers) {
        this.providers = providers != null ? providers : new ArrayList<>();
        return this;
    }

    /**
     * Add execution provider.
     */
    public ONNXOptions addProvider(String provider) {
        if (provider != null) {
            this.providers.add(provider);
        }
        return this;
    }

    /**
     * Use CUDA provider.
     */
    public ONNXOptions useCUDA() {
        return addProvider("CUDAExecutionProvider");
    }

    /**
     * Use CPU provider only.
     */
    public ONNXOptions useCPU() {
        this.providers.clear();
        return addProvider("CPUExecutionProvider");
    }

    /**
     * Get device ID.
     */
    public int getDeviceId() {
        return deviceId;
    }

    /**
     * Set device ID for GPU providers.
     */
    public ONNXOptions deviceId(int deviceId) {
        this.deviceId = deviceId;
        return this;
    }

    /**
     * Get GPU memory limit.
     */
    public long getGpuMemLimit() {
        return gpuMemLimit;
    }

    /**
     * Set GPU memory limit in bytes.
     */
    public ONNXOptions gpuMemLimit(long bytes) {
        this.gpuMemLimit = bytes;
        return this;
    }

    /**
     * Get inter-op threads.
     */
    public int getInterOpNumThreads() {
        return interOpNumThreads;
    }

    /**
     * Set inter-op threads.
     */
    public ONNXOptions interOpNumThreads(int threads) {
        this.interOpNumThreads = threads;
        return this;
    }

    /**
     * Get intra-op threads.
     */
    public int getIntraOpNumThreads() {
        return intraOpNumThreads;
    }

    /**
     * Set intra-op threads.
     */
    public ONNXOptions intraOpNumThreads(int threads) {
        this.intraOpNumThreads = threads;
        return this;
    }

    /**
     * Get graph optimization level.
     */
    public GraphOptimizationLevel getGraphOptimizationLevel() {
        return graphOptimizationLevel;
    }

    /**
     * Set graph optimization level.
     */
    public ONNXOptions graphOptimizationLevel(GraphOptimizationLevel level) {
        this.graphOptimizationLevel = level;
        return this;
    }

    /**
     * Enable parallel execution.
     */
    public boolean isParallelExecution() {
        return parallelExecution;
    }

    /**
     * Set parallel execution mode.
     */
    public ONNXOptions parallelExecution(boolean parallel) {
        this.parallelExecution = parallel;
        return this;
    }

    /**
     * Enable telemetry.
     */
    public boolean isEnableTelemetry() {
        return enableTelemetry;
    }

    /**
     * Set telemetry.
     */
    public ONNXOptions enableTelemetry(boolean enable) {
        this.enableTelemetry = enable;
        return this;
    }

    /**
     * Set whether to print verbose information.
     */
    public ONNXOptions verbose(boolean verbose) {
        this.verbose = verbose;
        return this;
    }

    /**
     * Get whether to print verbose information.
     */
    public boolean isVerbose() {
        return verbose;
    }

    /**
     * Enable / disable official ONNX schema validation before loading.
     *
     * @param validate 是否校验
     * @param strict   校验不通过时是否抛异常（默认 true）
     */
    public ONNXOptions validateSchema(boolean validate, boolean strict) {
        this.validateSchema = validate;
        this.schemaStrict = strict;
        return this;
    }

    /** 开启加载前的官方 ONNX schema 校验（不通过则抛异常）。 */
    public ONNXOptions validateSchema() {
        return validateSchema(true, true);
    }

    /**
     * Get whether to validate the model against the official ONNX schema.
     */
    public boolean isValidateSchema() {
        return validateSchema;
    }

    /**
     * Get whether schema validation failures should throw.
     */
    public boolean isSchemaStrict() {
        return schemaStrict;
    }

    /**
     * Create options optimized for inference.
     */
    public static ONNXOptions inference() {
        return new ONNXOptions()
            .useCUDA()
            .graphOptimizationLevel(GraphOptimizationLevel.ALL_OPT)
            .parallelExecution(true);
    }

    /**
     * Create options for CPU inference.
     */
    public static ONNXOptions cpu() {
        return new ONNXOptions()
            .useCPU()
            .graphOptimizationLevel(GraphOptimizationLevel.EXTENDED_OPT)
            .parallelExecution(false);
    }

    /**
     * Create options for quick testing.
     */
    public static ONNXOptions testing() {
        return new ONNXOptions()
            .useCPU()
            .graphOptimizationLevel(GraphOptimizationLevel.NO_OPT)
            .parallelExecution(false)
            .enableTelemetry(false);
    }
}
