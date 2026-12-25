package org.bytedeco.pytorch.serving.onnxruntime;
import org.bytedeco.pytorch.nn.options.*;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.options.ONNXOptions;

/**
 * ONNX 统一门面 —— 默认走<b>官方原生 ONNX Runtime</b>。
 *
 * <h2>两套 ONNX 实现的关系</h2>
 *
 * <p>本项目保留两套 ONNX 实现，它们的定位不同：</p>
 *
 * <table border="1">
 *   <caption>两套 ONNX 实现对比</caption>
 *   <tr><th></th><th>官方原生（默认）</th><th>自研翻译器（可选）</th></tr>
 *   <tr><td>实现</td>
 *       <td>{@link ONNXSession}（官方 ONNX Runtime C++ 内核）</td>
 *       <td>{@code onnx_import_impl.h} + {@code onnx_op_map.h}（C++ 纯实现）</td></tr>
 *   <tr><td>算子覆盖</td>
 *       <td>官方全量（ONNX 1.31 全部算子，一个不缺）</td>
 *       <td>人工实现，个别算子仍有 bug</td></tr>
 *   <tr><td>产物</td>
 *       <td>ONNX Runtime 会话（可读 .onnx）</td>
 *       <td>{@code torch::jit::Module}（可 TorchScript 化、可导出 aot/pt）</td></tr>
 *   <tr><td>适用</td>
 *       <td>生产推理、跨语言互验、算子完整性优先</td>
 *       <td>需要把 ONNX 变成 TorchScript 模型的场景</td></tr>
 * </table>
 *
 * <p><b>默认策略</b>：所有 ONNX 加载 / 推理 / 导出操作都走官方原生实现。
 * 只有当调用方显式要求 TorchScript 形态时，才切到自研翻译器。</p>
 *
 * <h2>用法</h2>
 *
 * <pre>{@code
 * // 官方原生（默认）
 * try (ONNXBackend backend = ONNXBackend.load("model.onnx")) {
 *     Tensor out = backend.run(input);
 * }
 *
 * // 切到自研翻译器（需要 TorchScript 产物时）
 * try (ONNXBackend backend = ONNXBackend.load("model.onnx",
 *                                            ONNXBackend.Backend.SELF_TRANSLATOR)) {
 *     Module m = backend.toJitModule();
 * }
 * }</pre>
 */
public final class ONNXBackend implements AutoCloseable {

    /** ONNX 实现后端。 */
    public enum Backend {
        /** 官方 ONNX Runtime（默认）。算子全覆盖，生产可用。 */
        OFFICIAL_RUNTIME("官方原生 ONNX Runtime"),
        /** 自研 C++ 翻译器（ONNX -> ATen -> TorchScript）。 */
        SELF_TRANSLATOR("自研 ONNX->TorchScript 翻译器");

        private final String display;

        Backend(String display) { this.display = display; }

        public String getDisplay() { return display; }
    }

    private final Backend backend;
    private final ONNXSession session;      // 官方后端时非空
    private final Module jitModule;         // 自研后端时非空
    private final String modelPath;
    private boolean closed;

    private ONNXBackend(Backend backend, ONNXSession session, Module jitModule,
                        String modelPath) {
        this.backend = backend;
        this.session = session;
        this.jitModule = jitModule;
        this.modelPath = modelPath;
    }

    // -----------------------------------------------------------------
    // 工厂方法
    // -----------------------------------------------------------------

    /** 用官方 ONNX Runtime 加载（默认）。 */
    public static ONNXBackend load(String path) throws ONNXException {
        return load(path, Backend.OFFICIAL_RUNTIME);
    }

    /** 从字节数组加载。 */
    public static ONNXBackend loadFromBytes(byte[] modelBytes, Backend backend)
            throws ONNXException {
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return new ONNXBackend(backend,
                    ONNXSession.load(modelBytes, new ONNXOptions()),
                    null, "<内存>");
        }
        // 自研后端需要落盘（自研读取器按文件读）。
        Path tmp = null;
        try {
            tmp = Files.createTempFile("onnx_backend_", ".onnx");
            Files.write(tmp, modelBytes);
            Module m = loadSelfTranslator(tmp.toAbsolutePath().toString());
            return new ONNXBackend(backend, null, m, tmp.toAbsolutePath().toString());
        } catch (IOException e) {
            throw new ONNXException("从字节加载 ONNX 失败: " + e.getMessage(), e);
        } finally {
            if (tmp != null) {
                try { Files.deleteIfExists(tmp); } catch (IOException ignored) { }
            }
        }
    }

    /** 指定后端加载。 */
    public static ONNXBackend load(String path, Backend backend)
            throws ONNXException {
        File f = new File(path);
        if (!f.exists()) {
            throw new ONNXException("ONNX 模型不存在: " + path);
        }
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return new ONNXBackend(backend, ONNXSession.load(path), null, path);
        }
        Module m = loadSelfTranslator(path);
        return new ONNXBackend(backend, null, m, path);
    }

    /**
     * 调自研 C++ 翻译器把 ONNX 变成 TorchScript 模块。
     *
     * <p>这层是 JNI 调用 {@code onnx_import_java.h} 里的入口。</p>
     */
    private static Module loadSelfTranslator(String path) throws ONNXException {
        try {
            return org.bytedeco.pytorch.serving.onnx.OnnxImporterBridge
                    .loadAsModule(path);
        } catch (Throwable t) {
            throw new ONNXException(
                "自研 ONNX 翻译器加载失败: " + t.getMessage(), t);
        }
    }

    // -----------------------------------------------------------------
    // 推理
    // -----------------------------------------------------------------

    /**
     * 推理：单输入，按输入名自动填。
     *
     * @param input 输入张量
     * @return 第一个输出
     */
    public Tensor run(Tensor input) {
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return session.run(input);
        }
        return jitModule.forward(input);
    }

    /**
     * 推理：多输入（按名字）。
     *
     * @param inputs 输入名到张量的映射
     * @return 输出名到张量的映射
     */
    public Map<String, Tensor> run(Map<String, Tensor> inputs) {
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return session.run(inputs);
        }
        // 自研后端的多输入按顺序传入（用 TensorVector 版本）。
        Map<String, Tensor> out = new LinkedHashMap<>();
        List<String> names = new ArrayList<>(inputs.keySet());
        TensorVector argv = new TensorVector();
        for (String n : names) argv.push_back(inputs.get(n));
        TensorVector r = jitModule.forward(argv);
        // 按位置对应回去。
        for (int i = 0; i < names.size() && i < r.size(); i++) {
            out.put(names.get(i), r.get(i));
        }
        return out;
    }

    /** 取得底层官方会话（仅官方后端可用）。 */
    public ONNXSession session() {
        if (session == null) {
            throw new ONNXException(
                "当前后端是「" + backend.getDisplay() + "」，没有 ONNX Runtime 会话");
        }
        return session;
    }

    /** 取得自研后端产生的 TorchScript 模块（仅自研后端可用）。 */
    public Module jitModule() {
        if (jitModule == null) {
            throw new ONNXException(
                "当前后端是「" + backend.getDisplay() + "」，没有 TorchScript 模块");
        }
        return jitModule;
    }

    /**
     * 转成 PyTorch 模块。
     *
     * <p>官方后端返回一个把推理委托给 ONNX Runtime 的包装模块；
     * 自研后端直接返回 TorchScript 模块。</p>
     */
    public Module toModule() {
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return new ONNXModuleWrapper(session);
        }
        return jitModule;
    }

    public Backend getBackend() { return backend; }

    public String getModelPath() { return modelPath; }

    /** 模型输入名列表（官方后端）。 */
    public List<String> getInputNames() {
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return session.getModelInfo().getInputNames();
        }
        throw new ONNXException("只有官方后端能提供模型元数据");
    }

    /** 模型输出名列表（官方后端）。 */
    public List<String> getOutputNames() {
        if (backend == Backend.OFFICIAL_RUNTIME) {
            return session.getModelInfo().getOutputNames();
        }
        throw new ONNXException("只有官方后端能提供模型元数据");
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        if (session != null) {
            try { session.close(); } catch (Exception ignored) { }
        }
    }
}
