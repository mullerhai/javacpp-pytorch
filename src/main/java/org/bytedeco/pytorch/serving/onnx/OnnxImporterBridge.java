package org.bytedeco.pytorch.serving.onnx;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Cast;
import org.bytedeco.javacpp.annotation.Name;
import org.bytedeco.javacpp.annotation.Namespace;
import org.bytedeco.pytorch.nn.Module;

/**
 * 自研 ONNX 翻译器的 JavaCPP 桥接（<b>可选第二套</b>）。
 *
 * <h2>定位</h2>
 *
 * <p>默认的 ONNX 通路是官方原生 ONNX Runtime（见
 * {@link org.bytedeco.pytorch.serving.onnxruntime.ONNXBackend}）。
 * 本类暴露的是<b>自研的纯 C++ ONNX -&gt; ATen 翻译器</b>，
 * 它的独有价值是把 ONNX 模型变成可 TorchScript 化的
 * {@code torch::jit::Module}：可以继续导出 aot / pt，
 * 也能被 Python 的 {@code torch.jit.load} 读取。</p>
 *
 * <p>翻译器的实现见 {@code onnx_import_impl.h} 与 {@code onnx_op_map.h}，
 * 算子覆盖度可与官方 schema 注册表交叉校验。</p>
 *
 * <pre>{@code
 * Module m = OnnxImporterBridge.loadAsModule("model.onnx");
 * Tensor out = m.forward(input);
 * }</pre>
 */
@Name("torch::onnx")
public class OnnxImporterBridge {

    /** 从 ONNX 文件加载，返回带 forward 方法的 TorchScript 模块。 */
    public static native Module load_onnx_module(@Cast("std::string") String path);

    /**
     * 从 ONNX 文件加载成 TorchScript 模块的便捷包装（带中文错误信息）。
     *
     * @param path .onnx 文件路径
     * @return TorchScript 模块
     */
    public static Module loadAsModule(String path) {
        if (path == null || path.isEmpty()) {
            throw new IllegalArgumentException("ONNX 模型路径不能为空");
        }
        Loader.load();
        return load_onnx_module(path);
    }
}
