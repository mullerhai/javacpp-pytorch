package org.bytedeco.pytorch.serving.onnxruntime;

import java.util.List;
import java.util.Map;

/**
 * ONNX Runtime **推理后端**的抽象。
 *
 * <h2>为什么需要抽象层</h2>
 *
 * <p>本项目有两种可用的 ONNX Runtime 运行时，各自的适用范围不同：</p>
 *
 * <table border="1">
 *   <caption>两种后端对比</caption>
 *   <tr><th></th><th>JavaCPP（{@code org.bytedeco:onnxruntime}）</th>
 *       <th>官方（{@code com.microsoft.onnxruntime}）</th></tr>
 *   <tr><td>暴露 ORT C++ API</td><td>是（{@code Ort::Session} 等）</td><td>否</td></tr>
 *   <tr><td>暴露算子 schema</td><td>否（需配合 {@code org.bytedeco:onnx}）</td>
 *       <td>否</td></tr>
 *   <tr><td>macOS ARM64</td>
 *       <td><b>不可用</b>：强依赖 oneDNN，JIT 汇编直接 SIGABRT
 *           （{@code bad err=11 in Xbyak::Error}）</td>
 *       <td>可用</td></tr>
 * </table>
 *
 * <p>结论：<b>推理</b>走官方包，<b>算子 schema 映射 / ONNX→TorchScript 翻译</b>
 * 走 C++ 侧的 {@code org.bytedeco:onnx}（不依赖 ORT 运行时）。</p>
 *
 * <h2>类路径冲突</h2>
 *
 * <p>两个 jar 都带 {@code ai/onnxruntime.**} 包，官方包必须排在前面，
 * 否则官方类会被 JavaCPP preset 的同名类遮蔽，表现为
 * {@code NoClassDefFoundError: ai/onnxruntime/OnnxRuntime}。
 * 见 {@code pom.xml} 里 {@code com.microsoft.onnxruntime} 的依赖顺序说明。</p>
 */
public interface OrtRuntimeBackend extends AutoCloseable {

    /** 后端名称（用于日志与诊断）。 */
    String name();

    /** 模型输入的名字（按 ORT 顺序）。 */
    List<String> getInputNames();

    /** 模型输出的名字（按 ORT 顺序）。 */
    List<String> getOutputNames();

    /** 输入元信息（名字 / shape / 元素类型）。 */
    List<NodeInfo> getInputInfos();

    /** 输出元信息（名字 / shape / 元素类型）。 */
    List<NodeInfo> getOutputInfos();

    /**
     * 跑一次推理。
     *
     * @param inputs 输入张量（名字 -&gt; 数据 + shape）
     * @return       输出张量（名字 -&gt; 数据 + shape）
     */
    Map<String, OrtRuntime.OrtTensor> run(Map<String, OrtRuntime.OrtTensor> inputs)
            throws ONNXException;

    @Override
    void close();
}
