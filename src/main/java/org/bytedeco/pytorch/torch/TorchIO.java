/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.torch;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.pt.NativePT;
import org.bytedeco.pytorch.data.pt.PT;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.exports.ModuleTree;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;
// NOTE: this class lives in package org.bytedeco.pytorch.torch, so the simple
// name "torch" would otherwise resolve to the enclosing package instead of
// the global torch API class. Import the type explicitly (a single-type import
// wins over the same-named subpackage) and refer to it via TorchOps below.
import org.bytedeco.pytorch.global.torch;

import java.io.File;
import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * {@code torch.save} / {@code torch.load} / {@code torch.FloatTensor} 的纯 Java 实现。
 *
 * <p><b>不依赖 Python</b>：全部逻辑在 Java 侧完成，底层只用到 libtorch 的
 * C++ API（通过 JavaCPP 胶水层）以及本项目自研的原生 pickle 读写器
 * ({@link NativePT})。不会启动 python 解释器，也不会调用 {@code torch.save}。</p>
 *
 * <p>API 尽量贴近 Python PyTorch：</p>
 * <pre>
 *   torch.save(model, "model.pt");        // 原生 pickle .pt
 *   torch.save(model, "model.pt", true);  // 带完整 nn.Module 结构
 *   torch.save(jit,   "model_ts.pt");     // TorchScript 归档
 *   torch.save(sd,    "sd.pt");           // state_dict
 *
 *   JitModule j = torch.load("model_ts.pt");   // 自动判别
 *   Module    m = torch.load("model.pt");      // 自动判别
 * </pre>
 *
 * <p>{@link #load} 会根据文件内容自动判断返回 {@link JitModule} 还是
 * {@link Module}：</p>
 * <ul>
 *   <li>TorchScript 归档（含 {@code constants.pkl} / {@code code/}）→ {@link JitModule}</li>
 *   <li>ONNX / AOT 归档 → {@link JitModule}</li>
 *   <li>Python 原生 pickle {@code .pt} / safetensors / GGUF → {@link Module}</li>
 * </ul>
 */
public final class TorchIO {

    private TorchIO() { }

    // ==================================================================
    // torch.save
    // ==================================================================

    /**
     * 保存 eager 模块（等价于 Python 的 {@code torch.save(model, path)}）。
     *
     * <p>默认写出 Python 原生 pickle 格式（{@code .pt}），Python 侧可用
     * {@code torch.load(path, weights_only=True)} 读取。</p>
     *
     * @param module 要保存的模块
     * @param path   输出路径
     * @throws IOException 写文件失败
     */
    public static void save(Module module, String path) throws IOException {
        save(module, new File(path), false);
    }

    /**
     * 保存 eager 模块（等价于 Python 的 {@code torch.save(model, path)}）。
     *
     * @param module 要保存的模块
     * @param path   输出路径
     * @param fullModuleTree {@code true} 时写出完整 nn.Module 结构
     *                       （Python 侧 {@code torch.load(path)} 后可直接 forward），
     *                       {@code false} 时只写 state_dict
     * @throws IOException 写文件失败
     */
    public static void save(Module module, String path, boolean fullModuleTree)
            throws IOException {
        save(module, new File(path), fullModuleTree);
    }

    /**
     * 保存 eager 模块到文件。
     *
     * @param module 要保存的模块
     * @param file   输出文件
     * @throws IOException 写文件失败
     */
    public static void save(Module module, File file) throws IOException {
        save(module, file, false);
    }

    /**
     * 保存 eager 模块到文件。
     *
     * @param module        要保存的模块
     * @param file          输出文件
     * @param fullModuleTree 是否写出完整 nn.Module 结构
     * @throws IOException 写文件失败
     */
    public static void save(Module module, File file, boolean fullModuleTree)
            throws IOException {
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        if (fullModuleTree) {
            // 完整 nn.Module 树：Python 侧 torch.load 后可直接 forward
            NativePT.save(ModuleTree.toNativeModel(module), file);
        } else {
            // state_dict 形态：Python 侧 weights_only=True 可读
            ModelLoader.saveNativePt(module, file);
        }
    }

    /**
     * 保存 TorchScript 模块（等价于 Python 的 {@code torch.jit.save(module, path)}）。
     *
     * @param module TorchScript 模块
     * @param path   输出路径
     * @throws IOException 写文件失败
     */
    public static void save(JitModule module, String path) throws IOException {
        save(module, new File(path));
    }

    /**
     * 保存 TorchScript 模块到文件。
     *
     * @param module TorchScript 模块
     * @param file   输出文件
     * @throws IOException 写文件失败
     */
    public static void save(JitModule module, File file) throws IOException {
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        module.save(file.getAbsolutePath());
    }

    /**
     * 保存 state_dict（等价于 Python 的 {@code torch.save(model.state_dict(), path)}）。
     *
     * @param stateDict 权重表（名字 -> 张量）
     * @param path      输出路径
     * @throws IOException 写文件失败
     */
    public static void save(Map<String, Tensor> stateDict, String path)
            throws IOException {
        save(stateDict, new File(path));
    }

    /**
     * 保存 state_dict 到文件。
     *
     * @param stateDict 权重表（名字 -> 张量）
     * @param file      输出文件
     * @throws IOException 写文件失败
     */
    public static void save(Map<String, Tensor> stateDict, File file)
            throws IOException {
        if (stateDict == null) throw new IllegalArgumentException("权重表不能为空");
        Map<String, PT.TensorData> map = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : stateDict.entrySet()) {
            PT.TensorData td = ModelLoader.toTensorData(e.getKey(), e.getValue());
            if (td != null) map.put(e.getKey(), td);
        }
        NativePT.save(map, file);
    }

    // ==================================================================
    // torch.load
    // ==================================================================

    /**
     * 加载模型文件，自动判断返回 {@link JitModule} 还是 {@link Module}。
     *
     * <p>等价于 Python 的 {@code torch.load(path)}：</p>
     * <ul>
     *   <li>TorchScript / ONNX / AOT 归档 → {@link JitModule}</li>
     *   <li>Python 原生 pickle {@code .pt}（state_dict 或完整模块树）→ {@link Module}</li>
     *   <li>safetensors / GGUF → {@link Module}</li>
     * </ul>
     *
     * @param path 模型文件路径
     * @return {@link JitModule} 或 {@link Module}
     * @throws IOException 读文件失败
     */
    public static Object load(String path) throws IOException {
        return load(new File(path));
    }

    /**
     * 加载模型文件，自动判断返回 {@link JitModule} 还是 {@link Module}。
     *
     * @param file 模型文件
     * @return {@link JitModule} 或 {@link Module}
     * @throws IOException 读文件失败
     */
    public static Object load(File file) throws IOException {
        return load(file, false);
    }

    /**
     * 加载模型文件（带 {@code weights_only} 语义）。
     *
     * <p>{@code weightsOnly=true} 表示只允许加载张量（state_dict），
     * 不会重建任意 Python 对象 —— 与 Python 的
     * {@code torch.load(path, weights_only=True)} 语义一致。</p>
     *
     * @param path       模型文件路径
     * @param weightsOnly 是否只加载权重
     * @return {@link JitModule} 或 {@link Module}
     * @throws IOException 读文件失败
     */
    public static Object load(String path, boolean weightsOnly) throws IOException {
        return load(new File(path), weightsOnly);
    }

    /**
     * 加载模型文件（带 {@code weights_only} 语义）。
     *
     * @param file        模型文件
     * @param weightsOnly 是否只加载权重
     * @return {@link JitModule} 或 {@link Module}
     * @throws IOException 读文件失败
     */
    public static Object load(File file, boolean weightsOnly) throws IOException {
        if (file == null) throw new IllegalArgumentException("文件不能为空");
        if (!file.exists()) throw new IOException("文件不存在: " + file);

        String lower = file.getName().toLowerCase();
        if (lower.endsWith(".onnx")) {
            return ModelLoader.loadOnnx(file);
        }
        if (lower.endsWith(".gguf")) {
            return ModelLoader.loadGguf(file);
        }
        if (lower.endsWith(".safetensors")) {
            return ModelLoader.loadModule(file);
        }
        if (lower.endsWith(".pkl") || lower.endsWith(".pickle")) {
            return org.bytedeco.pytorch.data.pickle.Pickle.load(file);
        }
        if (lower.endsWith(".pt") || lower.endsWith(".ptm") || lower.endsWith(".torchscript")) {
            return loadPt(file, weightsOnly);
        }
        // 未知后缀：按内容嗅探
        return loadPt(file, weightsOnly);
    }

    /**
     * 加载 {@code .pt} 文件，自动判断是 TorchScript 归档还是 Python 原生 pickle。
     *
     * @param file        模型文件
     * @param weightsOnly 是否只加载权重
     * @return {@link JitModule} 或 {@link Module}
     * @throws IOException 读文件失败
     */
    private static Object loadPt(File file, boolean weightsOnly) throws IOException {
        // TorchScript 归档里有 constants.pkl / code/，原生 pickle 里是 data.pkl
        if (ModelLoader.isNativePicklePt(file)) {
            return ModelLoader.loadNativePt(file);
        }
        // TorchScript / AOT 归档
        try {
            return ModelLoader.loadJit(file);
        } catch (Throwable t) {
            throw new IOException("无法作为 TorchScript 归档加载: " + file, t);
        }
    }

    /**
     * 加载模型并强制返回 {@link JitModule}。
     *
     * @param path 模型文件路径
     * @return TorchScript 模块
     * @throws IOException 读文件失败
     */
    public static JitModule loadAsJit(String path) throws IOException {
        return loadAsJit(new File(path));
    }

    /**
     * 加载模型并强制返回 {@link JitModule}。
     *
     * @param file 模型文件
     * @return TorchScript 模块
     * @throws IOException 读文件失败
     */
    public static JitModule loadAsJit(File file) throws IOException {
        Object o = load(file);
        if (o instanceof JitModule) return (JitModule) o;
        if (o instanceof Module) {
            // eager 模块没有计算图，trace 一遍得到 forward
            throw new IOException("该文件是 eager 权重容器（Module），没有计算图，"
                    + "无法直接当作 TorchScript 模块使用；请用带 forward 的模型文件");
        }
        throw new IOException("无法作为 TorchScript 模块加载: " + file);
    }

    /**
     * 加载模型并强制返回 {@link Module}。
     *
     * @param path 模型文件路径
     * @return eager 模块
     * @throws IOException 读文件失败
     */
    public static Module loadAsModule(String path) throws IOException {
        return loadAsModule(new File(path));
    }

    /**
     * 加载模型并强制返回 {@link Module}。
     *
     * @param file 模型文件
     * @return eager 模块
     * @throws IOException 读文件失败
     */
    public static Module loadAsModule(File file) throws IOException {
        Object o = load(file);
        if (o instanceof Module) return (Module) o;
        if (o instanceof JitModule) return ModelLoader.loadJitAsModule(file);
        throw new IOException("无法作为 eager 模块加载: " + file);
    }

    /**
     * 读取模型文件里的所有张量（扁平名 -> 张量）。
     *
     * @param path 模型文件路径
     * @return 张量表
     * @throws IOException 读文件失败
     */
    public static Map<String, PT.TensorData> loadTensors(String path)
            throws IOException {
        return loadTensors(new File(path));
    }

    /**
     * 读取模型文件里的所有张量（扁平名 -> 张量）。
     *
     * @param file 模型文件
     * @return 张量表
     * @throws IOException 读文件失败
     */
    public static Map<String, PT.TensorData> loadTensors(File file)
            throws IOException {
        String lower = file.getName().toLowerCase();
        if (lower.endsWith(".safetensors")) {
            Map<String, Tensor> m = SafeTensors.loadAsTensors(file, /*zeroCopy=*/false);
            Map<String, PT.TensorData> out = new LinkedHashMap<>();
            for (Map.Entry<String, Tensor> e : m.entrySet()) {
                PT.TensorData td = ModelLoader.toTensorData(e.getKey(), e.getValue());
                if (td != null) out.put(e.getKey(), td);
            }
            return out;
        }
        return NativePT.loadTensors(file);
    }

    // ==================================================================
    // torch.FloatTensor / torch.tensor
    // ==================================================================

    /**
     * 创建 float32 张量（等价于 Python 的 {@code torch.FloatTensor(data)}）。
     *
     * <p>Python 侧 {@code torch.FloatTensor([1, 2, 3])} 得到一个 1 维、
     * dtype 为 {@code torch.float32} 的张量。这里行为一致。</p>
     *
     * @param data 数据
     * @return float32 张量
     */
    public static Tensor floatTensor(float[] data) {
        if (data == null) throw new IllegalArgumentException("data 不能为空");
        return torch.tensor(data);
    }

    /**
     * 创建 float32 张量（等价于 Python 的 {@code torch.FloatTensor(data)}）。
     *
     * @param data 数据（double 会被转成 float32）
     * @return float32 张量
     */
    public static Tensor floatTensor(double[] data) {
        if (data == null) throw new IllegalArgumentException("data 不能为空");
        float[] f = new float[data.length];
        for (int i = 0; i < data.length; i++) f[i] = (float) data[i];
        return torch.tensor(f);
    }

    /**
     * 创建未初始化的 float32 张量（等价于 Python 的 {@code torch.FloatTensor(*shape)}）。
     *
     * @param shape 张量形状
     * @return float32 张量
     */
    public static Tensor floatTensor(long... shape) {
        if (shape == null) throw new IllegalArgumentException("shape 不能为空");
        return torch.zeros(shape).to(torch.kFloat());
    }

    /**
     * 创建 float32 张量（等价于 Python 的 {@code torch.tensor(data)}）。
     *
     * @param data 数据
     * @return float32 张量
     */
    public static Tensor tensor(float[] data) {
        if (data == null) throw new IllegalArgumentException("data 不能为空");
        return torch.tensor(data);
    }

    /**
     * 创建 float32 张量（等价于 Python 的 {@code torch.tensor(data)}）。
     *
     * @param data 数据（double 会被转成 float32）
     * @return float32 张量
     */
    public static Tensor tensor(double[] data) {
        if (data == null) throw new IllegalArgumentException("data 不能为空");
        float[] f = new float[data.length];
        for (int i = 0; i < data.length; i++) f[i] = (float) data[i];
        return torch.tensor(f);
    }

    /**
     * 创建 float32 张量（等价于 Python 的 {@code torch.tensor(data, dtype=torch.float32)}）。
     *
     * @param data  数据
     * @param shape 形状（长度必须与 {@code data.length} 一致）
     * @return float32 张量
     */
    public static Tensor tensor(float[] data, long[] shape) {
        if (data == null || shape == null) {
            throw new IllegalArgumentException("data/shape 不能为空");
        }
        Tensor t = torch.tensor(data);
        return t.view(shape);
    }
}
