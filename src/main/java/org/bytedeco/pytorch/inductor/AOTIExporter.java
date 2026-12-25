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
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.nn.*;

import org.bytedeco.pytorch.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;
import org.bytedeco.pytorch.nn.ModuleForwardFunction;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.*;
import static org.bytedeco.pytorch.global.torch.ArtifactKind;

/**
 * AOTInductor（AOTI）模型导出器 —— 纯 C++ / 纯 Java，不依赖 Python。
 *
 * <p>导出产物是 <b>.pt2 包</b>（PT2Archive 格式，标准 ZIP），包结构与 Python 侧
 * {@code torch._inductor.package.package_aoti()} 的产物<b>完全一致</b>：
 * <pre>
 * &lt;root&gt;/archive_format                            -&gt; "pt2"
 * &lt;root&gt;/archive_version                           -&gt; "0"
 * &lt;root&gt;/.data/version                             -&gt; "6\n"
 * &lt;root&gt;/byteorder                                 -&gt; "little"
 * &lt;root&gt;/.data/serialization_id                    -&gt; 40 位十六进制串
 * &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;name&gt;.wrapper.so
 * &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;name&gt;.wrapper.cpp
 * &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;name&gt;.wrapper_metadata.json
 * </pre>
 *
 * <p>Python 侧可用下列任一方式加载：
 * <pre>
 * torch.export.pt2_archive.load_pt2("model.pt2")
 * torch._inductor.package.load_package("model.pt2")
 * </pre>
 *
 * <p>Java 侧用 {@link org.bytedeco.pytorch.inductor.AOTIModelPackageLoader} 加载：
 * <pre>
 * AOTIModelPackageLoader loader = new AOTIModelPackageLoader("model.pt2", "model");
 * TensorVector out = loader.run(inputs);
 * </pre>
 *
 * <h2>与其它导出机制的区别</h2>
 * <table border="1">
 *   <caption>四种导出机制对照</caption>
 *   <tr><th>机制</th><th>产物</th><th>是否需要编译</th><th>加载方式</th><th>Java 入口</th></tr>
 *   <tr><td>AOTI .pt2 包</td><td>{@code .pt2}（ZIP）</td><td>是（生成 .so）</td>
 *       <td>{@code AOTIModelPackageLoader}</td><td>{@link AOTIExporter}</td></tr>
 *   <tr><td>老式 AOT .pt</td><td>{@code .pt}（TorchScript 归档）</td><td>否</td>
 *       <td>{@code torch.jit.load} / {@code JitModule}</td>
 *       <td>{@link org.bytedeco.pytorch.aot.AOTExporter}</td></tr>
 *   <tr><td>TorchScript .pt</td><td>{@code .pt}（TorchScript 归档）</td><td>否</td>
 *       <td>{@code torch.jit.load} / {@code JitModule}</td>
 *       <td>{@link org.bytedeco.pytorch.aot.AOTExporter}</td></tr>
 *   <tr><td>pickle</td><td>{@code .pkl}</td><td>否</td>
 *       <td>{@code torch.load}</td>
 *       <td>{@link org.bytedeco.pytorch.PickleWriter}</td></tr>
 * </table>
 *
 * <p>关键差别：<b>.pt2 是「编译产物」</b>（含独立的 .so，加载时 dlopen + dlsym
 * 调用 AOTInductorModelContainer* C ABI）；<b>老 AOT / TorchScript .pt 是「解释执行」</b>
 *（没有独立 .so，由 libtorch 的 ScriptModule 解释图）；<b>pickle 根本不是模型</b>，
 * 只是 Python 对象的序列化。
 *
 * <pre>
 * File pt2 = AOTIExporter.export(seq, new Tensor[]{input},
 *                                 new AOTIExporter.Options(), "model");
 * AOTIModelPackageLoader loader = new AOTIModelPackageLoader(pt2.getAbsolutePath(), "model");
 * </pre>
 */
public final class AOTIExporter {
    private AOTIExporter() { }

    // ------------------------------------------------------------------
    // 设备枚举
    // ------------------------------------------------------------------

    /** 目标设备类型。
     *
     * <p>注意区分两类名字：
     * <ul>
     *   <li><b>设备</b>（{@code cpu} / {@code mps} / {@code cuda} / {@code xpu}）——
     *       决定张量放在哪个硬件上跑，AOTI 的 {@code AOTI_DEVICE_KEY}
     *       就是它。</li>
     *   <li><b>分布式后端</b>（{@code gloo} / {@code mpi} / {@code nccl}）——
     *       只决定进程间怎么通信，<b>不改变张量所在设备</b>。Gloo 与 MPI
     *       都跑在 CPU 张量上，所以导出时统一映射成 {@code cpu}；
     *       NCCL 需要 CUDA，也映射成 {@code cuda}。</li>
     * </ul>
     */
    public enum Device {
        CPU("cpu"), MPS("mps"), CUDA("cuda"), XPU("xpu"),
        GLOO("gloo"), MPI("mpi"), NCCL("nccl");

        private final String name;

        Device(String name) { this.name = name; }

        public String deviceName() { return name; }

        /** 该设备对应的 AOTI {@code AOTI_DEVICE_KEY}（真正的硬件设备）。 */
        public String aotiDeviceKey() {
            switch (this) {
                case MPS: return "mps";
                case CUDA:
                case NCCL: return "cuda";
                case XPU: return "xpu";
                case CPU:
                case GLOO:
                case MPI:
                default: return "cpu";
            }
        }

        /** 是否是「分布式后端」而非真正的硬件设备。 */
        public boolean isDistributedBackend() {
            return this == GLOO || this == MPI || this == NCCL;
        }

        @Override public String toString() { return name; }

        /**
         * 按名字解析。
         *
         * <p>兼容 "cpu" / "mps" / "cuda" / "gpu" / "xpu"，
         * 以及分布式后端 "gloo" / "mpi" / "nccl"。
         */
        public static Device parse(String s) {
            String n = s == null ? "" : s.trim().toLowerCase();
            switch (n) {
                case "cpu": return CPU;
                case "mps":
                case "metal": return MPS;
                case "cuda":
                case "gpu":
                case "nvidia": return CUDA;
                case "xpu": return XPU;
                case "gloo": return GLOO;
                case "mpi": return MPI;
                case "nccl": return NCCL;
                default:
                    throw new IllegalArgumentException("不支持的设备: " + s);
            }
        }
    }

    // ------------------------------------------------------------------
    // 选项
    // ------------------------------------------------------------------

    /** AOTI 导出选项。 */
    public static final class Options {
        /** 输出目录（生成 model.so / model.pt2 / 中间产物）。 */
        public String outputDir = "target/aoti-out";
        /** 模型名（写进元数据，也是 .pt2 内 data/aotinductor/ 下的目录名）。 */
        public String modelName = "model";
        /** 目标设备，默认 CPU。 */
        public Device device = Device.CPU;
        /** 是否同时产出 .pt2 包（true）。 */
        public boolean makePt2 = true;
        /** 是否输出详细日志。 */
        public boolean verbose = false;
        /** libtorch 的 include 目录（用于编译 .so）。为空时自动探测。 */
        public String torchIncludeDir = "";
        /** libtorch 的库目录（用于链接 .so）。为空时自动探测。 */
        public String torchLibDir = "";
        /** 编译器（clang++ / c++）。为空时自动探测。 */
        public String compiler = "";
        /**
         * 图输入的名字（按顺序对应 exampleInputs）。
         *
         * <p>留空时退化成 "arg1" / "arg2" …。Triton 的 torch_aoti backend
         * 是按名字把 config.pbtxt 的 input 映射到模型输入的，所以部署到
         * Triton 时必须显式给名（例如 "packed_input"），否则报
         * "Input \"xxx\" … is not found in model input map."。
         */
        public String[] inputNames = new String[0];
        /**
         * 图输出的名字（按顺序对应模型输出）。
         * 留空时用 "output0" / "output1" …。
         */
        public String[] outputNames = new String[0];

        public Options outputDir(String d) { this.outputDir = d; return this; }
        public Options modelName(String n) { this.modelName = n; return this; }
        public Options device(Device d) { this.device = d; return this; }
        public Options device(String d) { this.device = Device.parse(d); return this; }
        public Options makePt2(boolean b) { this.makePt2 = b; return this; }
        public Options verbose(boolean b) { this.verbose = b; return this; }
        public Options torchIncludeDir(String d) { this.torchIncludeDir = d; return this; }
        public Options torchLibDir(String d) { this.torchLibDir = d; return this; }
        public Options compiler(String c) { this.compiler = c; return this; }
        public Options inputNames(String... n) { this.inputNames = n == null ? new String[0] : n; return this; }
        public Options outputNames(String... n) { this.outputNames = n == null ? new String[0] : n; return this; }
    }

    // ------------------------------------------------------------------
    // 设备可用性
    // ------------------------------------------------------------------

    /**
     * 当前进程里某个设备后端是否可用。
     *
     * <p>用于在导出前给出清晰的错误提示，而不是等到加载 .pt2 时才失败。
     *
     * @param device 目标设备
     * @return true 表示可用
     */
    public static boolean isDeviceAvailable(Device device) {
        switch (device) {
            case CPU:
            case GLOO:
            case MPI:
                return true;
            case MPS:
                return org.bytedeco.pytorch.recommend.DeviceSupport.mpsAvailable();
            case CUDA:
            case NCCL:
                return org.bytedeco.pytorch.recommend.DeviceSupport.cudaAvailable();
            case XPU:
                try {
                    return org.bytedeco.pytorch.global.torch.hasXPU();
                } catch (Throwable t) {
                    return false;
                }
            default:
                return false;
        }
    }

    /**
     * 校验目标设备在当前进程可用，不可用时抛出带说明的异常。
     */
    public static void requireDeviceAvailable(Device device) {
        if (!isDeviceAvailable(device)) {
            throw new IllegalStateException(
                    "AOTI 导出失败：设备 '" + device
                    + "' 在当前进程不可用。"
                    + "（CPU 总是可用；MPS 需要 Apple Silicon + macOS 12+；"
                    + "CUDA 需要 NVIDIA GPU 与带 CUDA 的 libtorch；"
                    + "XPU 需要 Intel GPU）");
        }
    }

    // ------------------------------------------------------------------
    // 导出结果
    // ------------------------------------------------------------------

    /** 导出结果：各产物的路径。 */
    public static final class Result {
        /** model.so 路径（若编译成功）。 */
        public final String soPath;
        /** model.pt2 路径（若打包成功）。 */
        public final String pt2Path;
        /** 生成的 wrapper.cpp 路径。 */
        public final String wrapperCppPath;
        /** 输入个数。 */
        public final int numInputs;
        /** 输出个数。 */
        public final int numOutputs;

        Result(String soPath, String pt2Path, String wrapperCppPath,
               int numInputs, int numOutputs) {
            this.soPath = soPath;
            this.pt2Path = pt2Path;
            this.wrapperCppPath = wrapperCppPath;
            this.numInputs = numInputs;
            this.numOutputs = numOutputs;
        }

        @Override public String toString() {
            return "AOTI.Result{so=" + soPath + ", pt2=" + pt2Path
                    + ", numInputs=" + numInputs + ", numOutputs=" + numOutputs + "}";
        }
    }

    // ------------------------------------------------------------------
    // 导出
    // ------------------------------------------------------------------

    /**
     * 导出 eager 模块为 AOTI .pt2 包。
     *
     * @param module         eager 模块
     * @param exampleInputs  示例输入（决定输入元信息与形状）
     * @param options        导出选项
     * @return 导出结果（含 .so / .pt2 / .cpp 路径）
     */
    public static Result export(Module module, Tensor[] exampleInputs,
                                Options options) throws IOException {
        Options o = options != null ? options : new Options();
        new File(o.outputDir).mkdirs();
        // 具体类型的 forward 回调（基类 forward 是非虚 shim）。
        ModuleForwardFunction forwardFn = ModuleForwardBridge.create(module);
        return exportImpl(module, exampleInputs, o, forwardFn);
    }

    /**
     * 导出 TorchScript 模块为 AOTI .pt2 包。
     */
    public static Result export(JitModule module, Tensor[] exampleInputs,
                                Options options) throws IOException {
        Options o = options != null ? options : new Options();
        new File(o.outputDir).mkdirs();
        return exportImpl(module, exampleInputs, o, null);
    }

    // ------------------------------------------------------------------
    // 多输入（Map 型）模块的导出
    // ------------------------------------------------------------------

    /**
     * 导出「多输入（Map 型）」eager 模块为 AOTI .pt2 包。
     *
     * <p>推荐系统（{@code org.bytedeco.pytorch.recommend.models}）里的模型
     * 大多形如
     * <pre>
     *   public Tensor forward(Map&lt;String, Tensor&gt; sparseFeats,
     *                         Map&lt;String, Tensor&gt; denseFeats)
     * </pre>
     * 单张量的 {@link #export(Module, Tensor[], Options)} 表达不了这种签名。
     *
     * <p><b>用法</b>：把 Map 里的各个张量按<b>固定顺序</b>摊平成一个
     * {@code Tensor[]} 作为 {@code exampleInputs}；{@code forwardFn} 里再按
     * 同样的顺序还原成 Map 调用模型：
     * <pre>
     * List&lt;String&gt; names = Arrays.asList("user_id", "item_id");
     * Tensor[] flat = new Tensor[]{ batch.get("user_id"), batch.get("item_id") };
     *
     * ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
     *     &#64;Override public Tensor call(Module m, TensorVector ins) {
     *         Map&lt;String, Tensor&gt; batch = new LinkedHashMap&lt;&gt;();
     *         for (int i = 0; i &lt; ins.size(); i++) batch.put(names.get(i), ins.get(i));
     *         return ((DeepFM) m).forward(batch);
     *     }
     * };
     *
     * Result r = AOTIExporter.exportMulti(model, flat, fn, options);
     * </pre>
     *
     * <p>C++ 侧 trace 出来的图因此有 N 个输入，导出的 {@code .pt2} 包的
     * forward 也有 N 个参数 —— 与 Python 的 {@code torch.export} 对多输入
     * 模型的处理一致。
     *
     * @param module         eager 模块
     * @param exampleInputs  摊平后的示例输入（顺序即 forward 的参数顺序）
     * @param forwardFn      多输入 forward 回调
     * @param options        导出选项
     * @return 导出结果（含 .so / .pt2 / .cpp 路径）
     */
    public static Result exportMulti(Module module, Tensor[] exampleInputs,
                                     ModuleMultiForwardFunction forwardFn,
                                     Options options) throws IOException {
        Options o = options != null ? options : new Options();
        new File(o.outputDir).mkdirs();
        if (forwardFn == null) {
            throw new IOException("AOTI 导出失败：缺少多输入 forward 回调");
        }
        // 注册模块具体类型，供回调里 recoverTyped 使用。
        ModuleAsHelper.remember(module);
        return exportMultiImpl(module, exampleInputs, o, forwardFn);
    }

    /**
     * 导出「多输入（Map 型）」eager 模块为 AOTI .pt2 包，并直接返回 .pt2 文件。
     */
    public static File exportMultiToFile(Module module, Tensor[] exampleInputs,
                                         ModuleMultiForwardFunction forwardFn,
                                         Options options, File pt2File)
            throws IOException {
        Options o = options != null ? options : new Options();
        o.outputDir = pt2File.getAbsoluteFile().getParent();
        o.modelName = stripExtension(pt2File.getName());
        Result r = exportMulti(module, exampleInputs, forwardFn, o);
        return new File(r.pt2Path);
    }

    /**
     * 导出 eager 模块为 AOTI .pt2 包，并直接返回 .pt2 文件。
     */
    public static File exportToFile(Module module, Tensor[] exampleInputs,
                                    Options options, File pt2File)
            throws IOException {
        Options o = options != null ? options : new Options();
        o.outputDir = pt2File.getAbsoluteFile().getParent();
        o.modelName = stripExtension(pt2File.getName());
        Result r = export(module, exampleInputs, o);
        return new File(r.pt2Path);
    }

    /**
     * 导出 TorchScript 模块为 AOTI .pt2 包，并直接返回 .pt2 文件。
     */
    public static File exportToFile(JitModule module, Tensor[] exampleInputs,
                                    Options options, File pt2File)
            throws IOException {
        Options o = options != null ? options : new Options();
        o.outputDir = pt2File.getAbsoluteFile().getParent();
        o.modelName = stripExtension(pt2File.getName());
        Result r = export(module, exampleInputs, o);
        return new File(r.pt2Path);
    }

    private static String stripExtension(String name) {
        int i = name.lastIndexOf('.');
        return i > 0 ? name.substring(0, i) : name;
    }

    /** 多输入导出：调用 C++ 侧的 export_nn_module_multi_to_pt2_flat。 */
    private static Result exportMultiImpl(Module module, Tensor[] exampleInputs,
                                          Options o,
                                          ModuleMultiForwardFunction forwardFn)
            throws IOException {
        org.bytedeco.pytorch.TensorVector inputs = toVector(exampleInputs);
        String raw = export_nn_module_multi_to_pt2_flat(
                module, inputs, o.outputDir, o.modelName,
                o.device.deviceName(), o.makePt2, o.verbose,
                o.torchIncludeDir, o.torchLibDir, o.compiler, forwardFn);        if (raw == null || raw.isEmpty()) {
            throw new IOException("AOTI 导出失败，详见 stderr 输出");
        }
        String[] parts = raw.split("\n");
        if (parts.length < 5) {
            throw new IOException("AOTI 导出返回格式异常: " + raw);
        }
        return new Result(parts[0], parts[1], parts[2],
                          Integer.parseInt(parts[3]), Integer.parseInt(parts[4]));
    }

    // ------------------------------------------------------------------
    // 内部：调用 C++
    // ------------------------------------------------------------------

    private static Result exportImpl(Object module, Tensor[] exampleInputs,
                                     Options o, ModuleForwardFunction forwardFn)
            throws IOException {
        org.bytedeco.pytorch.TensorVector inputs = toVector(exampleInputs);
        String raw;
        if (module instanceof JitModule) {
            raw = export_jit_module_to_pt2_flat(
                    (JitModule) module, inputs, o.outputDir, o.modelName,
                    o.device.deviceName(), o.makePt2, o.verbose,
                    o.torchIncludeDir, o.torchLibDir, o.compiler);
        } else {
            raw = export_nn_module_to_pt2_flat(
                    (Module) module, inputs, o.outputDir, o.modelName,
                    o.device.deviceName(), o.makePt2, o.verbose,
                    o.torchIncludeDir, o.torchLibDir, o.compiler, forwardFn);
        }
        if (raw == null || raw.isEmpty()) {
            throw new IOException("AOTI 导出失败，详见 stderr 输出");
        }
        String[] parts = raw.split("\n");
        if (parts.length < 5) {
            throw new IOException("AOTI 导出返回格式异常: " + raw);
        }
        return new Result(parts[0], parts[1], parts[2],
                          Integer.parseInt(parts[3]), Integer.parseInt(parts[4]));
    }

    private static org.bytedeco.pytorch.TensorVector toVector(Tensor[] inputs) {
        org.bytedeco.pytorch.TensorVector v = new org.bytedeco.pytorch.TensorVector();
        if (inputs != null) {
            for (Tensor t : inputs) v.push_back(t);
        }
        return v;
    }

    // ------------------------------------------------------------------
    // 包结构查询
    // ------------------------------------------------------------------

    /**
     * 列出 .pt2 包内的全部条目路径（相对包根，不含根目录前缀）。
     *
     * 用于断言「包结构与 Python AOTI 一致」。
     */
    public static List<String> listEntries(String pt2Path) {
        List<String> out = new ArrayList<String>();
        // 注意：JavaCPP 的 StringVector 不是 java.lang.Iterable，
        // 必须用 size() / get(i) 逐个取。
        StringVector v = list_pt2_entries(pt2Path);
        for (int i = 0; i < v.size(); i++) {
            // StringVector.get(i) 返回 @StdString BytePointer，要转成 Java String。
            out.add(v.get(i).getString());
        }
        return out;
    }

    /** 列出 .pt2 包内的全部条目路径。 */
    public static List<String> listEntries(File pt2File) {
        return listEntries(pt2File.getAbsolutePath());
    }

    /**
     * 读取 .pt2 包内某个文本条目的内容。
     *
     * @param pt2Path 包路径
     * @param entry   条目路径（相对包根，例如
     *                "data/aotinductor/model/model.wrapper_metadata.json"）
     * @return 条目内容；不存在时返回 null
     */
    public static String readTextEntry(String pt2Path, String entry) {
        String s = read_pt2_text_entry(pt2Path, entry);
        return (s == null || s.isEmpty()) ? null : s;
    }

    /** 读取 .pt2 包内某个文本条目的内容。 */
    public static String readTextEntry(File pt2File, String entry) {
        return readTextEntry(pt2File.getAbsolutePath(), entry);
    }

    // ------------------------------------------------------------------
    // 产物类型判定
    // ------------------------------------------------------------------

    /**
     * 判定产物类型（按文件内容，而不是扩展名）。
     *
     * <p>返回的是 JavaCPP 生成的 {@code torch::aoti::ArtifactKind} 枚举，
     * 与 C++ 侧一一对应：
     * <ul>
     *   <li>{@code UNKNOWN} —— 无法识别</li>
     *   <li>{@code AOTI_PT2} —— AOTI .pt2 包（ZIP 归档，含 data/aotinductor/）</li>
     *   <li>{@code TORCHSCRIPT_PT} —— 老式 AOT / TorchScript .pt（ZIP 归档，含 code/）</li>
     *   <li>{@code PICKLE} —— pickle 文件</li>
     * </ul>
     *
     * @param path 产物路径
     * @return 产物类型
     */
    public static ArtifactKind detectKind(String path) {
        // 注意：JavaCPP 对 String 重载生成的是 int 返回值
        // （@Cast("torch::aoti::ArtifactKind")），需要自己转回枚举。
        return ArtifactKind.values()[detect_artifact_kind(path)];
    }

    /** 判定产物类型（按文件内容，而不是扩展名）。 */
    public static ArtifactKind detectKind(File file) {
        return detectKind(file.getAbsolutePath());
    }

    /**
     * 判定产物类型的可读名称。
     *
     * @param path 产物路径
     * @return "AOTI_PT2" / "TORCHSCRIPT_PT" / "PICKLE" / "UNKNOWN"
     */
    public static String describeKind(String path) {
        return detectKind(path).toString();
    }
}
