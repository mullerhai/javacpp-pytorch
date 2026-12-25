/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.aot;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;
import org.bytedeco.pytorch.nn.ModuleForwardFunction;

import java.io.File;
import java.io.IOException;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * AOT（Ahead-Of-Time）模型导出器 —— 纯 C++ / 纯 Java，不依赖 Python。
 *
 * <p>与 Python 侧的对应关系：
 * <ul>
 *   <li>{@code torch.jit.freeze}               → {@link #freeze} 选项</li>
 *   <li>{@code torch.jit.optimize_for_inference} → {@link #optimize} 选项</li>
 *   <li>{@code torch.jit.save}                  → 标准归档格式（{@code .pt}）</li>
 *   <li>{@code torch.jit.save(..., _extra_files)} → 移动端格式（{@code .ptm}）</li>
 * </ul>
 *
 * <p>设备支持：{@code cpu} / {@code mps} / {@code cuda} / {@code mpi}。
 *
 * <p>产物可被 Python 侧用 {@code torch.jit.load(path)} 直接加载验证。
 *
 * <pre>
 * AOTExporter.export(module, new Tensor[]{input},
 *                     new AOTOptions().device("cpu").freeze(true),
 *                     new File("model.ptm"));
 * </pre>
 */
public final class AOTExporter {
    private AOTExporter() { }

    // ------------------------------------------------------------------
    // 设备枚举
    // ------------------------------------------------------------------

    /** 目标设备类型。 */
    public enum Device {
        CPU("cpu"), MPS("mps"), CUDA("cuda"), MPI("mpi");

        private final String name;

        Device(String name) { this.name = name; }

        public String deviceName() { return name; }

        @Override public String toString() { return name; }

        /** 按名字解析，兼容 "cpu" / "mps" / "cuda" / "mpi" / "gpu"。 */
        public static Device parse(String s) {
            String n = s == null ? "" : s.trim().toLowerCase();
            switch (n) {
                case "cpu": return CPU;
                case "mps": return MPS;
                case "cuda":
                case "gpu": return CUDA;
                case "mpi": return MPI;
                default:
                    throw new IllegalArgumentException("不支持的设备: " + s);
            }
        }
    }

    // ------------------------------------------------------------------
    // 选项
    // ------------------------------------------------------------------

    /** AOT 导出选项。 */
    public static final class Options {
        /** 目标设备，默认 CPU。 */
        public Device device = Device.CPU;
        /** 是否冻结参数（torch.jit.freeze）。 */
        public boolean freeze = true;
        /** 是否做推理优化（torch.jit.optimize_for_inference）。 */
        public boolean optimize = false;
        /** 是否输出移动端格式（true: .ptm，false: 标准 .pt 归档）。 */
        public boolean mobile = true;
        /** 是否保留调试信息。 */
        public boolean debugInfo = false;

        public Options device(Device d) { this.device = d; return this; }
        public Options device(String d) { this.device = Device.parse(d); return this; }
        public Options freeze(boolean b) { this.freeze = b; return this; }
        public Options optimize(boolean b) { this.optimize = b; return this; }
        public Options mobile(boolean b) { this.mobile = b; return this; }
        public Options debugInfo(boolean b) { this.debugInfo = b; return this; }
    }

    // ------------------------------------------------------------------
    // 导出
    // ------------------------------------------------------------------

    /** 导出 eager 模块为 AOT 文件，返回写入的字节数。 */
    public static long export(Module module, Tensor[] exampleInputs,
                              Options options, File file) throws IOException {
        Options o = options != null ? options : new Options();
        file.getParentFile().mkdirs();
        // 提供具体类型的 forward 回调，否则 C++ 侧的 torch::nn::Module& 无法
        // 正确分发到 SequentialImpl / LinearImpl 等具体类型（基类 forward 是非虚 shim）。
        ModuleForwardFunction forwardFn = ModuleForwardBridge.create(module);
        return export_nn_module_to_aot(
                module, toVector(exampleInputs), file.getAbsolutePath(),
                o.device.deviceName(), o.freeze, o.optimize, o.mobile, o.debugInfo,
                forwardFn);
    }

    /** 导出 TorchScript 模块为 AOT 文件，返回写入的字节数。 */
    public static long export(JitModule module, Options options, File file)
            throws IOException {
        Options o = options != null ? options : new Options();
        file.getParentFile().mkdirs();
        return export_jit_module_to_aot(
                module, file.getAbsolutePath(), o.device.deviceName(),
                o.freeze, o.optimize, o.mobile, o.debugInfo);
    }

    /** 加载 AOT / TorchScript 模型文件。 */
    public static JitModule load(File file) {
        return load_aot_module(file.getAbsolutePath());
    }

    /** 把 eager 模块 trace 成 TorchScript 模块。 */
    public static JitModule trace(Module module, Tensor[] exampleInputs,
                                  Options options) {
        Options o = options != null ? options : new Options();
        ModuleForwardFunction forwardFn = ModuleForwardBridge.create(module);
        return trace_nn_module_to_jit(
                module, toVector(exampleInputs), o.device.deviceName(),
                forwardFn);
    }

    private static org.bytedeco.pytorch.TensorVector toVector(Tensor[] inputs) {
        org.bytedeco.pytorch.TensorVector v = new org.bytedeco.pytorch.TensorVector();
        if (inputs != null) {
            for (Tensor t : inputs) v.push_back(t);
        }
        return v;
    }
}
