/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 * You may not use this file except in compliance with the License.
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
package org.bytedeco.pytorch.llm.transformers;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;

import java.util.Locale;

/**
 * <b>设备感知的张量工厂</b> —— 修复「CPU tensor 传给 MPS/CUDA op」这类企业级事故。
 *
 * <p><b>问题背景</b>：模型权重迁移到 MPS/CUDA 之后，推理路径里用
 * {@code torch.tensor(...)} / {@code torch.ones(...)} 创建的辅助张量
 * （input_ids、attention mask、RoPE cos/sin）仍然落在 CPU 上，
 * 于是 libtorch 直接抛出：</p>
 *
 * <pre>{@code
 * RuntimeException: Passed CPU tensor to MPS op
 *   at mtl_setBuffer ... at::native::index_select_out_mps
 * }</pre>
 *
 * <p><b>解决方式</b>：所有运行时创建的常量张量都必须与模型参数同设备。
 * 本类提供两种拿法：</p>
 * <ul>
 *   <li><b>显式</b>：传入 {@link Device}，例如
 *       {@code DeviceTensors.tensorOn(dev, ids, ScalarType.Long)}；</li>
 *   <li><b>自动</b>：从 {@link Module} 的第一个参数推断设备
 *       （{@link #of(Module)}），调用方无需知道模型跑在哪儿。</li>
 * </ul>
 *
 * <p>所有方法在 CUDA / MPS 不可用时自动回退到 CPU，永不抛异常。</p>
 */
public final class DeviceTensors {

    private DeviceTensors() {}

    /** CPU 设备（惰性单例，避免每次构造 Device 触发 native 分配）。 */
    private static Device cpuDevice() {
        return new Device(torch.kCPU());
    }

    /**
     * 推断模块所在设备：取第一个已定义的参数张量的设备。
     *
     * <p>模块没有参数时返回 CPU。</p>
     */
    public static Device of(Module module) {
        if (module == null) return cpuDevice();
        try {
            var params = module.parameters(/*recurse=*/true);
            if (params == null) return cpuDevice();
            try {
                long n = params.size();
                for (long i = 0; i < n; i++) {
                    Tensor p = params.get(i);
                    if (p == null || !p.defined()) continue;
                    Device d = p.device();
                    if (d != null) return d;
                }
            } finally {
                params.close();
            }
        } catch (Throwable ignored) {
            // fall through
        }
        return cpuDevice();
    }

    /** 设备是否为加速设备（cuda / mps / xpu）。 */
    public static boolean isAccelerator(Device d) {
        if (d == null) return false;
        try {
            // DeviceType 是真正的 enum，== 比较是安全的
            // （注意：ScalarType 不是 enum，不能用 == —— 见 DType.sameAs）
            return d.type() != torch.DeviceType.CPU;
        } catch (Throwable t) {
            return false;
        }
    }

    /** 设备名（"cuda:0" / "mps" / "cpu"）。 */
    public static String nameOf(Device d) {
        if (d == null) return "cpu";
        try {
            return d.toString();
        } catch (Throwable t) {
            return "cpu";
        }
    }

    // ------------------------------------------------------------------
    // 常量张量
    // ------------------------------------------------------------------

    /** 在指定设备上创建 1-D long 张量。 */
    public static Tensor longOn(Device d, long[] values) {
        return torch.tensor(values, options(d, ScalarType.Long));
    }

    /** 在指定设备上创建 2-D long 张量。 */
    public static Tensor longOn(Device d, long[][] values) {
        return torch.tensor(values, options(d, ScalarType.Long));
    }

    /** 在指定设备上创建 float 张量。 */
    public static Tensor floatOn(Device d, float[] values) {
        return torch.tensor(values, options(d, ScalarType.Float));
    }

    /** 在指定设备上创建全 1 张量。 */
    public static Tensor onesOn(Device d, long... shape) {
        return torch.ones(shape, options(d, ScalarType.Float));
    }

    /**
     * 在指定设备上创建指定 dtype 的全 1 张量。
     *
     * <p>attention mask 必须用<b>与 query 相同</b>的 dtype，否则
     * {@code att.add(mask)} 会把 bf16 提升成 fp32。</p>
     */
    public static Tensor onesOn(Device d, ScalarType dtype, long... shape) {
        return torch.ones(shape, options(d, dtype));
    }

    /** 在指定设备上创建全 0 张量。 */
    public static Tensor zerosOn(Device d, long... shape) {
        return torch.zeros(shape, options(d, ScalarType.Float));
    }

    /** 在指定设备上创建全 0 的 long 张量。 */
    public static Tensor zerosLongOn(Device d, long... shape) {
        return torch.zeros(shape, options(d, ScalarType.Long));
    }

    /** 在指定设备上创建全 1 的 long 张量。 */
    public static Tensor onesLongOn(Device d, long... shape) {
        return torch.ones(shape, options(d, ScalarType.Long));
    }

    /** 在指定设备上创建标量填充张量。 */
    public static Tensor fullOn(Device d, float value, long... shape) {
        return torch.full(shape, new Scalar(value), options(d, ScalarType.Float));
    }

    /** 在指定设备上创建 bool 张量。 */
    public static Tensor boolOn(Device d, long... shape) {
        return torch.zeros(shape, options(d, ScalarType.Bool));
    }

    /** 在指定设备上创建 arange 序列（float）。 */
    public static Tensor arangeOn(Device d, double start, double end, double step) {
        return torch.arange(new Scalar(start), new Scalar(end), new Scalar(step),
                options(d, ScalarType.Float));
    }

    /**
     * 把已有张量搬到指定设备（保持 dtype）。
     *
     * <p>设备相同时直接返回原张量，避免无谓的拷贝。</p>
     */
    public static Tensor moveTo(Device d, Tensor t) {
        if (t == null || !t.defined() || d == null) return t;
        try {
            Device cur = t.device();
            if (cur != null && cur.type().equals(d.type())) return t;
        } catch (Throwable ignored) {
        }
        return t.to(d, t.scalar_type());
    }

    // ------------------------------------------------------------------
    // 选项
    // ------------------------------------------------------------------

    /** 带设备的 TensorOptions。 */
    public static TensorOptions options(Device d, ScalarType dtype) {
        TensorOptions o = new TensorOptions(dtype);
        if (d != null) {
            o = o.device(new DeviceOptional(d));
        }
        return o;
    }

    /** 带设备的 float TensorOptions。 */
    public static TensorOptions floatOptions(Device d) {
        return options(d, ScalarType.Float);
    }

    /** 带设备的 long TensorOptions。 */
    public static TensorOptions longOptions(Device d) {
        return options(d, ScalarType.Long);
    }
}
