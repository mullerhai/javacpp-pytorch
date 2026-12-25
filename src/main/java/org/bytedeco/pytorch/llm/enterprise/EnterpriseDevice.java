/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or as provided by the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;

import java.util.Locale;

/**
 * <b>企业级设备策略</b> —— 统一解析「模型应该跑在哪个设备上」并把权重/张量迁移过去。
 *
 * <p><b>设计目标（对应线上事故）</b>：之前大量入口硬编码 {@code "cpu"}，
 * 导致 MacBook 上加载 7B 模型后推理慢 20~50 倍。本类把设备选择收敛成
 * <b>一个可预测的优先级链</b>：</p>
 *
 * <pre>
 *   显式指定 (API 参数)  &gt;  系统属性 -Djnpytorch.device  &gt;  环境变量 JNPYTORCH_DEVICE
 *        &gt;  自动探测 (AUTO)
 * </pre>
 *
 * <p><b>AUTO 的探测顺序</b>（企业级默认：优先用 GPU 加速）：</p>
 * <ol>
 *   <li><b>CUDA</b> —— 有 NVIDIA 卡就用（企业训练/生产主力）</li>
 *   <li><b>MPS</b> —— Apple Silicon（macOS 12+）的 Metal 加速</li>
 *   <li><b>CPU</b> —— 兜底</li>
 * </ol>
 *
 * <p>即「<b>GPU 优先</b>」，而不是「CPU 兜底优先」。</p>
 *
 * <p><b>使用方式</b>：</p>
 * <pre>{@code
 * EnterpriseDevice dev = EnterpriseDevice.auto();          // cuda / mps / cpu
 * EnterpriseDevice dev = EnterpriseDevice.of("mps");       // 显式
 * dev.moveTo(model);                                      // 迁移整个 Module
 * Tensor ids = dev.tensorOf(new long[][]{{1,2,3}});         // 在目标设备上造张量
 * }</pre>
 */
public final class EnterpriseDevice {

    /** 设备类别。 */
    public enum Kind {
        /** 自动探测（GPU 优先）。 */
        AUTO,
        /** NVIDIA CUDA。 */
        CUDA,
        /** Apple Metal (MPS)。 */
        MPS,
        /** Intel/AMD XPU。 */
        XPU,
        /** CPU。 */
        CPU;

        /** 解析设备名（"cuda" / "cuda:1" / "mps" / "xpu" / "cpu" / "auto"）。 */
        public static Kind parse(String s) {
            if (s == null || s.isBlank()) return AUTO;
            String n = s.trim().toLowerCase(Locale.ROOT);
            if (n.startsWith("cuda") || n.equals("gpu") || n.equals("nvidia")) return CUDA;
            if (n.startsWith("mps") || n.equals("metal")) return MPS;
            if (n.startsWith("xpu")) return XPU;
            if (n.equals("cpu")) return CPU;
            return AUTO;
        }
    }

    /** 系统属性名。 */
    public static final String PROP = "jnpytorch.device";
    /** 环境变量名。 */
    public static final String ENV = "JNPYTORCH_DEVICE";

    private static Boolean cudaCache;
    private static Boolean mpsCache;

    private final Kind kind;
    private final int index;
    private final String source;

    private EnterpriseDevice(Kind kind, int index, String source) {
        this.kind = kind;
        this.index = index;
        this.source = source;
    }

    // ------------------------------------------------------------------
    // 工厂
    // ------------------------------------------------------------------

    /** AUTO 设备（CUDA &gt; MPS &gt; CPU）。 */
    public static EnterpriseDevice auto() {
        return new EnterpriseDevice(Kind.AUTO, 0, "auto");
    }

    /** 解析设备字符串；null/空 → AUTO。 */
    public static EnterpriseDevice of(String spec) {
        if (spec == null || spec.isBlank()) return auto();
        String s = spec.trim();
        Kind k = Kind.parse(s);
        int idx = 0;
        int colon = s.indexOf(':');
        if (colon > 0 && colon + 1 < s.length()) {
            try {
                idx = Integer.parseInt(s.substring(colon + 1).trim());
            } catch (NumberFormatException ignored) {
                idx = 0;
            }
        }
        return new EnterpriseDevice(k, idx, "explicit:" + s);
    }

    /** 解析设备字符串，非法值回退到 AUTO。 */
    public static EnterpriseDevice of(String spec, EnterpriseDevice fallback) {
        EnterpriseDevice d = of(spec);
        return d.kind == Kind.AUTO && fallback != null ? fallback : d;
    }

    /**
     * 全局默认设备：属性 → 环境变量 → AUTO。
     */
    public static EnterpriseDevice globalDefault() {
        String prop = System.getProperty(PROP);
        if (prop != null && !prop.isBlank()) {
            return new EnterpriseDevice(Kind.parse(prop), 0, "sysprop");
        }
        String env = System.getenv(ENV);
        if (env != null && !env.isBlank()) {
            return new EnterpriseDevice(Kind.parse(env), 0, "env");
        }
        return auto();
    }

    // ------------------------------------------------------------------
    // 解析
    // ------------------------------------------------------------------

    /**
     * 解析成最终设备类型（AUTO 会被实际探测结果替换）。
     *
     * <p><b>GPU 优先</b>：CUDA 可用 → CUDA；否则 macOS + MPS 可用 → MPS；否则 CPU。</p>
     */
    public Kind resolvedKind() {
        switch (kind) {
            case CUDA:
                return cudaAvailable() ? Kind.CUDA : fallbackKind();
            case MPS:
                return mpsAvailable() ? Kind.MPS : fallbackKind();
            case XPU:
                return Kind.XPU;
            case CPU:
                return Kind.CPU;
            case AUTO:
            default:
                return fallbackKind();
        }
    }

    private Kind fallbackKind() {
        if (cudaAvailable()) return Kind.CUDA;
        if (mpsAvailable()) return Kind.MPS;
        return Kind.CPU;
    }

    /** 解析后的设备名（"cuda:0" / "mps" / "cpu" / "xpu"）。 */
    public String name() {
        Kind k = resolvedKind();
        if (k == Kind.CUDA) return "cuda" + (index > 0 ? ":" + index : "");
        return k.name().toLowerCase(Locale.ROOT);
    }

    /** 设备字符串形式（等价于 {@link #name()}）。 */
    @Override
    public String toString() {
        return name();
    }

    /** 是否为加速设备（GPU）。 */
    public boolean isAccelerator() {
        Kind k = resolvedKind();
        return k == Kind.CUDA || k == Kind.MPS || k == Kind.XPU;
    }

    /** 是否为 CPU。 */
    public boolean isCpu() {
        return resolvedKind() == Kind.CPU;
    }

    /** 设备来源说明（诊断用）。 */
    public String source() {
        return source;
    }

    /** libtorch 的 {@link Device} 句柄。 */
    public Device device() {
        Kind k = resolvedKind();
        switch (k) {
            case CUDA:
                return new Device(torch.kCUDA(), (byte) index);
            case MPS:
                return new Device(torch.kMPS());
            case XPU:
                return new Device(torch.kXPU());
            case CPU:
            default:
                return new Device(torch.kCPU());
        }
    }

    // ------------------------------------------------------------------
    // 可用性探测
    // ------------------------------------------------------------------

    /** CUDA 是否可用（结果缓存）。 */
    public static synchronized boolean cudaAvailable() {
        if (cudaCache == null) {
            try {
                cudaCache = torch.cuda_is_available();
            } catch (Throwable t) {
                cudaCache = Boolean.FALSE;
            }
        }
        return cudaCache;
    }

    /** MPS 是否可用（结果缓存）。 */
    public static synchronized boolean mpsAvailable() {
        if (mpsCache == null) {
            boolean ok = false;
            try {
                ok = torch.hasMPS();
            } catch (Throwable ignored) {
                ok = false;
            }
            if (!ok) {
                // 老版本 bindings 没有 hasMPS()，用「能不能在 mps 上造张量」来探测
                try {
                    Tensor probe = torch.zeros(new long[]{1L},
                            new TensorOptions(ScalarType.Float)
                                    .device(new DeviceOptional(new Device(torch.kMPS()))));
                    probe.close();
                    ok = true;
                } catch (Throwable ignored) {
                    ok = false;
                }
            }
            mpsCache = ok;
        }
        return mpsCache;
    }

    /** 探测描述（用于日志）。 */
    public static String probe() {
        return "cuda=" + cudaAvailable() + ", mps=" + mpsAvailable()
                + ", os=" + System.getProperty("os.name", "").toLowerCase(Locale.ROOT)
                + ", arch=" + System.getProperty("os.arch", "");
    }

    // ------------------------------------------------------------------
    // 迁移
    // ------------------------------------------------------------------

    /**
     * 把整个 Module（含参数与 buffer）搬到目标设备。
     *
     * <p>CPU → GPU 的搬移是<b>真实拷贝</b>（GPU 没有 mmap 语义），
     * 因此这里必须是显式动作，不能靠「默认 cpu」蒙混过去。</p>
     *
     * @return 是否真的发生了迁移（已在目标设备时返回 false）
     */
    public boolean moveTo(Module module) {
        if (module == null) return false;
        Kind k = resolvedKind();
        if (k == Kind.CPU) {
            // 显式 CPU 时仍然执行 to()，保证从 GPU 搬回来
            module.to(device(), /*non_blocking=*/false);
            return true;
        }
        module.to(device(), /*non_blocking=*/false);
        return true;
    }

    /** 把单个张量搬到目标设备（保持 dtype）。 */
    public Tensor moveTo(Tensor t) {
        if (t == null || !t.defined()) return t;
        return t.to(device(), t.scalar_type());
    }

    /** 把张量搬到目标设备并转换 dtype。 */
    public Tensor moveTo(Tensor t, ScalarType dtype) {
        if (t == null || !t.defined()) return t;
        return t.to(device(), dtype);
    }

    /** 在目标设备上创建 float32 张量选项。 */
    public TensorOptions floatOptions() {
        return new TensorOptions(ScalarType.Float)
                .device(new DeviceOptional(device()));
    }

    /** 在目标设备上创建指定 dtype 的张量选项。 */
    public TensorOptions options(ScalarType dtype) {
        return new TensorOptions(dtype)
                .device(new DeviceOptional(device()));
    }

    /** 在目标设备上创建 long 张量选项。 */
    public TensorOptions longOptions() {
        return new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(device()));
    }

    /** 在目标设备上创建张量（来自二维数组）。 */
    public Tensor tensorOf(long[][] values) {
        return torch.tensor(values).to(device(), ScalarType.Long);
    }

    /** 在目标设备上创建一维张量。 */
    public Tensor tensorOf(long[] values) {
        return torch.tensor(values).to(device(), ScalarType.Long);
    }

    /** 便捷：ScalarType 可空包装。 */
    public static ScalarTypeOptional scalarType(ScalarType t) {
        return new ScalarTypeOptional(t);
    }
}
