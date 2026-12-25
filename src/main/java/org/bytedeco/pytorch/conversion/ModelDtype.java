/*
 * Copyright (C) 2020-2026 Samuel Audet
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
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.conversion;
import org.bytedeco.pytorch.quantizer.*;

import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.Locale;

/**
 * 模型<b>数据精度</b>枚举 —— 对齐 Python 的 {@code torch.dtype} 与
 * {@code safetensors} / {@code config.json} 里的 {@code torch_dtype} 字段。
 *
 * <p>与 {@link org.bytedeco.pytorch.quantizer.QuantDType} 的区别：
 * <ul>
 *   <li>{@code QuantDType} 是<b>量化</b>类型（int8 / int4 / fp8 …），
 *       表示「数值被离散化到有限个格子」；</li>
 *   <li>本枚举是<b>浮点 / 整数存储精度</b>，表示「数值以哪种原生精度存储」，
 *       对应 Python 的 {@code torch.float32} / {@code torch.bfloat16} …</li>
 * </ul>
 *
 * <p>Python 对应关系：
 * <pre>
 *   torch.float32  &lt;-&gt; FLOAT32   ("float32", "fp32", "f32", "torch.float32")
 *   torch.float16  &lt;-&gt; FLOAT16   ("float16", "fp16", "f16", "half")
 *   torch.bfloat16 &lt;-&gt; BFLOAT16  ("bfloat16", "bf16")
 *   torch.float64  &lt;-&gt; FLOAT64   ("float64", "fp64", "double")
 *   torch.int64    &lt;-&gt; INT64
 *   torch.int32    &lt;-&gt; INT32
 *   torch.int8     &lt;-&gt; INT8
 *   torch.uint8    &lt;-&gt; UINT8
 *   torch.bool     &lt;-&gt; BOOL
 * </pre>
 */
public enum ModelDtype {

    /** IEEE 754 单精度浮点（32 位）。Python: {@code torch.float32}。 */
    FLOAT32(ScalarType.Float, "float32", 32, "fp32", "f32", "float", "torch.float32"),

    /** IEEE 754 半精度浮点（16 位）。Python: {@code torch.float16}。 */
    FLOAT16(ScalarType.Half, "float16", 16, "fp16", "f16", "half", "torch.float16"),

    /**
     * 脑浮点（bfloat16，8 位指数 + 7 位尾数）。Python: {@code torch.bfloat16}。
     *
     * <p>与 fp16 的关键差异：指数位与 fp32 相同，因此<b>动态范围</b>一样大，
     * 但尾数只有 7 位，精度低于 fp16。大模型训练 / 推理的默认精度。
     */
    BFLOAT16(ScalarType.BFloat16, "bfloat16", 16, "bf16", "torch.bfloat16"),

    /** 双精度浮点（64 位）。Python: {@code torch.float64}。 */
    FLOAT64(ScalarType.Double, "float64", 64, "fp64", "f64", "double", "torch.float64"),

    /** 64 位有符号整数。Python: {@code torch.int64}。 */
    INT64(ScalarType.Long, "int64", 64, "i64", "torch.int64"),

    /** 32 位有符号整数。Python: {@code torch.int32}。 */
    INT32(ScalarType.Int, "int32", 32, "i32", "torch.int32"),

    /** 8 位有符号整数。Python: {@code torch.int8}。 */
    INT8(ScalarType.Char, "int8", 8, "i8", "torch.int8"),

    /** 8 位无符号整数。Python: {@code torch.uint8}。 */
    UINT8(ScalarType.Byte, "uint8", 8, "u8", "torch.uint8"),

    /** 布尔。Python: {@code torch.bool}。 */
    BOOL(ScalarType.Bool, "bool", 1, "torch.bool");

    private final ScalarType scalarType;
    private final String canonical;
    private final String[] aliases;
    private final int bits;

    ModelDtype(ScalarType scalarType, String canonical, int bits, String... aliases) {
        this.scalarType = scalarType;
        this.canonical = canonical;
        this.bits = bits;
        this.aliases = aliases;
    }

    /** 对应的 native {@code ScalarType}。 */
    public ScalarType scalarType() { return scalarType; }

    /** 规范名字（与 {@code torch.save} / safetensors metadata 一致），如 {@code "float32"}。 */
    public String canonical() { return canonical; }

    /** 位宽（bit）。 */
    public int bits() { return bits; }

    /** 是不是浮点精度。 */
    public boolean isFloatingPoint() {
        return this == FLOAT32 || this == FLOAT16 || this == BFLOAT16 || this == FLOAT64;
    }

    /** 是不是整型精度。 */
    public boolean isInteger() {
        return this == INT64 || this == INT32 || this == INT8 || this == UINT8 || this == BOOL;
    }

    /** 相对 FLOAT32 的理论压缩比（float64 则是 2 倍膨胀）。 */
    public double compressionRatio() { return 32.0 / bits; }

    /** 全部可接受的别名（包含规范名）。 */
    public String[] aliases() {
        String[] all = new String[aliases.length + 1];
        all[0] = canonical;
        System.arraycopy(aliases, 0, all, 1, aliases.length);
        return all;
    }

    /**
     * 解析 dtype 名字 —— 对齐 Python 的 {@code getattr(torch, name)}。
     *
     * <p>接受：{@code "float32"} / {@code "fp32"} / {@code "torch.float32"} /
     * {@code "FLOAT32"} / {@code "half"} …（大小写不敏感，允许下划线 / 连字符）。</p>
     *
     * @throws IllegalArgumentException 名字无法识别
     */
    public static ModelDtype parse(String name) {
        if (name == null) throw new IllegalArgumentException("dtype 不能为 null");
        String k = name.trim().toLowerCase(Locale.ROOT).replace('-', '_');
        for (ModelDtype d : values()) {
            for (String a : d.aliases()) {
                if (a.toLowerCase(Locale.ROOT).equals(k)) return d;
            }
        }
        throw new IllegalArgumentException("无法识别的 dtype: " + name);
    }

    /** 尝试解析，失败返回 {@code null}（不抛异常）。 */
    public static ModelDtype parseOrNull(String name) {
        try { return parse(name); } catch (IllegalArgumentException e) { return null; }
    }

    /** 从 native {@code ScalarType} 反查（找不到返回 {@code null}）。 */
    public static ModelDtype fromScalarType(ScalarType st) {
        if (st == null) return null;
        for (ModelDtype d : values()) {
            if (d.scalarType == st) return d;
        }
        return null;
    }

    /** {@code "torch.float32"} 形式（Python 代码里最常用）。 */
    public String torchName() { return "torch." + canonical; }

    @Override
    public String toString() { return canonical; }
}
