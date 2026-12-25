/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.quantizer;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Tensor;

import java.util.Locale;

/**
 * 量化数据类型的完整定义 —— 对齐 PyTorch / TorchAO 的 qdtype 语义。
 *
 * <p>每个类型带：native {@code ScalarType}、位宽、有符号性、量化范围、
 * 以及「是否可由 observer 直接映射」的标志。</p>
 */
public enum QuantDType {
    /** 8-bit 无符号整型（权重与激活都用它）。 */
    UINT8(8, false, 0, 255),
    /** 8-bit 有符号整型（TorchAO / torchao 默认激活类型）。 */
    INT8(8, true, -128, 127),
    /** 4-bit 有符号整型（AWQ / GPTQ / bitsandbytes）。 */
    INT4(4, true, -8, 7),
    /** 2-bit 有符号整型（极端压缩）。 */
    INT2(2, true, -2, 1),
    /** FP8 E4M3（动态范围大，精度低）。 */
    FP8_E4M3(8, true, -448, 447),
    /** FP8 E5M2（动态范围更大，精度更低，用于梯度）。 */
    FP8_E5M2(8, true, -57344, 57344);

    private final int bits;
    private final boolean signed;
    private final int qmin;
    private final int qmax;

    QuantDType(int bits, boolean signed, int qmin, int qmax) {
        this.bits = bits;
        this.signed = signed;
        this.qmin = qmin;
        this.qmax = qmax;
    }

    public int bits() { return bits; }
    public boolean signed() { return signed; }
    public int qmin() { return qmin; }
    public int qmax() { return qmax; }
    public boolean isInteger() { return this != FP8_E4M3 && this != FP8_E5M2; }
    public boolean isFloat8() { return this == FP8_E4M3 || this == FP8_E5M2; }

    /** 对应的 native {@code ScalarType}。 */
    public org.bytedeco.pytorch.global.torch.ScalarType toScalarType() {
        switch (this) {
            case UINT8: return org.bytedeco.pytorch.global.torch.ScalarType.QUInt8;
            case INT8: return org.bytedeco.pytorch.global.torch.ScalarType.QInt8;
            case INT4:
            case INT2: return org.bytedeco.pytorch.global.torch.ScalarType.Char;
            case FP8_E4M3: return org.bytedeco.pytorch.global.torch.ScalarType.Float8_e4m3fn;
            case FP8_E5M2: return org.bytedeco.pytorch.global.torch.ScalarType.Float8_e5m2;
            default: return org.bytedeco.pytorch.global.torch.ScalarType.Float;
        }
    }

    /** 4-bit 在 Java 侧用 {@code Char} 承载时，单个字节可存两个 4-bit 值。 */
    public boolean packed() { return bits <= 4; }

    /** 压缩比（相对 FP32）。 */
    public double compressionRatio() { return 32.0 / bits; }

    /** 从字符串解析（大小写不敏感），接受 {@code int8} / {@code qint8} / {@code float8_e4m3fn} 等。 */
    public static QuantDType parse(String s) {
        if (s == null) throw new IllegalArgumentException("dtype 为空");
        String k = s.toLowerCase(Locale.ROOT).trim();
        switch (k) {
            case "uint8": case "quint8": return UINT8;
            case "int8": case "qint8": return INT8;
            case "int4": case "qint4": return INT4;
            case "int2": case "qint2": return INT2;
            case "fp8": case "float8": case "float8_e4m3fn": case "fp8_e4m3": return FP8_E4M3;
            case "float8_e5m2": case "fp8_e5m2": return FP8_E5M2;
            default: throw new IllegalArgumentException("不支持的量化类型: " + s);
        }
    }

    @Override
    public String toString() {
        return name().toLowerCase(Locale.ROOT);
    }
}
