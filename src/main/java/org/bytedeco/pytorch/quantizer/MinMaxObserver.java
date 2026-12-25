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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * Min/Max 观测器 —— 权重 PTQ 的默认选择。
 *
 * <p>用观测到的绝对 min/max 直接定 scale，无任何分布假设，误差有界
 * （但离群点会拉大量程，浪费精度）。</p>
 */
public class MinMaxObserver extends Observer {

    public MinMaxObserver(QuantDType dtype) {
        this(dtype, Granularity.PER_TENSOR, false);
    }

    public MinMaxObserver(QuantDType dtype, Granularity granularity) {
        this(dtype, granularity, false);
    }

    public MinMaxObserver(QuantDType dtype, Granularity granularity, boolean symmetric) {
        super(dtype, granularity, symmetric, 128);
    }

    @Override
    public void observe(Tensor x) {
        if (x == null || !x.defined() || x.numel() == 0) return;
        Tensor[] mm = observeMinMax(x);
        if (minValue == null) {
            minValue = mm[0].clone();
            maxValue = mm[1].clone();
        } else {
            minValue = torch.minimum(minValue, mm[0]);
            maxValue = torch.maximum(maxValue, mm[1]);
        }        numBatches++;
        calibrated = true;
    }

    @Override
    public Tensor[] calculateQParams() {
        if (minValue == null || maxValue == null) {
            throw new IllegalStateException("观测器尚未校准：请先调用 observe()");
        }
        return computeQParams(minValue, maxValue);
    }

    @Override
    public void reset() {
        if (minValue != null) { minValue.close(); minValue = null; }
        if (maxValue != null) { maxValue.close(); maxValue = null; }
        numBatches = 0;
        calibrated = false;
    }
}
