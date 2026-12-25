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

/**
 * 滑动平均观测器 —— 训练期动态校准。
 *
 * <p>用指数滑动平均（EMA）累积 min/max，让 scale 随训练稳定收敛，
 * 避免每步都用单批数据导致 scale 剧烈抖动。</p>
 */
public class MovingAverageObserver extends Observer {

    private final double momentum;
    private Tensor emaMin;
    private Tensor emaMax;

    public MovingAverageObserver(QuantDType dtype, double momentum) {
        this(dtype, momentum, false);
    }

    public MovingAverageObserver(QuantDType dtype, double momentum, boolean symmetric) {
        super(dtype, Granularity.PER_TENSOR, symmetric, 128);
        if (momentum <= 0 || momentum > 1) {
            throw new IllegalArgumentException("momentum 必须在 (0,1]，收到 " + momentum);
        }
        this.momentum = momentum;
    }

    @Override
    public void observe(Tensor x) {
        if (x == null || !x.defined() || x.numel() == 0) return;
        Tensor[] mm = observeMinMax(x);
        if (emaMin == null) {
            emaMin = mm[0].clone();
            emaMax = mm[1].clone();
        } else {
            double m = momentum;
            emaMin = emaMin.mul(new org.bytedeco.pytorch.Scalar(m)).add(mm[0].mul(new org.bytedeco.pytorch.Scalar(1.0 - m)));
            emaMax = emaMax.mul(new org.bytedeco.pytorch.Scalar(m)).add(mm[1].mul(new org.bytedeco.pytorch.Scalar(1.0 - m)));
        }
        minValue = emaMin.clone();
        maxValue = emaMax.clone();
        numBatches++;
        calibrated = true;
    }

    @Override
    public Tensor[] calculateQParams() {
        if (emaMin == null) throw new IllegalStateException("观测器尚未校准：请先调用 observe()");
        return computeQParams(emaMin, emaMax);
    }

    @Override
    public void reset() {
        if (emaMin != null) { emaMin.close(); emaMin = null; }
        if (emaMax != null) { emaMax.close(); emaMax = null; }
        minValue = null;
        maxValue = null;
        numBatches = 0;
        calibrated = false;
    }
}
