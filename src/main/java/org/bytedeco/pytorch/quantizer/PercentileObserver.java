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
 * 分位数观测器 —— 用分位数代替 min/max，抗离群点。
 *
 * <p>例如 {@code percentile=0.999} 表示取 0.1% / 99.9% 分位作为范围，
 * 裁掉极端离群值（LLM 激活里常见）。</p>
 */
public class PercentileObserver extends Observer {

    private final double percentile;
    private Tensor lo;
    private Tensor hi;

    public PercentileObserver(QuantDType dtype, double percentile) {
        this(dtype, percentile, false);
    }

    public PercentileObserver(QuantDType dtype, double percentile, boolean symmetric) {
        super(dtype, Granularity.PER_TENSOR, symmetric, 128);
        if (percentile <= 0 || percentile >= 1) {
            throw new IllegalArgumentException("percentile 必须在 (0,1) 之间，收到 " + percentile);
        }
        this.percentile = percentile;
    }

    @Override
    public void observe(Tensor x) {
        if (x == null || !x.defined() || x.numel() == 0) return;
        Tensor flat = x.reshape(new long[]{x.numel()}).to(torch.ScalarType.Float);
        org.bytedeco.pytorch.T_TensorTensor_T sortedRet = torch.sort(flat);
        Tensor sorted = sortedRet.get0();
        long n = sorted.size(0);

        long loIdx = (long) Math.floor((1.0 - percentile) * 0.5 * n);
        long hiIdx = (long) Math.ceil((1.0 - (1.0 - percentile) * 0.5) * n) - 1;
        if (loIdx < 0) loIdx = 0;
        if (hiIdx >= n) hiIdx = n - 1;
        if (hiIdx < loIdx) hiIdx = loIdx;

        Tensor l = sorted.select(0, loIdx).clone();
        Tensor h = sorted.select(0, hiIdx).clone();

        if (lo == null) {
            lo = l;
            hi = h;
        } else {
            lo = torch.minimum(lo, l);
            hi = torch.maximum(hi, h);
        }
        numBatches++;
        calibrated = true;
    }

    @Override
    public Tensor[] calculateQParams() {
        if (lo == null) throw new IllegalStateException("观测器尚未校准：请先调用 observe()");
        return computeQParams(lo, hi);
    }

    @Override
    public void reset() {
        if (lo != null) { lo.close(); lo = null; }
        if (hi != null) { hi.close(); hi = null; }
        numBatches = 0;
        calibrated = false;
    }
}
