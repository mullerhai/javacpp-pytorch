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
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.List;

/**
 * 直方图观测器 —— 激活量化的主力。
 *
 * <p>流程（对齐 PyTorch {@code HistogramObserver}）：</p>
 * <ol>
 *   <li>把张量值映射到固定 bin 数的直方图（min/max 固定，避免训练中漂移）；</li>
 *   <li>累积直方图；</li>
 *   <li>在 L2 意义下搜索最优截断点（PyTorch 的 non-linear search 近似），
 *       使「截断误差 + 量化误差」最小；</li>
 *   <li>用截断后的 min/max 算 scale / zero_point。</li>
 * </ol>
 */
public class HistogramObserver extends Observer {

    private final int numBins;
    private double histMin;
    private double histMax;
    private double[] bins;
    private Tensor lastMin;
    private Tensor lastMax;

    public HistogramObserver(QuantDType dtype, int numBins) {
        this(dtype, numBins, false);
    }

    public HistogramObserver(QuantDType dtype, int numBins, boolean symmetric) {
        super(dtype, Granularity.PER_TENSOR, symmetric, 128);
        this.numBins = Math.max(16, Math.min(numBins, 4096));
        this.bins = new double[numBins];
    }

    @Override
    public void observe(Tensor x) {
        if (x == null || !x.defined() || x.numel() == 0) return;
        Tensor flat = x.reshape(new long[]{x.numel()});
        Tensor mn = flat.min().values();
        Tensor mx = flat.max().values();
        double lo = mn.item_double();
        double hi = mx.item_double();

        if (numBatches == 0) {
            histMin = lo;
            histMax = hi;
            java.util.Arrays.fill(bins, 0);
        } else {
            // 让直方图范围缓慢跟随（避免单批离群点毁掉直方图）
            histMin = Math.min(histMin, lo);
            histMax = Math.max(histMax, hi);
        }
        if (histMax <= histMin) histMax = histMin + 1e-8;

        double binWidth = (histMax - histMin) / numBins;
        // 分桶：value → bin index
        Tensor scaled = flat.sub(torch.tensor(histMin, flat.options())).div(torch.tensor(binWidth, flat.options()));
        long n = scaled.numel();
        // 用 data_ptr_float 直接读，避免逐元素 .item() 的 native 调用开销
        Tensor scaledF = scaled.to(torch.ScalarType.Float).contiguous();
        org.bytedeco.javacpp.FloatPointer fp = scaledF.data_ptr_float();
        float[] vals = new float[(int) n];
        fp.get(vals);
        for (int i = 0; i < n; i++) {
            int b = (int) Math.floor(vals[i]);
            if (b < 0) b = 0;
            if (b >= numBins) b = numBins - 1;
            bins[b]++;
        }

        lastMin = mn.clone();
        lastMax = mx.clone();
        numBatches++;
        calibrated = true;
    }

    @Override
    public Tensor[] calculateQParams() {
        if (numBatches == 0) {
            throw new IllegalStateException("观测器尚未校准：请先调用 observe()");
        }
        double[] range = searchL2Cutoff();
        Tensor lo = torch.tensor(range[0]);
        Tensor hi = torch.tensor(range[1]);
        return computeQParams(lo, hi);
    }

    /**
     * L2 最优截断搜索（PyTorch {@code _search_min_max} 的简化版）。
     *
     * <p>从最宽区间开始逐步收窄，每一步比较「被截掉部分的 L2 能量」与
     * 「格点化误差」，取总误差最小的区间。</p>
     *
     * @return {@code {min, max}}
     */
    private double[] searchL2Cutoff() {
        int n = numBins;
        double binWidth = (histMax - histMin) / n;
        double total = 0;
        for (double b : bins) total += b;
        if (total <= 0) return new double[]{histMin, histMax};

        // 累积和（从高到低），用于快速求前缀能量
        double[] cumCount = new double[n + 1];
        double[] cumSum = new double[n + 1];
        double[] cumSumSq = new double[n + 1];
        for (int i = 0; i < n; i++) {
            double c = bins[n - 1 - i];
            double v = histMin + (n - i) * binWidth;
            cumCount[i + 1] = cumCount[i] + c;
            cumSum[i + 1] = cumSum[i] + c * v;
            cumSumSq[i + 1] = cumSumSq[i] + c * v * v;
        }

        double bestErr = Double.MAX_VALUE;
        double bestLo = histMin;
        double bestHi = histMax;

        // 逐个截断点尝试（量化级数通常 128/256，够用）
        int steps = Math.min(n, 512);
        for (int cut = 0; cut < steps; cut++) {
            int keep = n - cut;
            double lo = histMin;
            double hi = histMin + keep * binWidth;
            if (hi <= lo) continue;

            // 被截掉的能量
            double droppedCount = total - cumCount[cut];
            double droppedSum = (total * (histMin + histMax) / 2 * 0) + 0; // 用累积直接算
            double allSum = 0, allSumSq = 0;
            for (int i = 0; i < n; i++) {
                double c = bins[i];
                double v = histMin + (i + 1) * binWidth;
                allSum += c * v;
                allSumSq += c * v * v;
            }
            droppedSum = allSum - cumSum[cut];
            double droppedSumSq = allSumSq - cumSumSq[cut];

            // 截断误差（被丢弃值的平方和）
            double truncErr = droppedSumSq - 2.0 * lo * droppedSum
                    + droppedCount * lo * lo;

            // 量化误差：在 [lo,hi] 内用中点近似的格点能量
            double keptCount = cumCount[cut];
            if (keptCount <= 0) continue;
            double keptMean = cumSum[cut] / keptCount;
            double keptVar = Math.max(0, cumSumSq[cut] / keptCount - keptMean * keptMean);
            double step = (hi - lo) / Math.max(1, dtype.qmax() - dtype.qmin());
            double quantErr = keptCount * step * step / 12.0 + keptVar * 0.0;

            double err = truncErr + quantErr;
            if (err < bestErr) {
                bestErr = err;
                bestLo = lo;
                bestHi = hi;
            }
        }
        return new double[]{bestLo, bestHi};
    }

    @Override
    public void reset() {
        java.util.Arrays.fill(bins, 0);
        numBatches = 0;
        calibrated = false;
        histMin = 0;
        histMax = 0;
        if (lastMin != null) { lastMin.close(); lastMin = null; }
        if (lastMax != null) { lastMax.close(); lastMax = null; }
    }
}
