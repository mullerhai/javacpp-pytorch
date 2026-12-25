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

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * QAT 核心模块：FakeQuant —— forward 量化、backward 直通（Straight-Through Estimator）。
 *
 * <p>插入到网络中的位置：</p>
 * <ul>
 *   <li><b>权重量化</b>：包住权重张量本身（{@link QuantizeWeight}）；</li>
 *   <li><b>激活量化</b>：包住某个激活（{@link FakeQuantize}）。</li>
 * </ul>
 *
 * <p>训练时用 observer 动态更新 scale；导出时固定 scale 转成真量化。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class FakeQuantModule extends Module {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    protected Observer observer;
    protected QuantDType dtype;
    protected Observer.Granularity granularity;
    protected boolean symmetric;
    protected int groupSize;
    protected boolean enabled = true;

    public FakeQuantModule(QuantDType dtype, Observer.Granularity granularity,
                           boolean symmetric, int groupSize) {
        super();
        this.dtype = dtype;
        this.granularity = granularity;
        this.symmetric = symmetric;
        this.groupSize = groupSize;
        this.observer = new MinMaxObserver(dtype, granularity, symmetric);
    }

    /** 用已有 observer 初始化（QAT 中持续更新）。 */
    public FakeQuantModule(Observer observer, QuantDType dtype) {
        super();
        this.observer = observer;
        this.dtype = dtype;
        this.granularity = observer.granularity();
        this.symmetric = observer.symmetric();
        this.groupSize = observer.groupSize();
    }

    /**
     * 对输入做 fake-quant。
     *
     * @param x 输入
     * @return 量化到格点但仍是浮点的张量
     */
    public Tensor forward(Tensor x) {
        if (!enabled || x == null || !x.defined()) return x;
        observer.observe(x);
        Tensor[] qp = observer.calculateQParams();
        try {
            if (granularity == Observer.Granularity.PER_GROUP) {
                return Observer.fakeQuantizeGroupWise(x, dtype, groupSize, symmetric);
            }
            if (qp[0].numel() > 1) {
                long[] shape = new long[(int) x.dim()];
                java.util.Arrays.fill(shape, 1L);
                shape[0] = qp[0].size(0);
                return torch.fake_quantize_per_channel_affine(x, qp[0].reshape(shape), qp[1].reshape(shape),
                        0, dtype.qmin(), dtype.qmax());
            }
            return torch.fake_quantize_per_tensor_affine(x, qp[0].item_double(), qp[1].item_long(),
                    dtype.qmin(), dtype.qmax());
        } finally {
            qp[0].close();
            qp[1].close();
        }
    }

    public void setEnabled(boolean v) { this.enabled = v; }
    public boolean isEnabled() { return enabled; }
    public Observer observer() { return observer; }
    public void resetObserver() { observer.reset(); }

    /** 导出当前 scale / zero_point。 */
    public Map<String, Object> exportQParams() {
        Map<String, Object> m = new LinkedHashMap<>();
        if (observer.isCalibrated()) {
            Tensor[] qp = observer.calculateQParams();
            try {
                m.put("scale", qp[0]);
                m.put("zero_point", qp[1]);
            } finally {
                qp[0].close();
                qp[1].close();
            }
        }
        m.put("dtype", dtype.toString());
        m.put("granularity", granularity.toString());
        m.put("symmetric", symmetric);
        m.put("group_size", groupSize);
        return m;
    }
}
