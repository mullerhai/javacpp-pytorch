/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.nn;

import org.bytedeco.javacpp.FunctionPointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.annotation.ByRef;
import org.bytedeco.javacpp.annotation.ByVal;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;

/**
 * eager {@link Module} 的「多输入」forward 回调（JavaCPP {@link FunctionPointer}）。
 *
 * <p><b>为什么需要它：</b>推荐系统（{@code org.bytedeco.pytorch.recommend}）
 * 里的模型大多不是单张量输入，而是结构化输入：
 * <pre>
 *   public Tensor forward(Map&lt;String, Tensor&gt; sparseFeats,
 *                         Map&lt;String, Tensor&gt; denseFeats)
 * </pre>
 * 单张量的 {@link ModuleForwardFunction} 表达不了这种签名。
 *
 * <p><b>怎么用：</b>把 Map 里的各个张量按<b>固定顺序</b>摊平成一个
 * {@link TensorVector} 作为示例输入；回调里再按同样的顺序还原成 Map
 * 调用模型：
 * <pre>
 * // 摊平
 * TensorVector flat = new TensorVector();
 * for (String name : names) flat.push_back(batch.get(name));
 *
 * ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
 *     &#64;Override public Tensor call(Module m, TensorVector ins) {
 *         Map&lt;String, Tensor&gt; batch = new LinkedHashMap&lt;&gt;();
 *         for (int i = 0; i &lt; ins.size(); i++) batch.put(names.get(i), ins.get(i));
 *         return ((DeepFM) m).forward(batch);
 *     }
 * };
 * </pre>
 *
 * <p>C++ 侧 trace 出来的图因此有 N 个输入，导出的 {@code .pt2} 包的
 * forward 也有 N 个参数 —— 与 Python 的 {@code torch.export} 对多输入
 * 模型的处理一致。
 *
 * <p>对应 C++ 签名：
 * {@code std::function<at::Tensor(torch::nn::Module&, std::vector<at::Tensor>&)>}
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class ModuleMultiForwardFunction extends FunctionPointer {
    static {
        Loader.load();
    }

    /**
     * Pointer cast constructor. Invokes {@link Pointer#Pointer(Pointer)}.
     */
    public ModuleMultiForwardFunction(Pointer p) {
        super(p);
    }

    protected ModuleMultiForwardFunction() {
        allocate();
    }

    private native void allocate();

    /**
     * 调用具体模块类型的 forward（多输入版）。
     *
     * <p>签名必须与 C++ 侧 {@code ModuleMultiForwardFunction} 一致：
     * {@code std::function<at::Tensor(torch::nn::Module&, std::vector<at::Tensor>&)>}
     *
     * @param module 被调用的模块（Java 侧需要 recover 出具体类型）
     * @param inputs 摊平后的输入张量（顺序与示例输入一致）
     * @return 输出张量
     */
    public native @ByVal Tensor call(@ByRef Module module, @ByRef TensorVector inputs);
}
