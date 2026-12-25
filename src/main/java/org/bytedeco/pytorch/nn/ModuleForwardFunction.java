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
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 */
package org.bytedeco.pytorch.nn;

import org.bytedeco.javacpp.FunctionPointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.annotation.ByRef;
import org.bytedeco.javacpp.annotation.ByVal;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;

/**
 * eager {@link Module} 的 forward 回调（JavaCPP {@link FunctionPointer}）。
 *
 * <p><b>为什么需要它：</b>{@code torch::nn::Module::forward(const Tensor&)} 在
 * libtorch 里是一个<b>非虚</b>的 inline shim，它转发到虚函数
 * {@code forward_tensor(input)}；而 {@code SequentialImpl::forward} /
 * {@code LinearImpl::forward} 都是<b>模板</b>成员函数，<b>没有</b>覆写
 * {@code forward_tensor}。因此在 C++ 侧若只持有 {@code torch::nn::Module&}
 * 并调用 {@code module.forward(x)}，会落到默认实现
 * {@code TORCH_CHECK(false, "Module::forward_tensor(input) is not implemented")}
 * 而抛异常。
 *
 * <p>解决方式：由 Java 侧把「具体类型的 forward」通过本回调传进 C++。
 * 由于 {@code torch::jit::tracer::trace} 用的是线程局部 {@code TracingState}，
 * Java 回调在同一线程内执行时，其内部发出的 ATen 算子会被 seamless 地
 * 记录进 trace 图里。
 *
 * <p>对应 C++ 签名：
 * {@code std::function<at::Tensor(const torch::nn::Module&, const at::Tensor&)>}
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class ModuleForwardFunction extends FunctionPointer {
    static {
        Loader.load();
    }

    /**
     * Pointer cast constructor. Invokes {@link Pointer#Pointer(Pointer)}.
     */
    public ModuleForwardFunction(Pointer p) {
        super(p);
    }

    protected ModuleForwardFunction() {
        allocate();
    }

    private native void allocate();

    /**
     * 调用具体模块类型的 forward。
     *
     * <p>签名必须与 C++ 侧 {@code ModuleForwardFunction} 一致：
     * {@code std::function<at::Tensor(torch::nn::Module&, at::Tensor&)>}
     *
     * @param module 被调用的模块（Java 侧需要 recover 出具体类型）
     * @param input  输入张量
     * @return 输出张量
     */
    public native @ByVal Tensor call(@ByRef Module module, @ByRef Tensor input);
}
