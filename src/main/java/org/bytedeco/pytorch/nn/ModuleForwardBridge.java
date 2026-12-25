/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 */
package org.bytedeco.pytorch.nn;

import org.bytedeco.pytorch.Tensor;

/**
 * 构造把「具体模块类型的 forward」桥接进 C++ 的回调。
 *
 * <p>背景：libtorch 里 {@code torch::nn::Module::forward(const Tensor&)} 是
 * <b>非虚</b>的 inline shim，转发到虚函数 {@code forward_tensor(input)}；
 * 而 {@code SequentialImpl::forward} / {@code LinearImpl::forward} 都是
 * <b>非虚</b>成员函数，<b>没有</b>覆写 {@code forward_tensor}。所以在 C++
 * 侧只持有 {@code torch::nn::Module&} 时调用 {@code module.forward(x)} 会落到
 * 默认实现并抛出
 * {@code "Module::forward_tensor(input) is not implemented for ..."}。
 *
 * <p>解决方式：把 {@link ModuleForwardFunction} 回调传进 C++，回调内部在
 * Java 侧通过 {@link ModuleAsHelper#recoverTyped(Module)} 找回具体类型
 * （如 {@code SequentialImpl} / {@code LinearImpl}），再调用具体类型的
 * {@code forward}。由于 {@code torch::jit::tracer::trace} 使用线程局部
 * {@code TracingState}，Java 回调在同一线程内发出的 ATen 算子会被无缝
 * 记录进 trace 图。
 */
public final class ModuleForwardBridge {
    private ModuleForwardBridge() { }

    /**
     * 构造一个 forward 回调：把 {@code module} 交给 C++ 侧的
     * {@code std::function<at::Tensor(const torch::nn::Module&, const at::Tensor&)>}。
     *
     * <p>C++ 侧传回来的 {@code Module} 是「裸基类引用」，Java 侧需要用
     * {@link ModuleAsHelper#recoverTyped(Module)} 找回具体类型后再调用 forward。
     *
     * @param module 要导出（trace）的模块，用于建立类型注册表
     * @return 可直接传给 native 方法的回调
     */
    public static ModuleForwardFunction create(final Module module) {
        // 先注册，确保 C++ 回调里 recoverTyped 能找到具体类型。
        ModuleAsHelper.remember(module);

        // **在创建时就解析出具体类型**，不要等到回调里再解析。
        //
        // 原因：C++ 回调传回来的是「裸基类引用」，Java 侧包装成 Module，
        // 里面没有任何「它其实是 FeatureMapAdapter / SASRec 之类的自定义
        // 子类」的信息。此时若解析失败，就会调用裸 Module.forward()，
        // 落到 C++ 的 torch::nn::Module::forward_tensor shim，抛出
        // "Module::forward_tensor(input) is not implemented for XXX"。
        //
        // 创建时 module 就是原始 Java 对象（含自定义子类类型），
        // recoverTyped 能可靠地解析出正确的类型。
        final Module typed = ModuleAsHelper.recoverTyped(module);

        return new ModuleForwardFunction() {
            @Override
            public Tensor call(Module m, Tensor input) {
                Module target = typed;
                if (target == null || target.isNull()) {
                    // 兜底：运行时再试一次。
                    target = ModuleAsHelper.recoverTyped(m);
                }
                if (target == null || target.isNull()) {
                    target = m;
                }
                return target.forward(input);
            }
        };
    }
}
