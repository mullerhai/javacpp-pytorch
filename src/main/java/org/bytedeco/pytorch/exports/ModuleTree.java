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
package org.bytedeco.pytorch.exports;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.StringTensorDictItemVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.pt.NativePT;
import org.bytedeco.pytorch.data.pt.PT;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItemVector;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 把 live 的 eager {@link Module} 树抽取成 {@link NativePT.NativeModel} 结构。
 *
 * <p><b>纯 Java</b>：只调用 libtorch 的 C++ API（经 JavaCPP 胶水层）读参数 /
 * buffer / 子模块，不依赖 Python。</p>
 *
 * <p>产出的 {@link NativePT.NativeModel} 可以直接喂给
 * {@link NativePT#save(NativePT.NativeModel, java.io.File)}，
 * 写出 Python 侧 {@code torch.save(model)} 风格的原生 pickle {@code .pt}，
 * Python 端 {@code torch.load(path)} 之后能拿到完整的 nn.Module 结构。</p>
 */
public final class ModuleTree {

    private ModuleTree() { }

    /**
     * 把 eager 模块抽取成原生 pickle 的模型结构。
     *
     * @param module eager 模块
     * @return 模型结构
     */
    public static NativePT.NativeModel toNativeModel(Module module) {
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        NativePT.NativeModel model = new NativePT.NativeModel();
        model.root = buildNode(module);
        model.pickleProtocol = 2;
        model.byteOrder = "little";
        model.storages = new LinkedHashMap<>();
        return model;
    }

    /**
     * 递归构建一个模块节点。
     *
     * @param module 当前模块
     * @return 模块节点
     */
    private static NativePT.ModelNode buildNode(Module module) {
        NativePT.ModelNode node = new NativePT.ModelNode();
        node.className = pythonClassName(module);

        // ---- 参数（只取本层，不递归）----
        for (Map.Entry<String, Tensor> e : localParameters(module).entrySet()) {
            PT.TensorData td = toTensorData(e.getKey(), e.getValue());
            if (td != null) node.parameters.put(e.getKey(), td);
        }

        // ---- buffer（只取本层，不递归）----
        for (Map.Entry<String, Tensor> e : localBuffers(module).entrySet()) {
            PT.TensorData td = toTensorData(e.getKey(), e.getValue());
            if (td != null) node.buffers.put(e.getKey(), td);
        }

        // ---- 子模块 ----
        StringSharedModuleDict children = module.named_children();
        if (children != null && !children.isNull()) {
            StringSharedModuleDictItemVector.Iterator it = children.begin();
            StringSharedModuleDictItemVector.Iterator end = children.end();
            while (it != null && !it.equals(end)) {
                StringSharedModuleDictItem item = it.get();
                if (item != null && !item.isNull()) {
                    String name = item.key() != null ? item.key().getString() : null;
                    Module child = item.value();
                    if (name != null && child != null && !child.isNull()) {
                        node.modules.put(name, buildNode(child));
                    }
                }
                it = it.increment();
            }
        }

        return node;
    }

    /**
     * 读取本层（不递归）的参数。
     *
     * @param module 模块
     * @return 参数名 -> 张量
     */
    private static Map<String, Tensor> localParameters(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        // parameters(false) 只返回本层
        StringTensorDict dict = module.named_parameters(false);
        collect(dict, out);
        return out;
    }

    /**
     * 读取本层（不递归）的 buffer。
     *
     * @param module 模块
     * @return buffer 名 -> 张量
     */
    private static Map<String, Tensor> localBuffers(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        StringTensorDict dict = module.named_buffers(false);
        collect(dict, out);
        return out;
    }

    /**
     * 把 {@link StringTensorDict} 拷进普通 Map。
     *
     * @param dict 字典
     * @param out  输出
     */
    private static void collect(StringTensorDict dict, Map<String, Tensor> out) {
        if (dict == null || dict.isNull()) return;
        try {
            StringTensorDictItemVector.Iterator it = dict.begin();
            StringTensorDictItemVector.Iterator end = dict.end();
            while (it != null && !it.equals(end)) {
                StringTensorDictItem item = it.get();
                if (item != null && !item.isNull()) {
                    String k = item.key() != null ? item.key().getString() : null;
                    Tensor v = item.value();
                    if (k != null && v != null && !v.isNull()) out.put(k, v);
                }
                it = it.increment();
            }
        } catch (Throwable ignored) {
            // 某些模块可能没有参数
        }
    }

    /**
     * 把 native 张量转成可写出的 {@link PT.TensorData}。
     *
     * @param name 参数名
     * @param t    张量
     * @return 张量数据（失败返回 null）
     */
    private static PT.TensorData toTensorData(String name, Tensor t) {
        return org.bytedeco.pytorch.loader.ModelLoader.toTensorData(name, t);
    }

    /**
     * 推断模块对应的 Python 类名。
     *
     * <p>优先用 C++ 侧的 {@code type()} 信息；拿不到时退回到
     * {@code torch.nn.Module} 这个基类名。</p>
     *
     * @param module 模块
     * @return Python 类名（点号分隔）
     */
    private static String pythonClassName(Module module) {
        // 用 ModuleAsHelper 的类型判别（asLinear / asConv2d / ... 反射探测）
        try {
            Object[] found = ModuleAsHelper.findUnderlyingType(module);
            if (found != null && found.length > 1 && found[1] instanceof Class) {
                String n = ((Class<?>) found[1]).getSimpleName();
                if (n != null && !n.isEmpty() && !n.equals("Module")) {
                    return "torch.nn.modules." + stripImpl(n);
                }
            }
        } catch (Throwable ignored) {
        }
        return "torch.nn.Module";
    }

    /** 把 Java 侧的 {@code XxxImpl} 去掉 {@code Impl} 后缀。 */
    private static String stripImpl(String name) {
        return name.endsWith("Impl") ? name.substring(0, name.length() - 4) : name;
    }
}
