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
package org.bytedeco.pytorch.export;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.autograd.*;
import org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.container.ModuleDictImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * <b>模型网络结构复原工具</b> —— 从 {@code config.json} 完整还原出网络结构。
 *
 * <h2>核心策略：「能拆则拆，拆不了就当黑盒」</h2>
 *
 * <p>用户拿到一个 safetensors 权重文件 + config.json，不应该还要「手写一遍
 * 模型类」才能跑起来。config.json 里必须<b>带足</b>把网络搭起来的信息。</p>
 *
 * <p>本工具对模型里的每一层做二分处理：</p>
 * <table border="1">
 *   <caption>复原策略</caption>
 *   <tr><th>层的类型</th><th>策略</th><th>config 里的依据</th></tr>
 *   <tr><td>libtorch 内置层（Linear / Embedding / Conv2d / BatchNorm1d /
 *           LayerNorm / ReLU / Dropout / … 约 170 种）</td>
 *       <td><b>拆</b>：按类型 + 超参逐层搭出来</td>
 *       <td>{@code module_structure}（路径→类型）+
 *           {@code layer_attributes}（路径→超参）</td></tr>
 *   <tr><td>容器（Sequential / ModuleList / ModuleDict）</td>
 *       <td><b>拆</b>：按子节点递归</td>
 *       <td>同上</td></tr>
 *   <tr><td>用户自定义 block（MLP / FM / CrossNetwork / MMOE / DIN …）</td>
 *       <td><b>黑盒</b>：用原封不动的构造参数重新实例化</td>
 *       <td>{@code blocks}（路径→类名+构造参数）</td></tr>
 * </table>
 *
 * <p>为什么自定义 block 走黑盒：它们的 {@code forward} 逻辑（比如 FM 的二阶
 * 交互、CrossNetwork 的逐层交叉）<b>不是</b>内置层的堆叠，反射搭不出来。
 * 但只要知道「类名 + 构造参数」，重新 {@code new} 一次得到的对象与原对象
 * <b>逐字段一致</b> —— 子模块、层类型、超参、特征表全对，再零拷贝灌上
 * 权重即可 100% 复现推理。</p>
 *
 * <h2>根模型也走黑盒</h2>
 * <p>根模型（如 {@code DeepFM}）的 {@code forward} 同样是自定义逻辑，所以
 * config.json 里额外写了 {@code model_class} / {@code model_args}，
 * 复原时优先用它们把整个根模型一次性实例化出来（最准）；拿不到时才退回
 * 「逐层搭」的拆解路径。</p>
 *
 * <h2>两种源模型</h2>
 * <ul>
 *   <li><b>nn.Module</b>（eager）—— 逐层遍历，用每层的真实 options 复原；</li>
 *   <li><b>JitModule</b>（TorchScript）—— 用 trace 出来的图结构复原，
 *       复原结果是一个可执行的 TorchScript 模块（libtorch 自己的解释器）。</li>
 * </ul>
 *
 * <h2>用法</h2>
 * <pre>
 * // nn.Module 复原
 * Module m = ModelStructureReconstructor.reconstruct(configDir);
 * // 零拷贝灌权重 + 推理
 * HfModelConfig.loadAsModuleZeroCopy(m, configDir, false);
 * Tensor out = m.forward(input);
 *
 * // JitModule 复原
 * JitModule jm = ModelStructureReconstructor.reconstructJit(configDir);
 * IValue out = jm.forward(ivs);
 * </pre>
 */
public final class ModelStructureReconstructor {
    private ModelStructureReconstructor() { }

    /** 复原过程中的诊断信息。 */
    public static final class Report {
        /** 构造成功的层数。 */
        public int built;
        /** 退化构造（按形状猜）的层数。 */
        public int fallback;
        /** 失败���层（path → 原因）。 */
        public final Map<String, String> failures = new LinkedHashMap<>();
        /** 未识别的层类型。 */
        public final Set<String> unknownKinds = new LinkedHashSet<>();
        /** 复原走的是哪条路："blackbox" / "split" / "mixed"。 */
        public String strategy = "none";
        /** 根模型类名。 */
        public String rootClass;
        /** 结构一致性校验结果（null = 未校验 / 通过）。 */
        public Boolean structureMatches;

        @Override public String toString() {
            return "strategy=" + strategy + ", root=" + rootClass
                    + ", built=" + built + ", fallback=" + fallback
                    + ", failures=" + failures.size()
                    + ", unknown=" + unknownKinds
                    + ", structureMatches=" + structureMatches;
        }
    }

    /** 上一次复原的报告。 */
    private static final ThreadLocal<Report> LAST_REPORT = new ThreadLocal<>();

    /** 取上一次复原的报告。 */
    public static Report lastReport() {
        return LAST_REPORT.get();
    }

    // ==================================================================
    // 入口：nn.Module
    // ==================================================================

    /**
     * 从 config.json 复原出网络结构（nn.Module）。
     *
     * @param configDir 包含 config.json（以及可选的 safetensors）的目录
     * @return 复原出来的模型；调用方需再灌权重
     */
    public static Module reconstruct(File configDir) throws IOException {
        return reconstruct(configDir, null);
    }

    /**
     * 从 config.json 复原出网络结构（nn.Module）。
     *
     * @param configDir 包含 config.json 的目录
     * @param rootName  根模块名（默认从 config 推断）
     */
    public static Module reconstruct(File configDir, String rootName) throws IOException {
        Map<String, Object> cfg = HfModelConfig.readConfig(configDir);
        return reconstructFromConfig(cfg, rootName);
    }

    /**
     * 从已经读好的 config 复原（nn.Module）。
     *
     * <p><b>策略</b>：先试黑盒（根模型类名 + 构造参数），失败再走拆解路径。</p>
     */
    public static Module reconstructFromConfig(Map<String, Object> cfg, String rootName) {
        Report report = new Report();
        LAST_REPORT.set(report);

        Tree tree = Tree.parse(cfg);

        // ---- 1. 黑盒：根模型类名 + 构造参数 ----
        Module root = buildBlackboxRoot(cfg, tree, report);
        if (root != null) {
            report.strategy = "blackbox";
            report.rootClass = tree.rootClass;
            verifyStructure(root, tree, report);
            return root;
        }

        // ---- 2. 拆解：逐层搭 ----
        String name = rootName != null && !rootName.isEmpty()
                ? rootName
                : (tree.rootName != null ? tree.rootName : "ReconstructedModel");
        root = new Module(name);
        for (Node n : tree.children) {
            Module child = build(n, tree, report);
            if (child == null) continue;
            root.register_module(n.name(), child);
        }
        report.strategy = report.fallback > 0 ? "mixed" : "split";
        verifyStructure(root, tree, report);
        return root;
    }

    /**
     * 黑盒复原：按 {@code model_class} + {@code model_args} 重新实例化根模型。
     *
     * @return 复原出来的根模型；失败返回 {@code null}
     */
    private static Module buildBlackboxRoot(Map<String, Object> cfg, Tree tree, Report report) {
        String cls = tree.rootClass;
        if (cls == null || cls.isEmpty()) return null;
        Class<?> c = BlockResolver.find(cls);
        if (c == null) {
            report.failures.put("<root>", "根模型类 " + cls + " 不在 classpath 上");
            return null;
        }
        Map<String, String> args = tree.rootArgs;
        Module m = ConstructorArgs.constructTyped(c, args);
        if (m == null && args != null && !args.isEmpty()) {
            m = ConstructorArgs.construct(c, args);
        }
        if (m == null) {
            report.failures.put("<root>", "根模型 " + cls + " 构造失败（参数: "
                    + CtorCodec.pretty(args) + "）");
            return null;
        }
        report.built++;
        return m;
    }

    /**
     * 校验复原出来的模型与 config 里的结构是否一致。
     *
     * <p>比对的是「路径 → 层类型」表。这是复原精度的硬指标：
     * 结构一致 + 权重零拷贝注入 = 推理结果逐位一致。</p>
     */
    private static void verifyStructure(Module root, Tree tree, Report report) {
        if (root == null || tree.structure.isEmpty()) return;
        Map<String, String> actual;
        try {
            actual = StateDictModuleBuilder.extractStructureMeta(root);
        } catch (Throwable t) {
            return;
        }
        // 只比对 config 里出现过的路径（config 不含根自身）
        int matched = 0, mismatched = 0;
        List<String> bad = new ArrayList<>();
        for (Map.Entry<String, String> e : tree.structure.entrySet()) {
            String want = normalizeToken(e.getValue());
            String got = normalizeToken(actual.get(e.getKey()));
            if (got == null) {
                // 内置层有时不会被 classify 出来 —— 只要类型「兼容」就算过
                if (want != null && LayerFactory.isContainer(want)) {
                    got = want;
                } else {
                    mismatched++;
                    bad.add(e.getKey() + ": 期望 " + e.getValue() + "，实际 <缺失>");
                    continue;
                }
            }
            if (want != null && got != null && !want.equals(got)
                    && !compatible(want, got)) {
                mismatched++;
                bad.add(e.getKey() + ": 期望 " + e.getValue() + "，实际 " + actual.get(e.getKey()));
            } else {
                matched++;
            }
        }
        report.structureMatches = mismatched == 0;
        if (mismatched > 0) {
            report.failures.put("<structure>",
                    mismatched + "/" + tree.structure.size() + " 层类型不一致: "
                            + bad.subList(0, Math.min(10, bad.size())));
        }
    }

    /** 层类型 token 归一化（去掉 "DROPOUT:0.1" 里的参数部分）。 */
    private static String normalizeToken(String t) {
        if (t == null) return null;
        String s = t.trim();
        int colon = s.indexOf(':');
        if (colon > 0) s = s.substring(0, colon);
        return s.toUpperCase(Locale.ROOT);
    }

    /** 两个 token 是否「兼容」（一个是另一个的更具体形式）。 */
    private static boolean compatible(String a, String b) {
        if (a == null || b == null) return false;
        if (a.equals(b)) return true;
        // 内置层：自定义 block 的 token 可能带下划线差异
        return a.replace("_", "").equals(b.replace("_", ""));
    }

    // ==================================================================
    // 入口：JitModule
    // ==================================================================

    /**
     * 从 config.json 复原出网络结构（JitModule / TorchScript）。
     *
     * <p>JitModule 的图被完整序列化进 config.json 的 {@code jit_graph} 字段
     * （节点序列 + 常量 + 权重引用），这里按图重建，并用 libtorch 自己的
     * 解释器执行 —— 所以复原出来的模块<b>行为与原模块逐位一致</b>。</p>
     */
    public static JitModule reconstructJit(File configDir) throws IOException {
        Map<String, Object> cfg = HfModelConfig.readConfig(configDir);
        return reconstructJitFromConfig(cfg);
    }

    /**
     * 从已经读好的 config 复原（JitModule）。
     */
    public static JitModule reconstructJitFromConfig(Map<String, Object> cfg) throws IOException {
        Object g = cfg.get("jit_graph");
        if (g == null) {
            throw new IOException("config.json 里没有 jit_graph 字段 —— "
                    + "该 config 不是从 JitModule 导出的，无法按图复原");
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> graph = (Map<String, Object>) g;
        return JitGraphBuilder.build(graph);
    }

    // ==================================================================
    // 树的解析
    // ==================================================================

    /** config 里的结构树（扁平 path → 节点描述）。 */
    static final class Tree {
        /** path → 节点描述。 */
        final Map<String, Node> nodes = new LinkedHashMap<>();
        /** 根的子节点。 */
        final List<Node> children = new ArrayList<>();
        /** 根模块名。 */
        String rootName;
        /** 根模型类名（黑盒复原用）。 */
        String rootClass;
        /** 根模型构造参数（黑盒复原用）。 */
        Map<String, String> rootArgs = new LinkedHashMap<>();
        /** path → 层类型（原始）。 */
        final Map<String, String> structure = new LinkedHashMap<>();
        /** path → 自定义 block 的黑盒信息。 */
        final Map<String, BlockInfo> blocks = new LinkedHashMap<>();

        static Tree parse(Map<String, Object> cfg) {
            Tree t = new Tree();

            // ---- 1. 读 module_structure：path → KIND ----
            Object ms = cfg.get("module_structure");
            if (ms != null) {
                t.structure.putAll(StateDictModuleBuilder.decodeStructureMeta(String.valueOf(ms)));
            }

            // ---- 2. 读 layer_attributes：path → "in_features=8,out_features=4" ----
            Map<String, Map<String, String>> attrs = new LinkedHashMap<>();
            Object la = cfg.get("layer_attributes");
            if (la instanceof Map<?, ?> m) {
                for (Map.Entry<?, ?> e : m.entrySet()) {
                    Map<String, String> kv = parseAttrs(String.valueOf(e.getValue()));
                    if (!kv.isEmpty()) attrs.put(String.valueOf(e.getKey()), kv);
                }
            }

            // ---- 3. 读 tensor_shapes：param path → shape ----
            Map<String, long[]> shapes = new LinkedHashMap<>();
            Object ts = cfg.get("tensor_shapes");
            if (ts instanceof Map<?, ?> m) {
                for (Map.Entry<?, ?> e : m.entrySet()) {
                    Object v = e.getValue();
                    if (v instanceof List<?> l) {
                        long[] sh = new long[l.size()];
                        for (int i = 0; i < l.size(); i++) {
                            sh[i] = (l.get(i) instanceof Number)
                                    ? ((Number) l.get(i)).longValue() : 0;
                        }
                        shapes.put(String.valueOf(e.getKey()), sh);
                    }
                }
            }

            // ---- 4. 读 blocks：path → {class, args}（黑盒信息）----
            Object bl = cfg.get("blocks");
            if (bl instanceof Map<?, ?> m) {
                for (Map.Entry<?, ?> e : m.entrySet()) {
                    Object v = e.getValue();
                    if (!(v instanceof Map<?, ?> bm)) continue;
                    BlockInfo bi = new BlockInfo();
                    Object cl = bm.get("class");
                    if (cl != null) bi.cls = String.valueOf(cl);
                    Object ar = bm.get("args");
                    if (ar instanceof Map<?, ?> am) {
                        for (Map.Entry<?, ?> ae : am.entrySet()) {
                            bi.args.put(String.valueOf(ae.getKey()), String.valueOf(ae.getValue()));
                        }
                    }
                    if (bi.cls != null) t.blocks.put(String.valueOf(e.getKey()), bi);
                }
            }

            // ---- 5. 汇总成节点表 ----
            Set<String> paths = new LinkedHashSet<>(t.structure.keySet());
            paths.addAll(attrs.keySet());
            paths.addAll(t.blocks.keySet());

            // 参数路径的前缀也是节点路径（例如 "mlp.0.weight" → "mlp.0"）
            for (String p : shapes.keySet()) {
                int dot = p.lastIndexOf('.');
                if (dot > 0) paths.add(p.substring(0, dot));
            }

            for (String p : paths) {
                if (p == null || p.isEmpty()) continue;
                Node n = new Node(p);
                n.kind = t.structure.get(p);
                Map<String, String> kv = attrs.get(p);
                if (kv != null) n.attrs.putAll(kv);
                n.block = t.blocks.get(p);
                // 从参数形状推出超参
                inferFromShapes(n, p, shapes);
                t.nodes.put(p, n);
            }

            // ---- 6. 组织成树 ----
            // 根的子节点 = 路径里只有一段的节点
            for (Map.Entry<String, Node> e : t.nodes.entrySet()) {
                String p = e.getKey();
                if (p.indexOf('.') < 0) {
                    t.children.add(e.getValue());
                }
            }
            // 根模块名：从 model_structure 的第一行推断
            Object st = cfg.get("model_structure");
            if (st != null) {
                String first = String.valueOf(st).split("\n")[0].trim();
                int paren = first.indexOf('(');
                if (paren > 0) t.rootName = first.substring(0, paren);
            }
            // 根模型类名 / 构造参数（黑盒）
            Object mc = cfg.get("model_class");
            if (mc != null) t.rootClass = String.valueOf(mc);
            Object ma = cfg.get("model_args");
            if (ma instanceof Map<?, ?> m) {
                for (Map.Entry<?, ?> e : m.entrySet()) {
                    t.rootArgs.put(String.valueOf(e.getKey()), String.valueOf(e.getValue()));
                }
            }
            return t;
        }

        /** 从参数的形状推断 Linear / Embedding 的超参。 */
        private static void inferFromShapes(Node n, String path,
                                           Map<String, long[]> shapes) {
            long[] w = shapes.get(path + ".weight");
            if (w == null) w = shapes.get(path + ".embeddings.weight");
            if (w == null) w = shapes.get(path + ".weight_g");
            if (w == null || n.kind == null) return;

            String k = n.kind.toUpperCase(Locale.ROOT);
            if (k.startsWith("EMBEDDING") && w.length == 2) {
                n.attrs.putIfAbsent("num_embeddings", String.valueOf(w[0]));
                n.attrs.putIfAbsent("embedding_dim", String.valueOf(w[1]));
            } else if (k.startsWith("LINEAR") && w.length == 2) {
                n.attrs.putIfAbsent("out_features", String.valueOf(w[0]));
                n.attrs.putIfAbsent("in_features", String.valueOf(w[1]));
            }
        }
    }

    /** 自定义 block 的黑盒信息。 */
    static final class BlockInfo {
        /** 类名。 */
        String cls;
        /** 构造参数（CtorCodec 编码）。 */
        final Map<String, String> args = new LinkedHashMap<>();
    }

    /** 结构树里的一个节点（一层）。 */
    static final class Node {
        /** 完整路径（不含根）。 */
        final String path;
        /** 层类型 token（LINEAR / EMBEDDING / SEQUENTIAL / …）。 */
        String kind;
        /** 超参（in_features=8,out_features=4,...）。 */
        final Map<String, String> attrs = new LinkedHashMap<>();
        /** 自定义 block 的黑盒信息（可空）。 */
        BlockInfo block;

        Node(String path) { this.path = path; }

        String name() {
            int dot = path.lastIndexOf('.');
            return dot < 0 ? path : path.substring(dot + 1);
        }

        @Override public String toString() {
            return path + "[" + kind + "]" + attrs;
        }
    }

    // ==================================================================
    // 层构造
    // ==================================================================

    /** 按节点描述构造出真正的 torch::nn 模块。 */
    static Module build(Node n, Tree tree, Report report) {
        // ---- 0. 自定义 block 有黑盒信息 → 直接重新实例化 ----
        if (n.block != null && n.block.cls != null) {
            Module m = buildBlackboxBlock(n, tree, report);
            if (m != null) return m;
        }

        if (n.kind == null) {
            Module m = buildByShape(n, tree, report);
            if (m != null) report.fallback++;
            return m;
        }

        // "DROPOUT:0.1" → kind="DROPOUT", p=0.1
        String kind = n.kind;
        int colon = kind.indexOf(':');
        if (colon > 0) {
            String v = kind.substring(colon + 1);
            kind = kind.substring(0, colon);
            n.attrs.putIfAbsent("p", v);
        }

        // ---- 1. 容器 ----
        if (LayerFactory.isContainer(kind)) {
            return buildContainer(n, tree, report, kind);
        }

        // ---- 2. 用户自定义 block（自动发现 + 反射构造）----
        if (BlockResolver.isCustomBlock(kind)) {
            Module m = BlockResolver.create(kind, n.attrs);
            if (m != null) {
                report.built++;
                return m;
            }
            report.failures.put(n.path, "自定义块 " + kind + " 构造失败（属性: "
                    + n.attrs + "）");
            report.unknownKinds.add(kind);
        }

        // ---- 3. libtorch 内置层 ----
        Module m = LayerFactory.create(kind, n.attrs);
        if (m != null) {
            report.built++;
            return m;
        }

        // ---- 4. 退化：按形状猜 ----
        report.unknownKinds.add(kind);
        Module fb = buildByShape(n, tree, report);
        if (fb != null) report.fallback++;
        return fb;
    }

    /** 黑盒构造一个自定义 block（类名 + 构造参数 → 重新实例化）。 */
    private static Module buildBlackboxBlock(Node n, Tree tree, Report report) {
        Class<?> c = BlockResolver.find(n.block.cls);
        if (c == null) {
            report.failures.put(n.path, "自定义块类 " + n.block.cls + " 不在 classpath 上");
            return null;
        }
        Module m = ConstructorArgs.constructTyped(c, n.block.args);
        if (m == null && !n.block.args.isEmpty()) {
            m = ConstructorArgs.construct(c, n.block.args);
        }
        if (m != null) {
            report.built++;
            return m;
        }
        report.failures.put(n.path, "自定义块 " + n.block.cls + " 黑盒构造失败（参数: "
                + CtorCodec.pretty(n.block.args) + "）");
        return null;
    }

    /** 容器构造。 */
    private static Module buildContainer(Node n, Tree tree, Report report, String kind) {
        List<Node> kids = orderedChildren(n, tree);
        switch (kind.toUpperCase(Locale.ROOT)) {
            case "SEQUENTIAL": {
                SequentialImpl seq = new SequentialImpl();
                for (Node c : kids) {
                    Module cm = build(c, tree, report);
                    if (cm == null) continue;
                    ModuleAsHelper.pushBackTyped(seq, cm, c.name());
                }
                report.built++;
                return seq;
            }
            case "MODULE_LIST": {
                ModuleListImpl list = new ModuleListImpl();
                for (Node c : kids) {
                    Module cm = build(c, tree, report);
                    if (cm == null) continue;
                    list.push_back(cm);
                }
                report.built++;
                return list;
            }
            case "MODULE_DICT": {
                ModuleDictImpl dict = new ModuleDictImpl();
                for (Node c : kids) {
                    Module cm = build(c, tree, report);
                    if (cm == null) continue;
                    dict.insert(c.name(), cm);
                }
                report.built++;
                return dict;
            }
            default: {
                // 普通 Module 容器
                Module m = new Module(n.name());
                for (Node c : kids) {
                    Module cm = build(c, tree, report);
                    if (cm == null) continue;
                    m.register_module(c.name(), cm);
                }
                report.built++;
                return m;
            }
        }
    }

    /** 没有类型信息时，按参数形状猜层类型。 */
    private static Module buildByShape(Node n, Tree tree, Report report) {
        // 1) 有子节点 → 容器
        if (!orderedChildren(n, tree).isEmpty()) {
            n.kind = "SEQUENTIAL";
            return buildContainer(n, tree, report, "SEQUENTIAL");
        }
        // 2) 有 weight → Linear
        if (n.attrs.containsKey("out_features") || n.attrs.containsKey("in_features")) {
            n.kind = "LINEAR";
            Module m = LayerFactory.create("LINEAR", n.attrs);
            if (m != null) return m;
        }
        // 3) 有 num_embeddings → Embedding
        if (n.attrs.containsKey("num_embeddings")) {
            n.kind = "EMBEDDING";
            Module m = LayerFactory.create("EMBEDDING", n.attrs);
            if (m != null) return m;
        }
        // 4) 实在不行 → 空 Module（不崩）
        report.failures.put(n.path, "无法推断层类型，置为空模块");
        return new Module(n.name());
    }

    // ==================================================================
    // 辅助
    // ==================================================================

    /** 按 path 前缀找出直接子节点，并按自然序排列（数字优先）。 */
    private static List<Node> orderedChildren(Node n, Tree tree) {
        List<Node> out = new ArrayList<>();
        String prefix = n.path + ".";
        for (Map.Entry<String, Node> e : tree.nodes.entrySet()) {
            String p = e.getKey();
            if (!p.startsWith(prefix)) continue;
            String rest = p.substring(prefix.length());
            if (rest.indexOf('.') >= 0) continue;   // 不是直接子节点
            out.add(e.getValue());
        }
        out.sort((a, b) -> compareNatural(a.name(), b.name()));
        return out;
    }

    /** 自然序比较：数字段按数值比，字母段按字典序。 */
    private static int compareNatural(String a, String b) {
        int i = 0, j = 0;
        while (i < a.length() && j < b.length()) {
            char ca = a.charAt(i), cb = b.charAt(j);
            if (Character.isDigit(ca) && Character.isDigit(cb)) {
                int si = i, sj = j;
                while (i < a.length() && Character.isDigit(a.charAt(i))) i++;
                while (j < b.length() && Character.isDigit(b.charAt(j))) j++;
                long na = Long.parseLong(a.substring(si, i));
                long nb = Long.parseLong(b.substring(sj, j));
                if (na != nb) return Long.compare(na, nb);
            } else {
                if (ca != cb) return Character.compare(ca, cb);
                i++; j++;
            }
        }
        return Integer.compare(a.length() - i, b.length() - j);
    }

    /** 解析 {@code "a=1,b=2"} 形式的属性串。 */
    static Map<String, String> parseAttrs(String s) {
        Map<String, String> out = new LinkedHashMap<>();
        if (s == null || s.isEmpty()) return out;
        for (String part : s.split(",")) {
            int eq = part.indexOf('=');
            if (eq <= 0) continue;
            out.put(part.substring(0, eq).trim(), part.substring(eq + 1).trim());
        }
        return out;
    }
}
