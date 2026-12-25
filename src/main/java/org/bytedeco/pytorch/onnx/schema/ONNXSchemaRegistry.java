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
package org.bytedeco.pytorch.onnx.schema;
import org.bytedeco.pytorch.jit.*;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.FormalParameterVector;
import org.bytedeco.onnx.OpSchema;
import org.bytedeco.onnx.OpSchemaRegistry;
import org.bytedeco.onnx.OpSchemaVector;
import org.bytedeco.onnx.StringAttributeMap;

/**
 * ONNX 算子 Schema 的 Java 侧映射（直接绑定 javacpp {@code org.bytedeco:onnx}）。
 *
 * <h2>定位</h2>
 *
 * <p>本类是「ONNX 导入 / 导出 / 加载 / 推理」四条通路的<b>唯一</b>算子
 * schema 来源。它不做任何手抄，全部信息都从 JavaCPP 的 onnx preset 里读：
 * </p>
 * <ul>
 *   <li>{@code org.bytedeco.onnx.OpSchemaRegistry.get_all_schemas()} ——
 *       官方 ONNX C++ 编译出来的全量算子 schema（{@code ai.onnx} /
 *       {@code ai.onnx.ml} / {@code ai.onnx.preview.training}）。</li>
 *   <li>{@code org.bytedeco.onnx.OpSchemaRegistry.get_all_schemas_with_history()} ——
 *       含历史版本的全部形态（老 opset 模型的兼容性校验要用）。</li>
 *   <li>{@code OpSchema.Verify(NodeProto)} —— 官方自己的节点合法性判定，
 *       Java 侧直接调用即可，不需要自己重写校验规则。</li>
 * </ul>
 *
 * <p><b>与 C++ 侧的关系</b>：C++ 的 {@code onnx_aten_converter.h} /
 * {@code onnx_export_impl.h} / {@code onnx_import_impl.h}（含
 * {@code onnx_op_map.h}、{@code onnx_schema_fallback.h}、
 * {@code onnx_schema_generated.h}）<b>全部保留</b>，它们负责真正的
 * ATen 图构造；本类负责 Java 侧的 schema 映射、校验与查询，
 * 两者共享同一份官方 schema 语义，不会打架。</p>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
 * System.out.print(reg.summary());
 *
 * // 查某个算子在指定 opset 下的形态
 * ONNXOpSchema s = reg.lookup("GRU", 17, "ai.onnx");
 * System.out.println(s.getAttributes());     // 允许的属性名
 * System.out.println(s.getMinInputs());      // 最少输入个数
 *
 * // 校验一个 ONNX 模型（逐节点，用官方 Verify）
 * System.out.println(reg.validate("/tmp/model.onnx"));
 * }</pre>
 *
 * @see ONNXOpSchema
 * @see ONNXSchemaValidator
 * @see org.bytedeco.pytorch.serving.onnxruntime.ONNXSchemaRegistry
 */
public final class ONNXSchemaRegistry {

    /** ONNX 默认算子域。 */
    public static final String DOMAIN_ONNX = "ai.onnx";
    /** ONNX 机器学习域。 */
    public static final String DOMAIN_ONNX_ML = "ai.onnx.ml";
    /** ONNX 训练域（preview）。 */
    public static final String DOMAIN_ONNX_TRAINING = "ai.onnx.preview.training";
    /** ONNX Runtime contrib 域（MatMulNBits 等）。 */
    public static final String DOMAIN_COM_MICROSOFT = "com.microsoft";

    private static volatile ONNXSchemaRegistry instance;

    /** 域 -> 算子名 -> 最新形态 schema */
    private final Map<String, Map<String, ONNXOpSchema>> byDomain = new LinkedHashMap<>();

    /** (域, 算子名) -> 所有历史形态，按 since_version 升序 */
    private final Map<String, List<ONNXOpSchema>> byOpKey = new LinkedHashMap<>();

    private ONNXSchemaRegistry() {
        load();
    }

    /** 获取全局单例（首次调用会加载原生 schema）。 */
    public static ONNXSchemaRegistry getInstance() {
        if (instance == null) {
            synchronized (ONNXSchemaRegistry.class) {
                if (instance == null) {
                    instance = new ONNXSchemaRegistry();
                }
            }
        }
        return instance;
    }

    // -----------------------------------------------------------------
    // 加载原生 schema
    // -----------------------------------------------------------------

    /**
     * 触发各 opset 的静态注册块。
     *
     * <p>javacpp 的 onnx preset 把每个 opset 的算子注册放在
     * {@code OpSet_Onnx_verN} / {@code OpSet_OnnxML_verN} /
     * {@code OpSet_OnnxTraining_ver1} 类的静态初始化块里，必须显式加载
     * 这些类，{@code OpSchemaRegistry} 里才会有内容。</p>
     *
     * <p><b>★ 2026-11 改动</b>：改为走
     * {@link ONNXSchemaGlueClasses#loadAll()} —— 那里用<b>类字面量</b>
     * 列全了 preset 里全部 634 个「算子 x opset 版本」胶水类
     * （{@code GRU_Onnx_ver14} 这种），由 javac 在编译期逐个核对类是否存在，
     * 再统一触发初始化。原先这里是手写的 opset 版本号循环
     * （1..27 / 1..5），preset 升级时容易漏。</p>
     */
    private static void loadNativeSchemas() {
        // 全量胶水类（编译期清单，634 个形态）
        ONNXSchemaGlueClasses.loadAll();

        // 各 opset 的聚合注册类（OpSet_Onnx_verN 等）也一并触发，
        // 它们负责 opset 级别的元数据（版本号等）。
        for (int v = 1; v <= 27; v++) {
            loadOpSetClass("org.bytedeco.onnx.OpSet_Onnx_ver" + v);
        }
        // ai.onnx.ml 机器学习域：opset 1..5
        for (int v = 1; v <= 5; v++) {
            loadOpSetClass("org.bytedeco.onnx.OpSet_OnnxML_ver" + v);
        }
        // ai.onnx.preview.training 训练域
        loadOpSetClass("org.bytedeco.onnx.OpSet_OnnxTraining_ver1");
    }

    private static void loadOpSetClass(String className) {
        try {
            Class.forName(className);
        } catch (Throwable t) {
            // 某个 opset 的类不存在时忽略，不影响其它算子加载。
            System.err.println("[ONNX schema 注册表] 加载 " + className + " 失败: " + t);
        }
    }

    private void load() {
        loadNativeSchemas();

        OpSchemaVector latest = OpSchemaRegistry.get_all_schemas();
        if (latest == null) {
            System.err.println("[ONNX schema 注册表] 原生 schema 列表为空，"
                    + "请确认 onnx preset 的 native 库已加载");
            return;
        }
        for (long i = 0; i < latest.size(); i++) {
            OpSchema s = latest.get(i);
            if (s == null || s.isNull()) {
                continue;
            }
            ONNXOpSchema snap = snapshot(s);
            byDomain.computeIfAbsent(snap.getDomain(), k -> new LinkedHashMap<>())
                    .put(snap.getName(), snap);
            byOpKey.computeIfAbsent(opKey(snap.getDomain(), snap.getName()),
                    k -> new ArrayList<>()).add(snap);
        }

        // 历史版本：用于「老 opset 模型」的兼容性校验。
        OpSchemaVector hist = OpSchemaRegistry.get_all_schemas_with_history();
        if (hist != null) {
            for (long i = 0; i < hist.size(); i++) {
                OpSchema s = hist.get(i);
                if (s == null || s.isNull()) {
                    continue;
                }
                ONNXOpSchema snap = snapshot(s);
                List<ONNXOpSchema> list = byOpKey.computeIfAbsent(
                        opKey(snap.getDomain(), snap.getName()), k -> new ArrayList<>());
                boolean dup = false;
                for (ONNXOpSchema e : list) {
                    if (e.getSinceVersion() == snap.getSinceVersion()) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    list.add(snap);
                }
            }
        }
    }

    private static String opKey(String domain, String name) {
        return domain + "::" + name;
    }

    /** 把原生 OpSchema 拷成不可变的 Java 快照。 */
    static ONNXOpSchema snapshot(OpSchema s) {
        String name = s.Name().getString();
        // ONNX 标准域在 C++ 侧的 domain 字段是空串，统一成 "ai.onnx"。
        String domain = s.domain() != null && !s.domain().isNull()
                ? s.domain().getString() : "";
        if (domain.isEmpty() || domain.equals("ai.onnx")) {
            domain = DOMAIN_ONNX;
        }
        int since = s.SinceVersion();

        List<String> inputs = new ArrayList<>();
        FormalParameterVector ins = s.inputs();
        if (ins != null && !ins.isNull()) {
            for (long i = 0; i < ins.size(); i++) {
                OpSchema.FormalParameter p = ins.get(i);
                if (p != null && !p.isNull() && p.GetName() != null
                        && !p.GetName().isNull()) {
                    inputs.add(p.GetName().getString());
                }
            }
        }
        List<String> outputs = new ArrayList<>();
        FormalParameterVector outs = s.outputs();
        if (outs != null && !outs.isNull()) {
            for (long i = 0; i < outs.size(); i++) {
                OpSchema.FormalParameter p = outs.get(i);
                if (p != null && !p.isNull() && p.GetName() != null
                        && !p.GetName().isNull()) {
                    outputs.add(p.GetName().getString());
                }
            }
        }

        // 属性名集合（官方 schema 里定义的合法属性）。
        Set<String> attrs = new LinkedHashSet<>();
        StringAttributeMap am = s.attributes();
        if (am != null && !am.isNull()) {
            try {
                for (StringAttributeMap.Iterator it = am.begin();
                        it != null && !it.equals(am.end()); it = it.increment()) {
                    OpSchema.Attribute a = it.second();
                    if (a != null && !a.isNull() && a.name() != null
                            && !a.name().isNull()) {
                        attrs.add(a.name().getString());
                    }
                }
            } catch (Throwable t) {
                // 属性迭代失败不影响算子的基本查询。
                System.err.println("[ONNX schema 注册表] 读取 " + name
                        + " 的属性失败: " + t);
            }
        }

        return new ONNXOpSchema(name, domain, since, inputs, outputs,
                attrs, s.min_input(), s.max_input(), s.min_output(), s.max_output());
    }

    // -----------------------------------------------------------------
    // 查询接口
    // -----------------------------------------------------------------

    /**
     * 查某个算子在指定 opset 下的形态。
     *
     * <p>语义与 ONNX 官方 {@code OpSchemaRegistry::Schema(key, maxInclusiveVersion,
     * domain)} 一致：返回「since_version 不超过给定 opset 的最新形态」。</p>
     *
     * @param opType 算子名（如 "GRU"）
     * @param opset  目标 opset 版本
     * @param domain 算子域（{@code null} / 空串 = ai.onnx）
     * @return schema 快照；算子不存在时返回 {@code null}
     */
    public ONNXOpSchema lookup(String opType, int opset, String domain) {
        if (opType == null) {
            return null;
        }
        String dom = normalizeDomain(domain);
        List<ONNXOpSchema> versions = byOpKey.get(opKey(dom, opType));
        if (versions == null) {
            // 退回到「任意域同名」，标准域优先。
            ONNXOpSchema fallback = null;
            for (Map.Entry<String, Map<String, ONNXOpSchema>> e : byDomain.entrySet()) {
                ONNXOpSchema c = e.getValue().get(opType);
                if (c == null) {
                    continue;
                }
                if (fallback == null
                        || (DOMAIN_ONNX.equals(c.getDomain())
                            && !DOMAIN_ONNX.equals(fallback.getDomain()))) {
                    fallback = c;
                }
            }
            if (fallback == null) {
                return null;
            }
            return fallback;
        }
        ONNXOpSchema best = null;
        for (ONNXOpSchema s : versions) {
            if (s.getSinceVersion() <= opset
                    && (best == null
                        || s.getSinceVersion() > best.getSinceVersion())) {
                best = s;
            }
        }
        return best != null ? best : versions.get(versions.size() - 1);
    }

    /** 查算子（ai.onnx 域，任意 opset）。 */
    public ONNXOpSchema find(String opType) {
        return lookup(opType, Integer.MAX_VALUE, DOMAIN_ONNX);
    }

    /** 指定域下的全部算子（最新形态）。 */
    public List<ONNXOpSchema> listOperators(String domain) {
        Map<String, ONNXOpSchema> m = byDomain.get(normalizeDomain(domain));
        return m == null ? Collections.emptyList() : new ArrayList<>(m.values());
    }

    /** 全部域的算子。 */
    public List<ONNXOpSchema> listAllOperators() {
        List<ONNXOpSchema> all = new ArrayList<>();
        for (Map<String, ONNXOpSchema> m : byDomain.values()) {
            all.addAll(m.values());
        }
        return all;
    }

    /** 某个算子的全部历史形态（按 since 升序）。 */
    public List<ONNXOpSchema> listVersions(String opType, String domain) {
        List<ONNXOpSchema> l = byOpKey.get(opKey(normalizeDomain(domain), opType));
        if (l == null) {
            return Collections.emptyList();
        }
        List<ONNXOpSchema> copy = new ArrayList<>(l);
        copy.sort((a, b) -> Integer.compare(a.getSinceVersion(), b.getSinceVersion()));
        return copy;
    }

    /** 判断某个算子在指定 opset 下是否存在。 */
    public boolean supports(String opType, int opset, String domain) {
        ONNXOpSchema s = byDomain.get(normalizeDomain(domain)) == null
                ? null : byDomain.get(normalizeDomain(domain)).get(opType);
        if (s == null) {
            return false;
        }
        return s.getSinceVersion() <= opset;
    }

    /**
     * 原生 schema 已加载的版本号。
     *
     * <p><b>★ 语义澄清 ★</b>：ONNX 官方的
     * {@code OpSchemaRegistry::GetLoadedSchemaVersion()} 返回的是
     * <b>「schema 文件的版本号」</b>，而不是「ONNX 库版本」或
     * 「已加载算子的个数」。</p>
     *
     * <p>ONNX 把各 opset 的算子 schema <b>编译进库</b>（{@code OpSet_Onnx_verN}
     * 类的静态初始化块），并没有单独的 {@code .onnx.schema} 文件要加载，
     * 所以这个值<b>正常就是 0</b> —— 它<b>不代表加载失败</b>。</p>
     *
     * <p>判断「schema 有没有真的加载上」要看 {@link #getOperatorCount()}
     * （当前是 226 个算子）或者 {@link #getLoadedSchemaEntryCount()}
     * （含历史形态 639 条），而不是这个版本号。</p>
     *
     * @return schema 文件版本号；ONNX 内置 schema 恒为 0
     */
    public static int getLoadedSchemaVersion() {
        return OpSchemaRegistry.GetLoadedSchemaVersion();
    }

    /**
     * 已加载的算子数量（按「算子名」去重，含所有域）。
     *
     * <p>这是判断「schema 有没有真的加载上」的<b>正确</b>指标 ——
     * 比 {@link #getLoadedSchemaVersion()} 可靠得多（后者对 ONNX 内置
     * schema 恒为 0）。</p>
     */
    public int getOperatorCount() {
        return byOpKey.size();
    }

    /**
     * 已加载的 schema 条目总数（<b>含历史形态</b>）。
     *
     * <p>同一个算子的每个历史 opset 形态各算一条，所以这个数远大于
     * {@link #getOperatorCount()}（当前 226 vs 639）。</p>
     */
    public int getLoadedSchemaEntryCount() {
        int n = 0;
        for (List<ONNXOpSchema> l : byOpKey.values()) {
            n += l.size();
        }
        return n;
    }

    /** 覆盖度摘要（中文日志）。 */
    public String summary() {
        StringBuilder sb = new StringBuilder();
        sb.append("\n================ ONNX 算子 Schema 注册表（Java 映射） ================\n");
        sb.append("数据来源     : org.bytedeco:onnx (javacpp preset, 官方 ONNX C++ schema)\n");
        sb.append("schema 版本号: ").append(getLoadedSchemaVersion())
          .append("  (ONNX 内置 schema 恒为 0，非加载失败标志)\n");
        sb.append("最新算子总数 : ").append(getOperatorCount()).append('\n');
        for (Map.Entry<String, Map<String, ONNXOpSchema>> e : byDomain.entrySet()) {
            sb.append("  域 ").append(e.getKey())
              .append(" : ").append(e.getValue().size()).append(" 个算子\n");
        }
        sb.append("含历史形态条目总数 : ").append(getLoadedSchemaEntryCount()).append('\n');
        sb.append("================================================================\n");
        return sb.toString();
    }

    static String normalizeDomain(String domain) {
        if (domain == null || domain.isEmpty() || domain.equals("ai.onnx")) {
            return DOMAIN_ONNX;
        }
        return domain;
    }
}
