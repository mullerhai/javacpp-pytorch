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
package org.bytedeco.pytorch.plot.vista;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

import org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder;
import org.bytedeco.pytorch.data.serialize.StructureSpec;
import org.bytedeco.pytorch.utils.json.Json;

/**
 * <b>从 {@code config.json} 直接构建可视化图</b> —— 不需要权重、不需要跑推理，
 * 光看配置就能知道「这个模型长什么样」。
 *
 * <h2>支持两类 config.json</h2>
 * <table border="1">
 *   <caption>支持的配置格式</caption>
 *   <tr><th>格式</th><th>识别标志</th><th>结构来源</th></tr>
 *   <tr><td><b>jnitorch 导出格式</b></td>
 *       <td>{@code module_structure} + {@code layer_attributes} + {@code blocks}</td>
 *       <td><b>精确</b>：逐层的真实路径 / 类型 / 超参 / 构造参数</td></tr>
 *   <tr><td><b>HuggingFace 标准格式</b></td>
 *       <td>{@code architectures} + {@code model_type} + {@code hidden_size} 等</td>
 *       <td><b>推导</b>：按 decoder-only 家族的标准布局合成</td></tr>
 * </table>
 *
 * <h2>「能拆则拆，拆不了就当黑盒」</h2>
 * <p>对 jnitorch 导出格式：</p>
 * <ul>
 *   <li><b>拆得开的</b>（libtorch 内置层 / 容器）：{@code module_structure} 里
 *       逐层给出「路径 → 层类型」，{@code layer_attributes} 给出超参 ——
 *       每一层都单独画成一个节点；</li>
 *   <li><b>拆不开的</b>（用户自定义 block）：{@code blocks} 里记了
 *       <b>类名 + 构造参数</b>，节点上标成「黑盒 block」，参数一并展示；
 *       这与 {@code ModelStructureReconstructor} 的复原策略完全一致。</li>
 * </ul>
 *
 * <pre>{@code
 * // 1) 目录里的 config.json（旁边可有可无 safetensors）
 * TraceGraph g = Vista.traceConfig(new File("models/Qwen3-0.6B"));
 * // 2) 单个 config.json 文件
 * TraceGraph g2 = Vista.traceConfig(new File("model/config.json"));
 * // 3) 已经读好的 Map
 * TraceGraph g3 = Vista.traceConfig(HfModelConfig.readConfig(dir));
 * }</pre>
 */
public final class ConfigGraphBuilder {
    private ConfigGraphBuilder() { }

    // ==================================================================
    // 入口
    // ==================================================================

    /**
     * 从一个 {@code config.json} 文件或包含它的目录构建图。
     *
     * @param file {@code config.json} 本身，或包含它的目录
     */
    public static TraceGraph fromFile(File file) throws IOException {
        return fromConfig(readConfigMap(file));
    }

    /** 从一个 {@code config.json} 文件或包含它的目录构建图。 */
    public static TraceGraph fromFile(Path path) throws IOException {
        return fromFile(path.toFile());
    }

    /**
     * 从已经读好的 config 内容构建图。
     *
     * @param config config.json 解析出来的 Map
     */
    public static TraceGraph fromConfig(Map<String, Object> config) {
        if (config == null || config.isEmpty()) {
            TraceGraph g = new TraceGraph();
            g.setException(new IllegalArgumentException("config 为空"));
            return g;
        }
        StructureSpec spec = toStructureSpec(config);
        TraceGraph g = StructureGraphBuilder.fromStructure(spec);
        annotate(g, config, spec);
        return g;
    }

    /**
     * 读一个 config.json（文件或目录）。
     */
    public static Map<String, Object> readConfigMap(File fileOrDir) throws IOException {
        File f = fileOrDir;
        if (f.isDirectory()) f = new File(f, "config.json");
        if (!f.isFile()) throw new IOException("config.json 不存在: " + f);
        String text = Files.readString(f.toPath(), StandardCharsets.UTF_8);
        Map<String, Object> m = Json.decodeObject(text);
        return m == null ? new LinkedHashMap<>() : m;
    }

    // ==================================================================
    // config.json → StructureSpec
    // ==================================================================

    /**
     * 把 config.json 转成 {@link StructureSpec}（中间表示）。
     *
     * <p>jnitorch 导出格式走「精确」路径；HF 标准格式走「推导」路径。</p>
     */
    public static StructureSpec toStructureSpec(Map<String, Object> config) {
        if (config == null || config.isEmpty()) {
            return new StructureSpec(StructureSpec.VERSION, "Module",
                    Collections.emptyMap(), Collections.emptyList(), Collections.emptyList());
        }
        Object ms = config.get("module_structure");
        if (ms != null && !String.valueOf(ms).isEmpty()) {
            StructureSpec s = fromJnitorchExport(config);
            if (s != null) return s;
        }
        return fromHfStandard(config);
    }

    // ------------------------------------------------------------------
    // A. jnitorch 导出格式（精确）
    // ------------------------------------------------------------------

    /** 从 jnitorch 导出的 config.json 还原精确结构。 */
    private static StructureSpec fromJnitorchExport(Map<String, Object> config) {
        Map<String, String> structure = StateDictModuleBuilder.decodeStructureMeta(
                String.valueOf(config.get("module_structure")));

        // ---- layer_attributes：path → "k=v,k=v" ----
        Map<String, Map<String, Object>> attrs = new LinkedHashMap<>();
        Object la = config.get("layer_attributes");
        if (la instanceof Map<?, ?> m) {
            for (Map.Entry<?, ?> e : m.entrySet()) {
                Map<String, Object> kv = parseAttrs(String.valueOf(e.getValue()));
                if (!kv.isEmpty()) attrs.put(String.valueOf(e.getKey()), kv);
            }
        }

        // ---- blocks：path → {class, args}（黑盒信息）----
        Map<String, Map<String, Object>> blocks = new LinkedHashMap<>();
        Object bl = config.get("blocks");
        if (bl instanceof Map<?, ?> m) {
            for (Map.Entry<?, ?> e : m.entrySet()) {
                if (!(e.getValue() instanceof Map<?, ?> bm)) continue;
                Map<String, Object> info = new LinkedHashMap<>();
                Object cl = bm.get("class");
                if (cl != null) info.put("class", String.valueOf(cl));
                Object ar = bm.get("args");
                if (ar instanceof Map<?, ?> am) {
                    Map<String, Object> args = new LinkedHashMap<>();
                    for (Map.Entry<?, ?> ae : am.entrySet()) {
                        args.put(String.valueOf(ae.getKey()), String.valueOf(ae.getValue()));
                    }
                    info.put("args", args);
                }
                blocks.put(String.valueOf(e.getKey()), info);
            }
        }

        // ---- tensor_shapes：param path → shape ----
        //
        // 形状的三种来源都要认：
        //   * JSON 数组      [16, 8]      —— 从 config.json 读出来的
        //   * Java long[]    {16, 8}      —— 程序内直接塞进去的
        //   * Java int[]     {16, 8}
        Map<String, long[]> shapes = new LinkedHashMap<>();
        Object ts = config.get("tensor_shapes");
        if (ts instanceof Map<?, ?> m) {
            for (Map.Entry<?, ?> e : m.entrySet()) {
                long[] sh = toShape(e.getValue());
                if (sh != null) shapes.put(String.valueOf(e.getKey()), sh);
            }
        }

        // ---- 汇总所有路径 ----
        Set<String> paths = new LinkedHashSet<>();
        paths.addAll(structure.keySet());
        paths.addAll(attrs.keySet());
        paths.addAll(blocks.keySet());
        // 参数路径的前缀也是节点路径
        for (String p : shapes.keySet()) {
            int dot = p.lastIndexOf('.');
            if (dot > 0) paths.add(p.substring(0, dot));
        }
        // 补齐中间层（路径里没显式登记的容器）
        for (String p : new ArrayList<>(paths)) {
            int dot = p.lastIndexOf('.');
            while (dot > 0) {
                String parent = p.substring(0, dot);
                if (!paths.contains(parent)) paths.add(parent);
                dot = parent.lastIndexOf('.');
            }
        }

        // ---- 建节点 ----
        Map<String, StructureSpec.Node> nodes = new LinkedHashMap<>();
        Map<String, List<String>> children = new LinkedHashMap<>();
        for (String p : paths) children.put(p, new ArrayList<>());

        for (String p : paths) {
            String kind = structure.get(p);
            Map<String, Object> hyper = new LinkedHashMap<>();
            Map<String, Object> a = attrs.get(p);
            if (a != null) hyper.putAll(a);

            String className = null;
            Map<String, Object> blk = blocks.get(p);
            if (blk != null) {
                Object cl = blk.get("class");
                if (cl != null) className = String.valueOf(cl);
                Object ar = blk.get("args");
                if (ar instanceof Map<?, ?> am && !am.isEmpty()) {
                    hyper.put("blackbox_args", flattenArgs(am));
                    hyper.put("blackbox", "true");
                }
            }

            if (kind == null || kind.isEmpty()) {
                kind = hasChildren(paths, p) ? "CONTAINER" : "COMPOSITE";
            } else {
                int colon = kind.indexOf(':');
                if (colon > 0) {
                    hyper.putIfAbsent("p", kind.substring(colon + 1));
                    kind = kind.substring(0, colon);
                }
            }
            if (className == null) className = displayType(kind);

            // 该节点「自己拥有」的参数
            List<String> ownParams = new ArrayList<>();
            String prefix = p.isEmpty() ? "" : p + ".";
            for (String sp : shapes.keySet()) {
                if (!sp.startsWith(prefix)) continue;
                String rest = sp.substring(prefix.length());
                if (rest.indexOf('.') >= 0) continue;
                ownParams.add(rest);
            }

            nodes.put(p, new StructureSpec.Node(kind, className,
                    Collections.emptyList(), hyper, ownParams, Collections.emptyList()));
        }

        // ---- 组织 children（自然序）----
        Map<String, StructureSpec.Node> finalNodes = new LinkedHashMap<>();
        for (String p : paths) {
            List<String> kids = new ArrayList<>();
            String prefix = p.isEmpty() ? "" : p + ".";
            for (String q : paths) {
                if (q.equals(p)) continue;
                if (!q.startsWith(prefix)) continue;
                if (q.substring(prefix.length()).indexOf('.') >= 0) continue;
                kids.add(q.substring(prefix.length()));
            }
            kids.sort(ConfigGraphBuilder::compareNatural);
            StructureSpec.Node old = nodes.get(p);
            finalNodes.put(p, new StructureSpec.Node(old.kind, old.className, kids,
                    old.hyper, old.ownParameters, old.ownBuffers));
        }

        // ---- 根节点 ----
        String rootName = "Module";
        Object mc = config.get("model_class");
        if (mc != null && !String.valueOf(mc).isEmpty()) rootName = String.valueOf(mc);
        Object arch = config.get("architectures");
        if (arch instanceof List<?> l && !l.isEmpty()) {
            rootName = String.valueOf(l.get(0));
        } else if (arch != null) {
            rootName = String.valueOf(arch);
        }
        if (!finalNodes.containsKey("")) {
            List<String> topKids = new ArrayList<>();
            for (String q : paths) {
                if (q.indexOf('.') < 0) topKids.add(q);
            }
            topKids.sort(ConfigGraphBuilder::compareNatural);
            finalNodes.put("", new StructureSpec.Node("CONTAINER", rootName, topKids,
                    Collections.emptyMap(), Collections.emptyList(), Collections.emptyList()));
        } else {
            StructureSpec.Node r = finalNodes.get("");
            finalNodes.put("", new StructureSpec.Node(r.kind, rootName, r.children,
                    r.hyper, r.ownParameters, r.ownBuffers));
        }

        List<String> params = new ArrayList<>(shapes.keySet());
        return new StructureSpec(StructureSpec.VERSION, rootName, finalNodes, params,
                Collections.emptyList());
    }

    /** 路径 p 是否有子节点。 */
    private static boolean hasChildren(Set<String> paths, String p) {
        String prefix = p.isEmpty() ? "" : p + ".";
        for (String q : paths) {
            if (q.equals(p)) continue;
            if (q.startsWith(prefix)) return true;
        }
        return false;
    }

    // ------------------------------------------------------------------
    // B. HuggingFace 标准格式（推导）
    // ------------------------------------------------------------------

    /**
     * 从 HF 标准 config.json <b>推导</b> decoder-only 家族的标准布局。
     *
     * <p>HF 的 config.json 里<b>没有</b>逐层结构（那是 Python 代码的事），
     * 但它给了足够的维度信息，可以按 Llama / Qwen2 / Qwen3 / DeepSeek 这一族
     * 的公认布局把结构「推导」出来：</p>
     *
     * <pre>
     *   model.embed_tokens                    Embedding(vocab, hidden)
     *   model.layers.{i}.input_layernorm      RMSNorm(hidden)
     *   model.layers.{i}.self_attn.q_proj     Linear(hidden, heads*head_dim)
     *   model.layers.{i}.self_attn.k_proj     Linear(hidden, kv_heads*head_dim)
     *   model.layers.{i}.self_attn.v_proj     Linear(hidden, kv_heads*head_dim)
     *   model.layers.{i}.self_attn.o_proj     Linear(heads*head_dim, hidden)
     *   model.layers.{i}.post_attention_layernorm  RMSNorm(hidden)
     *   model.layers.{i}.mlp.gate_proj        Linear(hidden, intermediate)
     *   model.layers.{i}.mlp.up_proj          Linear(hidden, intermediate)
     *   model.layers.{i}.mlp.down_proj        Linear(intermediate, hidden)
     *   model.norm                            RMSNorm(hidden)
     *   lm_head                               Linear(hidden, vocab)
     * </pre>
     *
     * <p>推导出来的节点会标上 {@code inferred=true}，在图上可辨识，
     * 不会跟「精确复原」的节点混淆。</p>
     */
    private static StructureSpec fromHfStandard(Map<String, Object> config) {
        long hidden = longOf(config, "hidden_size", 0);
        long layers = longOf(config, "num_hidden_layers", 0);
        long heads = longOf(config, "num_attention_heads", 0);
        long kvHeads = longOf(config, "num_key_value_heads", heads);
        long intermediate = longOf(config, "intermediate_size", 0);
        long vocab = longOf(config, "vocab_size", 0);
        long headDim = longOf(config, "head_dim", 0);
        if (headDim <= 0 && heads > 0 && hidden > 0) headDim = hidden / heads;
        long qDim = heads * headDim;
        long kvDim = kvHeads * headDim;
        if (intermediate <= 0) intermediate = 4 * hidden;
        String act = stringOf(config, "hidden_act", "silu");
        boolean tied = boolOf(config, "tie_word_embeddings", false);
        String arch = stringOf(config, "architectures", "");
        if (arch.startsWith("[")) arch = arch.replace("[", "").replace("]", "");
        String rootName = arch.isEmpty() ? stringOf(config, "model_type", "Model") : arch;
        if (rootName.contains(",")) rootName = rootName.substring(0, rootName.indexOf(',')).trim();

        Map<String, StructureSpec.Node> nodes = new LinkedHashMap<>();
        Map<String, List<String>> kids = new LinkedHashMap<>();

        nodes.put("", node("CONTAINER", rootName, List.of(),
                Map.of("inferred", "true", "model_type", stringOf(config, "model_type", "")),
                List.of()));
        kids.put("", new ArrayList<>(List.of("model")));

        nodes.put("model", node("CONTAINER", "Model", List.of(),
                Map.of("inferred", "true"), List.of()));
        kids.put("model", new ArrayList<>(List.of("embed_tokens", "layers", "norm")));

        // ---- embed_tokens ----
        nodes.put("model.embed_tokens", node("EMBEDDING", "Embedding", List.of(),
                Map.of("num_embeddings", vocab, "embedding_dim", hidden, "inferred", "true"),
                List.of()));
        kids.put("model.embed_tokens", new ArrayList<>());

        // ---- layers ----
        List<String> layerNames = new ArrayList<>();
        for (long i = 0; i < layers; i++) {
            String lp = "model.layers." + i;
            layerNames.add(String.valueOf(i));
            nodes.put(lp, node("COMPOSITE", "DecoderLayer", List.of(),
                    Map.of("inferred", "true", "layer_index", i), List.of()));
            kids.put(lp, new ArrayList<>(List.of("input_layernorm", "self_attn",
                    "post_attention_layernorm", "mlp")));

            nodes.put(lp + ".input_layernorm", node("RMS_NORM", "RMSNorm", List.of(),
                    Map.of("normalized_shape", hidden, "eps", doubleOf(config, "rms_norm_eps", 1e-6),
                            "inferred", "true"), List.of()));
            kids.put(lp + ".input_layernorm", new ArrayList<>());

            nodes.put(lp + ".self_attn", node("COMPOSITE", "Attention", List.of(),
                    Map.of("inferred", "true", "num_heads", heads, "num_kv_heads", kvHeads),
                    List.of()));
            kids.put(lp + ".self_attn", new ArrayList<>(
                    List.of("q_proj", "k_proj", "v_proj", "o_proj")));

            nodes.put(lp + ".self_attn.q_proj", linear(hidden, qDim, true));
            nodes.put(lp + ".self_attn.k_proj", linear(hidden, kvDim, true));
            nodes.put(lp + ".self_attn.v_proj", linear(hidden, kvDim, true));
            nodes.put(lp + ".self_attn.o_proj", linear(qDim, hidden, true));
            for (String p : new String[]{"q_proj", "k_proj", "v_proj", "o_proj"}) {
                kids.put(lp + ".self_attn." + p, new ArrayList<>());
            }

            nodes.put(lp + ".post_attention_layernorm", node("RMS_NORM", "RMSNorm", List.of(),
                    Map.of("normalized_shape", hidden, "eps", doubleOf(config, "rms_norm_eps", 1e-6),
                            "inferred", "true"), List.of()));
            kids.put(lp + ".post_attention_layernorm", new ArrayList<>());

            nodes.put(lp + ".mlp", node("COMPOSITE", "MLP", List.of(),
                    Map.of("inferred", "true", "activation", act), List.of()));
            kids.put(lp + ".mlp", new ArrayList<>(List.of("gate_proj", "up_proj", "down_proj")));
            nodes.put(lp + ".mlp.gate_proj", linear(hidden, intermediate, true));
            nodes.put(lp + ".mlp.up_proj", linear(hidden, intermediate, true));
            nodes.put(lp + ".mlp.down_proj", linear(intermediate, hidden, true));
            for (String p : new String[]{"gate_proj", "up_proj", "down_proj"}) {
                kids.put(lp + ".mlp." + p, new ArrayList<>());
            }
        }
        kids.put("model.layers", new ArrayList<>(layerNames));
        nodes.put("model.layers", node("MODULE_LIST", "ModuleList", layerNames,
                Map.of("inferred", "true", "num_layers", layers), List.of()));

        // ---- final norm ----
        nodes.put("model.norm", node("RMS_NORM", "RMSNorm", List.of(),
                Map.of("normalized_shape", hidden, "eps", doubleOf(config, "rms_norm_eps", 1e-6),
                        "inferred", "true"), List.of()));
        kids.put("model.norm", new ArrayList<>());

        // ---- lm_head ----
        if (!tied) {
            nodes.put("lm_head", linear(hidden, vocab, false));
            kids.put("lm_head", new ArrayList<>());
            kids.put("", new ArrayList<>(List.of("model", "lm_head")));
        } else {
            kids.put("", new ArrayList<>(List.of("model")));
        }

        // ---- 填 children ----
        Map<String, StructureSpec.Node> out = new LinkedHashMap<>();
        for (Map.Entry<String, StructureSpec.Node> e : nodes.entrySet()) {
            StructureSpec.Node n = e.getValue();
            List<String> ck = kids.getOrDefault(e.getKey(), n.children);
            out.put(e.getKey(), new StructureSpec.Node(n.kind, n.className, ck,
                    n.hyper, n.ownParameters, n.ownBuffers));
        }
        return new StructureSpec(StructureSpec.VERSION, rootName, out,
                Collections.emptyList(), Collections.emptyList());
    }

    /** 造一个 LINEAR 节点。 */
    private static StructureSpec.Node linear(long inF, long outF, boolean bias) {
        return node("LINEAR", "Linear", List.of(),
                Map.of("in_features", inF, "out_features", outF, "bias", bias,
                        "inferred", "true"),
                List.of());
    }

    /** 造一个节点。 */
    private static StructureSpec.Node node(String kind, String className, List<String> children,
                                           Map<String, Object> hyper, List<String> ownParams) {
        return new StructureSpec.Node(kind, className, children, hyper, ownParams,
                Collections.emptyList());
    }

    // ==================================================================
    // 图的标注
    // ==================================================================

    /** 把 config 里的元信息（架构、参数量、dtype…）挂到图的 Model Info 面板上。 */
    private static void annotate(TraceGraph g, Map<String, Object> config, StructureSpec spec) {
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("name", spec.root);
        meta.put("format", "config.json");
        Object arch = config.get("architectures");
        if (arch != null) meta.put("architectures", String.valueOf(arch));
        Object mt = config.get("model_type");
        if (mt != null) meta.put("model_type", String.valueOf(mt));
        Object dtype = config.get("torch_dtype");
        if (dtype != null) meta.put("torch_dtype", String.valueOf(dtype));
        Object np = config.get("num_parameters");
        if (np != null) meta.put("param_count_formatted", formatCount(longOf(config, "num_parameters", 0)));
        Object src = config.get("_source_path");
        if (src != null) meta.put("source", String.valueOf(src));
        meta.put("layer_count", String.valueOf(spec.nodes.size()));
        meta.put("graph_name", spec.root);

        // 模块类型统计
        Map<String, Integer> types = new TreeMap<>();
        for (StructureSpec.Node n : spec.nodes.values()) {
            String t = n.className != null ? n.className : n.kind;
            types.merge(t, 1, Integer::sum);
        }
        meta.put("module_types", new LinkedHashMap<>(types));

        // 「黑盒 block」列表（自定义 composite）
        List<String> blackboxes = new ArrayList<>();
        for (Map.Entry<String, StructureSpec.Node> e : spec.nodes.entrySet()) {
            Object bb = e.getValue().hyper.get("blackbox_args");
            if (bb != null) {
                blackboxes.add(e.getKey() + " ← " + e.getValue().className
                        + " (" + e.getValue().hyper.get("blackbox_args") + ")");
            }
        }
        if (!blackboxes.isEmpty()) meta.put("blackbox_blocks", blackboxes);

        g.nodeMeta().put("_model_meta_", meta);
    }

    // ==================================================================
    // 工具
    // ==================================================================

    /**
     * 把「形状」值统一转成 {@code long[]}。
     *
     * <p>接受 JSON 数组（{@code List}）、{@code long[]}、{@code int[]}、
     * {@code double[]}、{@code Object[]}，以及逗号分隔的字符串
     * （{@code "16,8"}）。</p>
     */
    static long[] toShape(Object v) {
        if (v == null) return null;
        if (v instanceof long[] a) return a.clone();
        if (v instanceof int[] a) {
            long[] r = new long[a.length];
            for (int i = 0; i < a.length; i++) r[i] = a[i];
            return r;
        }
        if (v instanceof double[] a) {
            long[] r = new long[a.length];
            for (int i = 0; i < a.length; i++) r[i] = (long) a[i];
            return r;
        }
        if (v instanceof Object[] a) {
            long[] r = new long[a.length];
            for (int i = 0; i < a.length; i++) {
                r[i] = (a[i] instanceof Number) ? ((Number) a[i]).longValue() : 0;
            }
            return r;
        }
        if (v instanceof List<?> l) {
            long[] r = new long[l.size()];
            for (int i = 0; i < l.size(); i++) {
                r[i] = (l.get(i) instanceof Number) ? ((Number) l.get(i)).longValue() : 0L;
            }
            return r;
        }
        if (v instanceof Number n) return new long[]{n.longValue()};
        String s = String.valueOf(v).trim();
        if (s.isEmpty()) return null;
        String[] parts = s.split("[,\\s]+");
        try {
            long[] r = new long[parts.length];
            for (int i = 0; i < parts.length; i++) r[i] = Long.parseLong(parts[i].trim());
            return r;
        } catch (NumberFormatException e) {
            return null;
        }
    }

    /** 解析 {@code "a=1,b=2"} 形式的属性串（过滤掉 JavaCPP 的噪音字段）。 */
    static Map<String, Object> parseAttrs(String s) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (s == null || s.isEmpty()) return out;
        for (String part : s.split(",")) {
            int eq = part.indexOf('=');
            if (eq <= 0) continue;
            String k = part.substring(0, eq).trim();
            String v = part.substring(eq + 1).trim();
            if (k.isEmpty()) continue;
            // 过滤 JavaCPP 内部噪音（指针地址 / 引用计数之类）
            if (k.endsWith("module_object_id") || k.equals("sizeof")
                    || k.equals("referenceCount") || k.equals("position")
                    || k.equals("limit") || k.equals("capacity")
                    || k.equals("address") || k.equals("deallocator")
                    || k.equals("releaseReference") || k.equals("moduleObjectId")) {
                continue;
            }
            if (v.contains("org.bytedeco.javacpp.") || v.contains("0x")) continue;
            out.put(k, v);
        }
        return out;
    }

    /** 把黑盒构造参数拍平成一行可读文本。 */
    static String flattenArgs(Map<?, ?> args) {
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<?, ?> e : args.entrySet()) {
            if (sb.length() > 0) sb.append(", ");
            sb.append(e.getKey()).append('=').append(e.getValue());
        }
        return sb.toString();
    }

    /**
     * 层类型 token → 可读类名。
     *
     * <p>{@code "LINEAR" → "Linear"}、{@code "BATCH_NORM_1D" → "BatchNorm1d"}、
     * {@code "RELU" → "ReLU"}、{@code "RMS_NORM" → "RMSNorm"}。</p>
     */
    static String displayType(String kind) {
        if (kind == null || kind.isEmpty()) return "Module";
        String k = kind.trim();
        // 已是驼峰 / 带点号的类名，原样保留
        if (k.contains(".") || (k.matches(".*[a-z].*") && !k.equals(k.toUpperCase(Locale.ROOT)))) {
            return k;
        }
        // 缩写表
        switch (k.toUpperCase(Locale.ROOT)) {
            case "RELU": return "ReLU";
            case "RELU6": return "ReLU6";
            case "GELU": return "GELU";
            case "SILU": return "SiLU";
            case "SWISH": return "SiLU";
            case "MISH": return "Mish";
            case "ELU": return "ELU";
            case "SELU": return "SELU";
            case "RMS_NORM": return "RMSNorm";
            case "LAYER_NORM": return "LayerNorm";
            case "MODULE_LIST": return "ModuleList";
            case "MODULE_DICT": return "ModuleDict";
            case "PARAMETER_LIST": return "ParameterList";
            case "PARAMETER_DICT": return "ParameterDict";
            case "SEQUENTIAL": return "Sequential";
            default: break;
        }
        StringBuilder sb = new StringBuilder();
        String[] parts = k.toLowerCase(Locale.ROOT).split("[^a-z0-9]+");
        for (String p : parts) {
            if (p.isEmpty()) continue;
            if (p.equals("1d") || p.equals("2d") || p.equals("3d")) {
                sb.append(Character.toUpperCase(p.charAt(0))).append(p.charAt(1));
            } else {
                sb.append(Character.toUpperCase(p.charAt(0))).append(p.substring(1));
            }
        }
        return sb.length() == 0 ? kind : sb.toString();
    }

    /** 自然序比较：数字段按数值比，字母段按字典序。 */
    static int compareNatural(String a, String b) {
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

    private static long longOf(Map<String, Object> m, String k, long def) {
        Object v = m.get(k);
        if (v instanceof Number) return ((Number) v).longValue();
        if (v instanceof String) {
            try { return Long.parseLong(((String) v).trim()); } catch (Exception ignored) {}
        }
        return def;
    }

    private static double doubleOf(Map<String, Object> m, String k, double def) {
        Object v = m.get(k);
        if (v instanceof Number) return ((Number) v).doubleValue();
        if (v instanceof String) {
            try { return Double.parseDouble(((String) v).trim()); } catch (Exception ignored) {}
        }
        return def;
    }

    private static boolean boolOf(Map<String, Object> m, String k, boolean def) {
        Object v = m.get(k);
        if (v instanceof Boolean) return (Boolean) v;
        if (v instanceof String) return Boolean.parseBoolean(((String) v).trim());
        if (v instanceof Number) return ((Number) v).intValue() != 0;
        return def;
    }

    private static String stringOf(Map<String, Object> m, String k, String def) {
        Object v = m.get(k);
        if (v == null) return def;
        String s = String.valueOf(v);
        return s.isEmpty() ? def : s;
    }

    /** 把参数量格式化成 {@code 1.2M} 这样的可读文本。 */
    static String formatCount(long n) {
        if (n >= 1_000_000_000L) return String.format("%.2fB", n / 1e9);
        if (n >= 1_000_000L) return String.format("%.2fM", n / 1e6);
        if (n >= 1_000L) return String.format("%.2fK", n / 1e3);
        return String.valueOf(n);
    }
}
