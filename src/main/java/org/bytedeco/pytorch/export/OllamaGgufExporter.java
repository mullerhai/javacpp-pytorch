package org.bytedeco.pytorch.export;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.gguf.GGUFWriter;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * <b>★ Ollama / llama.cpp 兼容的 GGUF 导出器 ★</b>
 *
 * <p>与 {@link GGUFExporter} 的区别：后者只写 {@code general.architecture}，
 * 产出的 GGUF <b>llama.cpp 和 ollama 都拒绝加载</b>（缺 tokenizer、缺超参）。
 * 本类补齐全部必需项，产出的文件可以直接：</p>
 *
 * <pre>{@code
 *   ollama create qwen2-0.5b -f model.gguf
 *   ollama run qwen2-0.5b "你好"
 * }</pre>
 *
 * <p><b>补齐的内容</b>：</p>
 * <ul>
 *   <li><b>架构超参</b> —— {@code qwen2.block_count} / {@code qwen2.context_length}
 *       / {@code qwen2.embedding_length} / {@code qwen2.feed_forward_length}
 *       / {@code qwen2.attention.head_count} / {@code qwen2.attention.head_count_kv}
 *       / {@code qwen2.attention.layer_norm_rms_epsilon} / {@code qwen2.rope.freq_base}
 *       等，全部从 {@code config.json} 读取；</li>
 *   <li><b>tokenizer</b> —— {@code tokenizer.ggml.model=llama}，
 *       {@code tokenizer.ggml.tokens}（完整词表），
 *       {@code tokenizer.ggml.token_type}（每 token 的类型），
 *       {@code tokenizer.ggml.merges}（BPE 合并规则），
 *       {@code tokenizer.ggml.bos_token_id} / {@code eos_token_id}；</li>
 *   <li><b>张量命名</b> —— HF 命名（{@code model.layers.0.self_attn.q_proj.weight}）
 *       映射到 llama.cpp 命名（{@code blk.0.attn_q.weight}）。</li>
 * </ul>
 *
 * <p><b>数据精度</b>：默认导出 F32（GGML_TYPE_F32），保证 llama.cpp / ollama
 * 在 Metal 上跑得动；也支持 F16 减半体积。</p>
 */
public final class OllamaGgufExporter {

    private OllamaGgufExporter() { }

    /** 导出时的数据精度。 */
    public enum Precision {
        /** F32 —— 与 Python 转出的默认一致，最稳。 */
        F32,
        /** F16 —— 体积减半，精度损失可忽略。 */
        F16
    }

    /**
     * 导出为 ollama 可加载的 GGUF。
     *
     * @param modelDir  HF 目录（需含 {@code config.json} 与 {@code tokenizer.json}）
     * @param outFile   输出 GGUF
     * @param weights   HF 命名 → 张量
     * @param precision 数据精度
     * @throws IOException 写文件失败
     */
    public static void export(Path modelDir, File outFile,
                              Map<String, Tensor> weights,
                              Precision precision) throws IOException {
        ObjectMapper mapper = new ObjectMapper();
        JsonNode cfg = mapper.readTree(Files.readString(modelDir.resolve("config.json")));

        String arch = archName(cfg.path("model_type").asText("qwen2"));
        int blockCount    = cfg.path("num_hidden_layers").asInt(24);
        int ctxLength     = cfg.path("max_position_embeddings").asInt(32768);
        int embdLength    = cfg.path("hidden_size").asInt(896);
        int ffLength      = cfg.path("intermediate_size").asInt(4864);
        int headCount     = cfg.path("num_attention_heads").asInt(14);
        int headCountKv   = cfg.path("num_key_value_heads").asInt(headCount);
        float rmsEps       = (float) cfg.path("rms_norm_eps").asDouble(1e-6);
        float ropeFreqBase= (float) cfg.path("rope_theta").asDouble(10000.0);
        int vocabSize     = cfg.path("vocab_size").asInt(151936);

        GGUFWriter w = new GGUFWriter(outFile);

        // ---- general ----
        // ★ 类型必须与官方 llama.cpp 转出的 GGUF 逐字节对齐 ★
        // llama.cpp 严格校验元数据类型，类型不符直接拒绝加载：
        //     key general.file_type has wrong type i32 but expected type u32
        // 所以计数类一律 u32，浮点类一律 f32。
        w.addMetadata("general.architecture", arch);
        w.addMetadata("general.type", "model");
        w.addMetadata("general.name", outFile.getName());
        // file_type: 0 = F32（对应下方的精度设置），15 = Q4_K_M
        w.addU32("general.file_type", precision == Precision.F16 ? 1 : 0);

        // ---- 架构超参（llama.cpp 靠这些字段建图） ----
        String p = arch + ".";
        w.addU32(p + "block_count", blockCount);
        w.addU32(p + "context_length", ctxLength);
        w.addU32(p + "embedding_length", embdLength);
        w.addU32(p + "feed_forward_length", ffLength);
        w.addU32(p + "attention.head_count", headCount);
        w.addU32(p + "attention.head_count_kv", headCountKv);
        w.addF32(p + "attention.layer_norm_rms_epsilon", rmsEps);
        w.addF32(p + "rope.freq_base", ropeFreqBase);
        // ★ 不要写 rope.dimension_count / pooling_type / vocab_size ★
        // 与官方 llama.cpp 转出的 GGUF 逐字段对齐（实测官方 qwen2.5:0.5b
        // 就没有这三个 key）。多写 pooling_type 还会让 ollama 误判成
        // embedding 模型（Capabilities 里冒出 embedding 而缺 completion）。

        // ---- tokenizer ----
        writeTokenizer(w, modelDir, mapper, vocabSize);

        // ---- 张量 ----
        for (Map.Entry<String, Tensor> e : weights.entrySet()) {
            String name = mapTensorName(e.getKey());
            Tensor t = e.getValue();
            if (precision == Precision.F16) {
                t = t.to(org.bytedeco.pytorch.global.torch.kHalf());
            }
            w.addTensor(name, t);
        }

        w.write();
        System.out.println("[GGUF] 已导出 ollama 兼容 GGUF: " + outFile.getAbsolutePath()
                + "  (" + (outFile.length() / 1024 / 1024) + " MB, "
                + weights.size() + " 张量, 精度=" + precision + ")");
    }

    /**
     * 写入 tokenizer 元数据。
     *
     * <p>llama.cpp 的 BPE 格式要求三个平行数组：
     * {@code tokens}（token 字符串）、{@code token_type}（每个 token 的类型）、
     * {@code merges}（{@code "左 右"} 形式的合并规则）。</p>
     */
    private static void writeTokenizer(GGUFWriter w, Path modelDir, ObjectMapper mapper,
                                       int vocabSize) throws IOException {
        Path tokFile = modelDir.resolve("tokenizer.json");
        JsonNode tok = mapper.readTree(Files.readString(tokFile));

        // ★ tokenizer 类型按架构决定 ★
        String tokenizerModel = "gpt2";
        String tokenizerPre = null;
        String arch = archName(readConfigModelType(modelDir, mapper));
        switch (arch) {
            case "qwen2":   tokenizerModel = "gpt2"; tokenizerPre = "qwen2"; break;
            case "qwen3":   tokenizerModel = "gpt2"; tokenizerPre = "qwen3"; break;
            case "gemma":   tokenizerModel = "llama"; break;
            case "gemma2":  tokenizerModel = "llama"; break;
            case "phi3":    tokenizerModel = "gpt2";  tokenizerPre = "phi3"; break;
            default:        tokenizerModel = "gpt2"; break;
        }

        JsonNode model = tok.path("model");
        JsonNode vocab = model.path("vocab");

        // ---- token 列表 ----
        //
        // ★ tokens 数量必须等于 vocab_size（151936），不是词表实际条数（151643）★
        // llama.cpp 用 vocab_size 分配 token 槽位；少写会导致
        // 「词表长度 < vocab_size」的模型在 ollama 里被判成不支持 chat。
        // 官方 qwen2.5:0.5b 的 tokens 数组就是 151936 条，
        // 多出来的槽位用 <|extra_0|> 这类占位符填。
        Map<String, JsonNode> vocabFields = new LinkedHashMap<>();
        java.util.Iterator<Map.Entry<String, JsonNode>> vit = vocab.fields();
        while (vit.hasNext()) {
            Map.Entry<String, JsonNode> e = vit.next();
            vocabFields.put(e.getKey(), e.getValue());
        }
        int maxId = -1;
        for (JsonNode v : vocabFields.values()) {
            maxId = Math.max(maxId, v.asInt());
        }
        int total = Math.max(vocabSize, maxId + 1);
        String[] tokens = new String[total];
        for (Map.Entry<String, JsonNode> e : vocabFields.entrySet()) {
            int id = e.getValue().asInt();
            if (id >= 0 && id < total) tokens[id] = e.getKey();
        }

        // ---- token 类型 ----
        //
        // GGUF 的 token_type 取值（与 llama.cpp 的 llm_token_type 对齐）：
        //   1 = NORMAL       普通 BPE 词
        //   2 = UNKNOWN      未使用的槽位
        //   3 = CONTROL      控制符（<|im_start|> / <|im_end|> / <|endoftext|> …）
        //   4 = USER_DEFINED
        int[] tokenTypes = new int[tokens.length];
        for (int i = 0; i < tokenTypes.length; i++) {
            tokenTypes[i] = 1 /* NORMAL */;
        }

        // ★★★ added_tokens 必须并入 token 列表 ★★★
        //
        // 这是<b>最关键的坑</b>：HuggingFace 的 tokenizer.json 把
        // 特殊 token（<|im_start|> / <|im_end|> / <|endoftext|> …）
        // 放在<b>顶层 added_tokens 数组</b>里，而不在 model.vocab 里。
        // Qwen2.5 的 model.vocab 只有 151643 条（id 0..151642），
        // 真正的 <|im_start|> 是 id=151644、<|im_end|> 是 id=151645。
        //
        // 如果不并入，这些 id 会被填成 "<|extra_151644|>" 占位符，
        // 结果是：
        //   - 模型永远生成不出 <|im_end|> → 输出无法停止、泄漏下一轮对话
        //   - prompt 里的 <|im_start|> 无法被正确编码
        //   - eos_token_id=151645 指向一个不存在的 token
        Set<Integer> specialIds = new HashSet<>();
        Set<Integer> userDefinedIds = new HashSet<>();
        for (JsonNode at : tok.path("added_tokens")) {
            int id = at.path("id").asInt(-1);
            String content = at.path("content").asText(null);
            if (id < 0 || content == null || id >= total) continue;
            tokens[id] = content;
            if (at.path("special").asBoolean(false)) {
                specialIds.add(id);
            } else {
                userDefinedIds.add(id);
            }
        }

        for (int i = 0; i < tokenTypes.length; i++) {
            if (specialIds.contains(i)) {
                tokenTypes[i] = 3;      // CONTROL
            } else if (userDefinedIds.contains(i)) {
                tokenTypes[i] = 4;      // USER_DEFINED
            } else if (tokens[i] == null) {
                tokenTypes[i] = 2;      // UNKNOWN
            } else {
                tokenTypes[i] = 1;      // NORMAL
            }
        }
        // 补齐空槽位（type 保持 UNKNOWN）
        for (int i = 0; i < total; i++) {
            if (tokens[i] == null) {
                tokens[i] = "<|extra_" + i + "|>";
                tokenTypes[i] = 2 /* UNKNOWN */;
            }
        }

        // ---- merges ----
        List<String> merges = new ArrayList<>();
        for (JsonNode m : model.path("merges")) {
            // 新版 tokenizer.json 里 merges 是 ["a b"] 字符串数组；
            // 老版是 [["a","b"]] 二维数组，两种都要支持。
            if (m.isTextual()) {
                merges.add(m.asText());
            } else if (m.isArray() && m.size() >= 2) {
                merges.add(m.get(0).asText() + " " + m.get(1).asText());
            }
        }

        // ★ tokenizer.ggml.model 必须与官方 llama.cpp 转出的一致 ★
        //
        // Qwen2 系列用的是 GPT-2 风格的 byte-level BPE，所以：
        //     tokenizer.ggml.model = "gpt2"
        //     tokenizer.ggml.pre   = "qwen2"
        // 写成 "llama"（SentencePiece 风格）会让 ollama 用错的分词器，
        // 表现为「模型能加载但输出乱码 / 不支持 chat」。
        // 官方 qwen2.5:0.5b 的 GGUF 就是这两个值。
        w.addMetadata("tokenizer.ggml.model", tokenizerModel);
        if (tokenizerPre != null) {
            w.addMetadata("tokenizer.ggml.pre", tokenizerPre);
        }
        w.addMetadata("tokenizer.ggml.tokens", tokens);
        w.addMetadata("tokenizer.ggml.token_type", tokenTypes);
        w.addMetadata("tokenizer.ggml.merges", merges.toArray(new String[0]));
        // ★ id 类字段一律 u32 ★
        w.addU32("tokenizer.ggml.bos_token_id", 151643);
        w.addU32("tokenizer.ggml.eos_token_id", 151645);
        w.addU32("tokenizer.ggml.padding_token_id", 151643);
        w.addMetadata("tokenizer.ggml.add_bos_token", false);
        w.addMetadata("tokenizer.ggml.add_eos_token", false);

        // ---- chat template ----
        //
        // ★ 没有这个字段，ollama 会拒绝 /api/chat 请求 ★
        // 报错是：  "qwen2-test" does not support chat
        // 因为 ollama 靠 GGUF 里的 tokenizer.chat_template 决定
        // 怎么把 messages 拼成 prompt。
        String chatTemplate = readChatTemplate(modelDir, mapper);
        if (chatTemplate != null && !chatTemplate.isBlank()) {
            w.addMetadata("tokenizer.chat_template", chatTemplate);
            System.out.println("[GGUF] chat_template: " + chatTemplate.length() + " 字符");
        } else {
            System.out.println("[GGUF] 警告: 未找到 chat_template，ollama 将无法使用 /api/chat");
        }

        System.out.println("[GGUF] tokenizer: " + tokens.length + " token, "
                + merges.size() + " merge, " + specialIds.size() + " special");
    }

    /** 从 config.json 读 model_type。 */
    private static String readConfigModelType(Path modelDir, ObjectMapper mapper) {
        try {
            JsonNode n = mapper.readTree(
                    Files.readString(modelDir.resolve("config.json"))).path("model_type");
            return n.isTextual() ? n.asText() : "qwen2";
        } catch (Exception e) {
            return "qwen2";
        }
    }

    /**
     * 读取 chat template。
     *
     * <p>优先从 {@code tokenizer_config.json} 的 {@code chat_template} 字段读；
     * 没有则退回 {@code chat_template.jinja} 文件（部分仓库用这个布局）。</p>
     */
    private static String readChatTemplate(Path modelDir, ObjectMapper mapper) {
        Path cfgFile = modelDir.resolve("tokenizer_config.json");
        if (Files.isReadable(cfgFile)) {
            try {
                JsonNode n = mapper.readTree(Files.readString(cfgFile)).path("chat_template");
                if (n.isTextual() && !n.asText().isBlank()) return n.asText();
                // 新版 HF 有时是 chat_template 数组，取第一个
                if (n.isArray() && n.size() > 0 && n.get(0).isTextual()) {
                    return n.get(0).asText();
                }
            } catch (IOException ignored) {
                // 落到下面的文件兜底
            }
        }
        Path jinja = modelDir.resolve("chat_template.jinja");
        if (Files.isReadable(jinja)) {
            try {
                String s = Files.readString(jinja);
                if (!s.isBlank()) return s;
            } catch (IOException ignored) {
                // 忽略
            }
        }
        return null;
    }

    /** HF 架构名 → llama.cpp 的架构名。 */
    private static String archName(String modelType) {
        switch (modelType) {
            case "qwen2":       return "qwen2";
            case "qwen3":       return "qwen3";
            case "qwen2_moe":   return "qwen2moe";
            case "llama":       return "llama";
            case "mistral":     return "llama";
            case "gemma":       return "gemma";
            case "gemma2":      return "gemma2";
            case "phi3":        return "phi3";
            case "smollm3":     return "smollm3";
            default:            return modelType;
        }
    }

    /**
     * HF 张量名 → llama.cpp 张量名。
     *
     * <pre>
     *   model.embed_tokens.weight              → token_embd.weight
     *   model.layers.{i}.self_attn.q_proj.weight → blk.{i}.attn_q.weight
     *   model.layers.{i}.self_attn.k_proj.weight → blk.{i}.attn_k.weight
     *   model.layers.{i}.self_attn.v_proj.weight → blk.{i}.attn_v.weight
     *   model.layers.{i}.self_attn.o_proj.weight → blk.{i}.attn_output.weight
     *   model.layers.{i}.mlp.gate_proj.weight   → blk.{i}.ffn_gate.weight
     *   model.layers.{i}.mlp.up_proj.weight     → blk.{i}.ffn_up.weight
     *   model.layers.{i}.mlp.down_proj.weight   → blk.{i}.ffn_down.weight
     *   model.layers.{i}.input_layernorm.weight → blk.{i}.attn_norm.weight
     *   model.layers.{i}.post_attention_layernorm.weight → blk.{i}.ffn_norm.weight
     *   model.norm.weight                        → output_norm.weight
     *   lm_head.weight                           → output.weight
     * </pre>
     */
    public static String mapTensorName(String hfName) {
        // ★ 归一化层级分隔符 ★
        //
        // 不同来源的 state_dict 键分隔符不一致：
        //   - Python torch.jit / safetensors : "model.layers.0.self_attn.q_proj.weight"
        //   - JavaCPP named_parameters()      : "model.layers/0.self_attn.q_proj.weight"  ← 斜杠！
        //   - JavaCPP named_buffers()         : "model.rotary_emb.inv_freq"
        // 斜杠是 JavaCPP 把嵌套 Module 摊平成 dict 时用的分隔符，
        // 不归一化的话映射表全部匹配不上，导出的 GGUF 里会留下
        // HF 原始名，llama.cpp 找不到 blk.N.attn_norm.weight 就直接拒绝加载。
        String n = hfName.replace('/', '.');

        if (n.startsWith("model.")) n = n.substring("model.".length());

        if (n.equals("embed_tokens.weight")) return "token_embd.weight";
        if (n.equals("norm.weight")) return "output_norm.weight";
        if (n.equals("lm_head.weight")) return "output.weight";

        if (n.startsWith("layers.")) {
            n = n.substring("layers.".length());
            int dot = n.indexOf('.');
            if (dot < 0) return hfName;
            String idx = n.substring(0, dot);
            String rest = n.substring(dot + 1);
            String blk = "blk." + idx + ".";
            switch (rest) {
                case "self_attn.q_proj.weight":   return blk + "attn_q.weight";
                case "self_attn.q_proj.bias":     return blk + "attn_q.bias";
                case "self_attn.k_proj.weight":   return blk + "attn_k.weight";
                case "self_attn.k_proj.bias":     return blk + "attn_k.bias";
                case "self_attn.v_proj.weight":   return blk + "attn_v.weight";
                case "self_attn.v_proj.bias":     return blk + "attn_v.bias";
                case "self_attn.o_proj.weight":   return blk + "attn_output.weight";
                case "self_attn.o_proj.bias":     return blk + "attn_output.bias";
                case "self_attn.q_norm.weight":   return blk + "attn_q_norm.weight";
                case "self_attn.k_norm.weight":   return blk + "attn_k_norm.weight";
                case "mlp.gate_proj.weight":       return blk + "ffn_gate.weight";
                case "mlp.up_proj.weight":         return blk + "ffn_up.weight";
                case "mlp.down_proj.weight":       return blk + "ffn_down.weight";
                case "input_layernorm.weight":     return blk + "attn_norm.weight";
                case "post_attention_layernorm.weight": return blk + "ffn_norm.weight";
                default: return hfName;
            }
        }
        return hfName;
    }
}
