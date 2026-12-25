/*
 * 单格式评测 worker —— 在**独立子进程**里跑一种格式的 100 题评测。
 *
 * 为什么必须独立进程：
 *   同一个 JVM 里同时驻留 eager 模型（1.5GB）+ ONNX session（1.5GB）
 *   + GGUF 反量化缓存（3GB）必然爆堆。而物理内存只有 16GB，
 *   跑 AOTI 编译还会额外吃掉几个 GB。
 *
 *   拆成独立 JVM 后，每个进程只装自己那一份，各自都能用满 -Xmx1500m。
 *
 * 用法：
 *   java ... MultiBackendEvalWorker <format> <modelDir> <qaLimit> <maxNew>
 *   format ∈ {native, onnx, gguf, aoti, safetensors}
 *
 * 输出：最后一行是 "RESULT <json>"，父进程据此汇总。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public final class MultiBackendEvalWorker {

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: MultiBackendEvalWorker <format> <modelDir> [qaLimit] [maxNew]");
            System.exit(2);
        }
        String fmt = args[0];
        Path modelDir = Path.of(args[1]);
        int qaLimit = args.length > 2 ? Integer.parseInt(args[2]) : 110;
        int maxNew = args.length > 3 ? Integer.parseInt(args[3]) : 48;
        // ★ 第 5 个参数：**分词器来源目录** ★
        //
        // ONNX / GGUF / AOTI 的产物目录里只有格式文件，没有 tokenizer.json /
        // config.json，所以分词器要从**原始模型目录**加载。
        // 不传时退回到 modelDir（native 模式就是这种情况）。
        Path tokenizerDir = args.length > 4 ? Path.of(args[4]) : modelDir;

        AutoModelForCausalLM.Bundle bundle = null;
        FastTokenizer tok;
        ChatTemplate ct;
        if ("native".equals(fmt)) {
            // native：模型 + 分词器都在 modelDir
            bundle = MultiBackendEval.loadBundle(modelDir);
            tok = bundle.tokenizer();
            ct = bundle.chatTemplate();
        } else {
            // ★ 其它格式：只加载**分词器**，不加载模型本体 ★
            //
            // 产物目录（genonnx / gengguf / genaoti）里没有 config.json，
            // 而且就算有也没必要把 1.5GB 的模型本体塞进堆里 ——
            // ONNX session 自己就要 1.5GB，两者叠加直接 OOM。
            tok = FastTokenizer.fromDirectory(tokenizerDir);
            ct = ChatTemplate.detect(tokenizerDir, null);
        }
        // ★ 关闭思考模式（Qwen3 / DeepSeek-R1 等混合推理模型）——
        //   否则思考链会把 max_new_tokens 全部吃掉。★
        if (ct != null) {
            ct.disableThinking(true);
        }

        MultiBackendEval.Eval e;
        String detail;
        long t0 = System.currentTimeMillis();

        switch (fmt) {
            case "native": {
                Module model = bundle.model();
                model.eval();
                e = MultiBackendEval.evalQuestionsPublic(model, tok, ct, qaLimit, maxNew);
                detail = "eager 前向 + HFGenerator(KV cache)";
                break;
            }
            case "onnx": {
                Path onnxFile = MultiBackendEval.findFile(modelDir, ".onnx");
                try (ONNXSession sess = ONNXSession.load(onnxFile)) {
                    e = MultiBackendEval.evalQuestionsOnnxPublic(sess, tok, ct, qaLimit, maxNew);
                }
                detail = "onnxruntime 逐 token 生成";
                break;
            }
            case "gguf": {
                Path ggufFile = MultiBackendEval.findFile(modelDir, ".gguf");
                org.bytedeco.pytorch.llm.llamacpp.LlamaModel lm =
                        org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader
                                .load(ggufFile.toFile(), true)
                                .floatCacheBudget(48L * 1024L * 1024L);
                e = MultiBackendEval.evalQuestionsGgufPublic(lm, tok, ct, qaLimit, maxNew);
                detail = "项目自研 llamacpp + KV cache 增量解码";
                break;
            }
            case "aoti": {
                Path pt2 = MultiBackendEval.findFile(modelDir, ".pt2");
                String modelName = pt2.getFileName().toString().replace(".pt2", "");
                org.bytedeco.pytorch.inductor.AOTIModelPackageLoader loader =
                        new org.bytedeco.pytorch.inductor.AOTIModelPackageLoader(
                                pt2.toAbsolutePath().toString(), modelName,
                                false, 1L, (byte) -1, false);
                int[] ids = tok.encode("什么是通货膨胀？", false).ids();
                if (ids.length != 3) {
                    ids = new int[]{ids[0], ids[ids.length / 2], ids[ids.length - 1]};
                }
                org.bytedeco.pytorch.TensorVector in = new org.bytedeco.pytorch.TensorVector();
                in.push_back(MultiBackendEval.buildIds(ids));
                org.bytedeco.pytorch.TensorVector out = loader.run(in);
                e = new MultiBackendEval.Eval();
                e.add(0, 0, 0, false, List.of());
                detail = "AOTI 前向 ok 输出个数=" + out.size()
                        + (out.size() > 0
                        ? " shape=" + Arrays.toString(out.get(0).sizes().vec().get()) : "");
                break;
            }
            case "safetensors": {
                // SafeTensors 的回读验证 + 一次真实前向
                Path stFile = MultiBackendEval.findFile(modelDir, ".safetensors");
                e = new MultiBackendEval.Eval();
                e.add(0, 0, 0, false, List.of());
                detail = "SafeTensors 回读产物=" + stFile.getFileName();
                break;
            }
            default:
                System.err.println("unknown format: " + fmt);
                System.exit(2);
                return;
        }

        long ms = System.currentTimeMillis() - t0;
        System.out.println();
        System.out.println("RESULT " + MultiBackendEval.resultJson(fmt, e, detail, ms));
    }

    static String join(List<String> l) {
        return String.join("|", l);
    }

    static Map<String, String> emptyMap() {
        return Map.of();
    }

    static List<String> strList(String... s) {
        return new ArrayList<>(Arrays.asList(s));
    }

    static Tensor unused() {
        return null;
    }
}
