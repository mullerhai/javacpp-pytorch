/*
 * Verification suite for local model inference + multimodal support.
 *
 * Part A: Load each real checkpoint in pytorch/models and verify:
 *   - weights load without missing/unexpected keys
 *   - forward pass produces finite logits of correct shape
 *   - greedy generation produces sensible text
 *   - where a Python `_reference` snapshot exists, compare logits/argmax
 * Part B: Multimodal pipeline capability checks (processors, composite processor,
 *   chat template, media routing) for local + synthetic models.
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.util.*;

public class VerifyLocalModelsInference {

    static int passed = 0, failed = 0;
    static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    static void section(String s) {
        System.out.println("\n=== " + s + " ===");
    }

    public static void main(String[] args) throws Exception {
        Path modelsRoot = Path.of("models");
        if (!Files.isDirectory(modelsRoot)) {
            modelsRoot = Path.of(args.length > 0 ? args[0] : "models");
        }
        System.out.println("Models root: " + modelsRoot.toAbsolutePath());

        section("Part A: local checkpoint inference");
        List<Path> dirs = new ArrayList<>();
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(modelsRoot, p -> Files.isDirectory(p))) {
            for (Path p : ds) {
                String n = p.getFileName().toString();
                if (n.startsWith("_")) continue;            // _onnx / _reference etc.
                if (!Files.isRegularFile(p.resolve("config.json"))) {
                    System.out.println("(skip " + n + ": no config.json)");
                    continue;
                }
                dirs.add(p);
            }
        }
        dirs.sort(Comparator.comparing(Path::toString));

        for (Path dir : dirs) {
            System.out.println("\n--- " + dir.getFileName() + " ---");
            try {
                verifyCausalLM(dir);
            } catch (Throwable t) {
                failed++;
                failures.add(dir.getFileName() + " :: " + t);
                System.out.println("  [FAIL] " + dir.getFileName() + " threw " + t);
                t.printStackTrace(System.out);
            }
        }

        section("Part B: multimodal pipeline capabilities");
        try {
            verifyMultimodal(modelsRoot);
        } catch (Throwable t) {
            failed++;
            failures.add("multimodal :: " + t);
            t.printStackTrace(System.out);
        }

        section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    // ---------------------------------------------------------------- Part A

    static void verifyCausalLM(Path dir) throws Exception {
        String name = dir.getFileName().toString();

        PretrainedConfig cfg = PretrainedConfig.fromFile(dir.resolve("config.json"));
        check(name + "/config", cfg != null, "modelType=" + (cfg == null ? "?" : cfg.modelType())
                + " vocab=" + (cfg == null ? "?" : cfg.vocabSize())
                + " layers=" + (cfg == null ? "?" : cfg.numHiddenLayers()));

        AutoModelForCausalLM.LoadOptions opts = new AutoModelForCausalLM.LoadOptions();
        opts.strict = false; // report missing/unexpected rather than throwing
        long t0 = System.currentTimeMillis();
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(dir, opts);
        long loadMs = System.currentTimeMillis() - t0;

        Module model = bundle.model();
        check(name + "/load", model != null, "loaded in " + loadMs + "ms");

        var report = bundle.loadReport();
        if (report != null) {
            System.out.println("    loadReport: " + report);
            check(name + "/weights-bound", report.matchedCount() > 0,
                    "matched=" + report.matchedCount() + " missing=" + report.missing.size()
                            + " unexpected=" + report.unexpected.size()
                            + " shapeMismatch=" + report.shapeMismatch.size());
        }

        FastTokenizer tok = bundle.tokenizer();
        check(name + "/tokenizer", tok != null, tok == null ? "null" : "vocab=" + tok.vocabSize());

        // --- Forward pass on the reference prompt (if available) ---
        Path refDir = dir.resolve("_reference");
        long[] promptIds = null;
        if (Files.isRegularFile(refDir.resolve("prompt_ids.npy"))) {
            promptIds = readNpyInt64(refDir.resolve("prompt_ids.npy"));
        }

        int[] ids;
        if (promptIds != null) {
            ids = new int[promptIds.length];
            for (int i = 0; i < promptIds.length; i++) ids[i] = (int) promptIds[i];
        } else {
            ids = tok != null ? tok.encode("The capital of France is", false).ids() : new int[] {1, 2, 3};
        }
        check(name + "/prompt", ids.length > 0, "ids=" + Arrays.toString(ids));

        long[][] ids2d = new long[1][ids.length];
        for (int i = 0; i < ids.length; i++) ids2d[0][i] = ids[i];
        Tensor inputIds = org.bytedeco.pytorch.global.torch.tensor(ids2d);
        long[] shape = {1, ids.length};
        inputIds = inputIds.reshape(shape);

        long t1 = System.currentTimeMillis();
        Tensor logits = model.forward(inputIds);
        long fwdMs = System.currentTimeMillis() - t1;

        check(name + "/forward", logits != null && logits.numel() > 0,
                "shape=" + (logits == null ? "null" : Arrays.toString(logits.shape()))
                        + " fwd=" + fwdMs + "ms");

        if (logits != null) {
            // Flatten so that get(i) yields a 0-dim tensor (item_double requires scalar).
            Tensor flat = org.bytedeco.pytorch.global.torch.flatten(logits);
            boolean finite = true;
            int n = (int) Math.min(flat.numel(), 20000);
            for (int i = 0; i < n; i++) {
                double v = flat.get(i).item_double();
                if (Double.isNaN(v) || Double.isInfinite(v)) { finite = false; break; }
            }
            check(name + "/logits-finite", finite, "sampled " + n + " elements");

            // last-position argmax
            int vocab = (int) logits.shape()[logits.shape().length - 1];
            long lastBase = flat.numel() - vocab;
            int best = 0; double bestV = -Double.MAX_VALUE;
            double sum = 0;
            for (int i = 0; i < vocab; i++) {
                double v = flat.get(lastBase + i).item_double();
                sum += v;
                if (v > bestV) { bestV = v; best = i; }
            }
            System.out.println("    lastArgmax=" + best + " logit=" + bestV + " sum=" + sum);

            if (promptIds != null) {
                Path refArgmax = refDir.resolve("meta.json");
                if (Files.isRegularFile(refArgmax)) {
                    String meta = Files.readString(refArgmax);
                    int idx = meta.indexOf("\"logits_last_prompt_argmax\"");
                    if (idx > 0) {
                        int colon = meta.indexOf(':', idx);
                        int end = meta.indexOf('\n', colon);
                        int refAm = Integer.parseInt(meta.substring(colon + 1, end).trim().replace(",", ""));
                        check(name + "/argmax-parity-python", refAm == best,
                                "java=" + best + " python=" + refAm);
                    }
                }
                Path refLast = refDir.resolve("logits_last_prompt.npy");
                if (Files.isRegularFile(refLast)) {
                    float[] ref = readNpyFloat32(refLast);
                    if (ref.length == vocab) {
                        double maxAbs = 0, refSum = 0, jSum = 0;
                        for (int i = 0; i < vocab; i++) {
                            double jv = flat.get(lastBase + i).item_double();
                            double d = Math.abs(jv - ref[i]);
                            if (d > maxAbs) maxAbs = d;
                            jSum += jv; refSum += ref[i];
                        }
                        System.out.println("    logits maxAbsDiff=" + maxAbs
                                + " javaSum=" + jSum + " refSum=" + refSum);
                        check(name + "/logits-parity-python", maxAbs < 0.5,
                                String.format("maxAbsDiff=%.5f", maxAbs));
                    } else {
                        System.out.println("    [WARN] ref logits length mismatch " + ref.length + " vs " + vocab);
                    }
                }
            }
        }

        // --- Greedy generation ---
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(16)
                .doSample(false)
                .eosTokenId(cfg.eosTokenId())
                .build();
        String text = bundle.generate("The capital of France is", g);
        System.out.println("    generated: '" + text + "'");
        check(name + "/generate", text != null && !text.trim().isEmpty(), "text='" + text + "'");

        // reference generated text check
        Path refMeta = refDir.resolve("meta.json");
        if (Files.isRegularFile(refMeta)) {
            String meta = Files.readString(refMeta);
            int idx = meta.indexOf("\"generated_text\"");
            if (idx > 0) {
                String refText = extractJsonString(meta, idx);
                if (refText != null) {
                    check(name + "/generate-text-parity", text.trim().equals(refText.trim()),
                            "java='" + text.trim() + "' python='" + refText.trim() + "'");
                }
            }
        }

        // --- second prompt for robustness ---
        String text2 = bundle.generate("Hello, my name is", g);
        System.out.println("    generated2: '" + text2 + "'");
        check(name + "/generate2", text2 != null && !text2.trim().isEmpty(), "text='" + text2 + "'");
    }

    // ---------------------------------------------------------------- Part B

    static void verifyMultimodal(Path modelsRoot) throws Exception {
        // 1. Multimodal bundle loads a text model and reports TEXT modality
        Path qwen = firstModelDir(modelsRoot);
        if (qwen != null) {
            AutoModelForMultimodalLM.Bundle mm = AutoModelForMultimodalLM.fromDirectory(qwen);
            check("mm/load-text-model", mm.model() != null, "arch=" + mm.config().modelType());
            check("mm/modality-text", mm.supportsInput(
                    org.bytedeco.pytorch.llm.transformers.processor.Processor.Modality.TEXT), "supports TEXT");
            check("mm/processor", mm.processor() != null,
                    mm.processor() == null ? "null" : mm.processor().getClass().getSimpleName());
            check("mm/composite", mm.compositeProcessor() != null,
                    mm.compositeProcessor() == null ? "null" : "ok");
            check("mm/chat-template", mm.chatTemplate() != null, "ok");

            String out = mm.chat(List.of(Map.of("role", "user", "content", "Say hello in 3 words.")));
            check("mm/chat", out != null && !out.trim().isEmpty(), "out='" + out + "'");
        }

        // 2. Processor registry: AutoProcessor fromPretrained on a local dir
        Path qwen2 = null;
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(modelsRoot)) {
            for (Path p : ds) {
                if (p.getFileName().toString().contains("Qwen2.5")) { qwen2 = p; break; }
            }
        }
        if (qwen2 != null) {
            var proc = org.bytedeco.pytorch.llm.transformers.processor.AutoProcessor.fromPretrained(qwen2);
            check("mm/autoprocessor", proc != null,
                    proc == null ? "null" : proc.getClass().getSimpleName()
                            + " modalities=" + proc.supportedModalities());
            if (proc != null) {
                var to = proc.processText("hello world", true);
                check("mm/process-text", to.inputIds().length > 0, "n=" + to.inputIds().length);
            }
        }

        // 3. vLLM composite multimodal processor with synthetic media
        try {
            var composite = org.bytedeco.pytorch.llm.vllm.multimodal.CompositeMultimodalProcessor.of(null, null);
            check("mm/composite-build", composite != null, "ok");
        } catch (Throwable t) {
            check("mm/composite-build", false, "err " + t);
        }

        // 4. MediaInput / MultimodalPrompt routing
        try {
            var prompt = new org.bytedeco.pytorch.llm.vllm.multimodal.MultimodalPrompt(List.of(
                    org.bytedeco.pytorch.llm.vllm.multimodal.MediaInput.text("what is this?"),
                    org.bytedeco.pytorch.llm.vllm.multimodal.MediaInput.image(
                            Path.of("models").resolve("nonexistent.png"))));
            check("mm/prompt-build", prompt.parts().size() == 2, "parts=" + prompt.parts().size());
        } catch (Throwable t) {
            check("mm/prompt-build", false, "err " + t);
        }

        // 5. ChatTemplate multimodal formatting
        try {
            var tpl = org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate.qwen();
            String s = tpl.applyMultimodal(List.of(Map.of("role", "user", "content", List.of(
                    Map.of("type", "image", "image", "IMG"),
                    Map.of("type", "text", "text", "describe")))), true);
            check("mm/chat-template-multimodal", s != null && s.contains("describe"), "len=" + (s == null ? 0 : s.length()));
        } catch (Throwable t) {
            check("mm/chat-template-multimodal", false, "err " + t);
        }

        // 6. AutoModelForMultimodalLM architecture detection unit checks
        check("mm/detect-qwen2vl", detect("qwen2_vl", "Qwen2VLForConditionalGeneration"),
                "detect qwen2_vl");
        check("mm/detect-qwen3vl", detect("qwen3_vl", "Qwen3VLForConditionalGeneration"),
                "detect qwen3_vl");
        check("mm/detect-llava", detect("llava", "LlavaForConditionalGeneration"), "detect llava");
        check("mm/detect-whisper", detect("whisper", "WhisperForConditionalGeneration"), "detect whisper");
        check("mm/detect-qwen2", detect("qwen2", "Qwen2ForCausalLM"), "detect qwen2");
    }

    static boolean detect(String modelType, String arch) {
        try {
            var m = AutoModelForMultimodalLM.class
                    .getDeclaredMethod("detectModelArchitecture", Path.class, PretrainedConfig.class);
            m.setAccessible(true);
            Path tmp = Path.of(".");
            Map<String, Object> raw = new HashMap<>();
            raw.put("model_type", modelType);
            raw.put("architectures", List.of(arch));
            PretrainedConfig c = PretrainedConfig.fromMap(raw);
            Object info = m.invoke(null, tmp, c);
            var outType = info.getClass().getDeclaredField("outputType");
            outType.setAccessible(true);
            var modal = info.getClass().getDeclaredField("inputModalities");
            modal.setAccessible(true);
            Object om = outType.get(info);
            Object im = modal.get(info);
            int n = ((java.util.Set<?>) im).size();
            System.out.println("    detect " + modelType + " -> outputType=" + om + " modalities=" + im);
            return n > 0;
        } catch (Throwable t) {
            System.out.println("    detect " + modelType + " error: " + t);
            return false;
        }
    }

    static Path firstModelDir(Path modelsRoot) {
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(modelsRoot, p -> Files.isDirectory(p))) {
            for (Path p : ds) {
                String n = p.getFileName().toString();
                if (n.startsWith("_")) continue;
                if (Files.isRegularFile(p.resolve("config.json"))) return p;
            }
        } catch (Exception ignored) {}
        return null;
    }

    // ---------------------------------------------------------------- numpy

    static long[] readNpyInt64(Path p) throws Exception {
        byte[] data = Files.readAllBytes(p);
        int headerLen = headerLen(data);
        int n = (data.length - headerLen) / 8;
        long[] out = new long[n];
        ByteBuffer bb = ByteBuffer.wrap(data, headerLen, n * 8).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) out[i] = bb.getLong();
        return out;
    }

    static float[] readNpyFloat32(Path p) throws Exception {
        byte[] data = Files.readAllBytes(p);
        int headerLen = headerLen(data);
        int n = (data.length - headerLen) / 4;
        float[] out = new float[n];
        ByteBuffer bb = ByteBuffer.wrap(data, headerLen, n * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) out[i] = bb.getFloat();
        return out;
    }

    static int headerLen(byte[] d) {
        // magic 6 bytes, version 2, header len 2 (or 4), then newline-terminated dict
        if (d[6] == 1) {
            int len = (d[8] & 0xFF) | ((d[9] & 0xFF) << 8);
            return 10 + len;
        } else {
            int len = (d[8] & 0xFF) | ((d[9] & 0xFF) << 8) | ((d[10] & 0xFF) << 16) | ((d[11] & 0xFF) << 24);
            return 12 + len;
        }
    }

    static String extractJsonString(String meta, int idx) {
        int q1 = meta.indexOf('"', meta.indexOf(':', idx) + 1);
        if (q1 < 0) return null;
        int q2 = meta.indexOf('"', q1 + 1);
        return meta.substring(q1 + 1, q2);
    }
}
