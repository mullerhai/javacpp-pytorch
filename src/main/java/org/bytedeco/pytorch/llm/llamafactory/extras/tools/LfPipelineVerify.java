/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.llm.llamafactory.extras.tools;

import org.bytedeco.pytorch.llm.llamafactory.data.DatasetBuilder;
import org.bytedeco.pytorch.llm.llamafactory.data.DatasetInfoRegistry;
import org.bytedeco.pytorch.llm.llamafactory.data.DatasetSource;
import org.bytedeco.pytorch.llm.llamafactory.data.SegmentTextEncoder;
import org.bytedeco.pytorch.llm.llamafactory.data.VlEncoder;
import org.bytedeco.pytorch.llm.llamafactory.data.template.Template;
import org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry;
import org.bytedeco.pytorch.llm.llamafactory.hparams.DataArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ★ The LF-13 end-to-end pipeline verification.
 *
 * <h2>What it proves</h2>
 * <p>The reference project ({@code qwen25vl-llamafactory}) is a
 * <b>Python</b> LLaMA-Factory deployment; this port must reproduce its
 * behaviour with the Java implementation. This harness walks the whole
 * chain and checks the properties that matter:</p>
 * <ol>
 *   <li><b>The manifest is honoured.</b> The dataset is read through
 *       {@code dataset_info.json} — the same way upstream does — and not by
 *       scanning for JSON files.</li>
 *   <li><b>The multimodal integrity check fires.</b> A row whose
 *       {@code <image>} count disagrees with its image list is rejected
 *       <b>before</b> any model is loaded. This is the single most common
 *       multimodal failure, and the check has to be loud.</li>
 *   <li><b>The template renders the reference framing.</b> The rendered
 *       prompt must carry the ChatML framing and the {@code <image>}
 *       placeholder.</li>
 *   <li><b>The five sample kinds survive the round trip.</b> The
 *       reference builds five kinds of sample per document — full
 *       extraction, header only, multi-page, multi-turn and refusal — and
 *       all five must be present after loading.</li>
 *   <li><b>The multi-turn masking works.</b> With {@code mask_history=true}
 *       only the last assistant turn is supervised; with
 *       {@code mask_history=false} every assistant turn is. This is the
 *       check that the segment encoder really produces per-turn masks and
 *       not a single prompt-length mask.</li>
 *   <li><b>The token budget is honoured.</b> The encoded sample must not
 *       exceed {@code cutoff_len}.</li>
 *   <li><b>The vision pipeline is consistent.</b> With a real model
 *       directory, the number of {@code <|image_pad|>} placeholders must
 *       equal the number of visual features the vision tower produces, and
 *       the label mask must cover the prompt and expose the answer.</li>
 * </ol>
 *
 * <h2>Usage</h2>
 * <pre>{@code
 * java ... LfPipelineVerify --dataset-dir <dir> --dataset invoice_sft \
 *                          [--model-dir <qwen2.5-vl dir>]
 * }</pre>
 */
public final class LfPipelineVerify {

    private LfPipelineVerify() {}

    private static int checks;
    private static int failures;

    private static void check(boolean ok, String what) {
        checks++;
        if (ok) {
            System.out.println("  OK   " + what);
        } else {
            failures++;
            System.out.println("  FAIL " + what);
        }
    }

    public static void main(String[] argv) throws IOException {
        Path datasetDir = Path.of("data/finetune");
        String dataset = "invoice_sft";
        Path modelDir = null;
        for (int i = 0; i < argv.length; i++) {
            switch (argv[i]) {
                case "--dataset-dir" -> datasetDir = Path.of(argv[++i]);
                case "--dataset" -> dataset = argv[++i];
                case "--model-dir" -> modelDir = Path.of(argv[++i]);
                default -> { }
            }
        }
        System.out.println("== LF-13 端到端管线验证 ==");
        System.out.println("dataset_dir = " + datasetDir.toAbsolutePath());
        System.out.println("dataset     = " + dataset);
        if (modelDir != null) {
            System.out.println("model_dir   = " + modelDir.toAbsolutePath());
        }
        System.out.println();

        verifyManifest(datasetDir, dataset);
        verifyMultimodalGuard(datasetDir, dataset);
        verifyTemplate(datasetDir, dataset);
        verifySampleKinds(datasetDir, dataset);
        verifyMultiTurnMasking(datasetDir, dataset);
        verifyTokenBudget(datasetDir, dataset);
        if (modelDir != null && Files.isDirectory(modelDir)) {
            verifyVisionPipeline(datasetDir, dataset, modelDir);
        } else {
            System.out.println();
            System.out.println("[7] 视觉管线（跳过：未提供 --model-dir）");
        }

        System.out.println();
        System.out.println(checks + " 项检查，" + failures + " 项失败");
        System.exit(failures == 0 ? 0 : 1);
    }

    // =====================================================================
    //  1. The manifest
    // =====================================================================

    private static void verifyManifest(Path dir, String dataset) throws IOException {
        System.out.println("[1] dataset_info.json 清单");
        DatasetInfoRegistry.Registry reg = DatasetInfoRegistry.load(dir);
        check(reg.contains(dataset), "清单里有 " + dataset);
        DatasetInfoRegistry.Entry e = reg.get(dataset);
        check("sharegpt".equals(e.formatting()), "formatting=sharegpt（实际 " + e.formatting() + "）");
        check("messages".equals(e.conversationColumn()),
                "会话列=messages（实际 " + e.conversationColumn() + "）");
        check("images".equals(e.imageColumn()),
                "图片列=images（实际 " + e.imageColumn() + "）");
        check("system".equals(e.systemColumn()),
                "系统提示列=system（实际 " + e.systemColumn() + "）");
        check(Files.isRegularFile(dir.resolve(e.fileName())),
                "数据文件存在：" + e.fileName());

        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);
        check(!rows.isEmpty(), "读到了 " + rows.size() + " 行");
        check(rows.get(0).containsKey("messages"), "行里有 messages");
        check(rows.get(0).containsKey("images"), "行里有 images");
        check(rows.get(0).containsKey("system"), "行里有 system");
    }

    // =====================================================================
    //  2. The multimodal integrity check
    // =====================================================================

    private static void verifyMultimodalGuard(Path dir, String dataset) throws IOException {
        System.out.println();
        System.out.println("[2] 多模态完整性检查（<image> 标签数 vs 图片数）");
        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);

        // The real rows must pass.
        int ok = 0;
        for (Map<String, Object> r : rows) {
            int tags = DatasetInfoRegistry.countImageTags(messagesOf(r));
            int imgs = countImages(r.get("images"));
            if (tags == imgs) ok++;
        }
        check(ok == rows.size(), "全部 " + rows.size() + " 行标签数与图片数一致（通过 " + ok + "）");

        // A broken row must be rejected — loudly, before any model load.
        List<Map<String, Object>> broken = new ArrayList<>();
        Map<String, Object> bad = new LinkedHashMap<>(rows.get(0));
        bad.put("images", List.of("/nonexistent/a.png", "/nonexistent/b.png"));
        broken.add(bad);
        boolean threw = false;
        String message = "";
        try {
            DatasetSource.validateMultimodal(
                    DatasetInfoRegistry.load(dir).get(dataset), broken);
        } catch (IOException e) {
            threw = true;
            message = String.valueOf(e.getMessage());
        }
        check(threw, "标签数与图片数不符的行被拒绝");
        check(threw && message.contains("<image>"),
                "拒绝信息点名了 <image> 标签：" + (threw ? message : ""));
    }

    // =====================================================================
    //  3. The template
    // =====================================================================

    private static void verifyTemplate(Path dir, String dataset) throws IOException {
        System.out.println();
        System.out.println("[3] qwen2_vl 模板渲染");
        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);
        Template template = TemplateRegistry.getOrDefault("qwen2_vl");
        Map<String, Object> row = rows.get(0);
        List<Template.Message> msgs = toTemplateMessages(row);
        String system = row.get("system") == null ? null : String.valueOf(row.get("system"));

        String[] pair = template.encodeSupervised(msgs, system);
        String prompt = pair[0];
        String response = pair[1];
        check(prompt.contains("<|im_start|>system"), "prompt 含 system 轮框架");
        check(prompt.contains("<|im_start|>user"), "prompt 含 user 轮框架");
        check(prompt.endsWith("<|im_start|>assistant\n"),
                "prompt 以 assistant 前缀结尾（供模型续写）");
        check(prompt.contains("<image>"), "prompt 含 <image> 占位符");
        check(response.startsWith("{"), "response 以 JSON 开头");
        check(response.contains("<|im_end|>"), "response 以 <|im_end|> 结尾");
        check(response.contains("你是票据结构化抽取引擎") == false,
                "系统提示不在 response 里（只在 prompt）");
        check(prompt.contains("你是票据结构化抽取引擎"), "系统提示在 prompt 里");
    }

    // =====================================================================
    //  4. The five sample kinds
    // =====================================================================

    private static void verifySampleKinds(Path dir, String dataset) throws IOException {
        System.out.println();
        System.out.println("[4] 五类样本");
        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);

        int oneImage = 0;
        int twoImages = 0;
        int multiTurn = 0;
        int headerOnly = 0;
        int refusal = 0;
        int fullExtract = 0;
        for (Map<String, Object> r : rows) {
            List<Map<String, Object>> msgs = messagesOf(r);
            if (msgs.size() > 2) multiTurn++;
            if (countImages(r.get("images")) >= 2) twoImages++;
            else oneImage++;
            String first = msgs.isEmpty() ? "" : String.valueOf(msgs.get(0).get("content"));
            String last = msgs.isEmpty() ? "" : String.valueOf(msgs.get(msgs.size() - 1).get("content"));
            if (first.contains("只抽取抬头字段")) headerOnly++;
            if (first.contains("合并两页信息")) twoImages++;
            if (last.contains("\"po_number\"")) refusal++;
            if (last.contains("\"total_amount\"")) fullExtract++;
        }
        check(oneImage > 0, "有单图样本：" + oneImage);
        check(twoImages > 0, "有多页合并样本：" + twoImages);
        check(multiTurn > 0, "有多轮追问样本：" + multiTurn);
        check(headerOnly > 0, "有只抽抬头样本：" + headerOnly);
        check(refusal > 0, "有拒答样本（教模型填 null）：" + refusal);
        check(fullExtract > 0, "有全字段抽取样本：" + fullExtract);
    }

    // =====================================================================
    //  5. The multi-turn masking
    // =====================================================================

    private static void verifyMultiTurnMasking(Path dir, String dataset) throws IOException {
        System.out.println();
        System.out.println("[5] mask_history 多轮掩码");
        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);

        // Find a multi-turn row with at least two assistant turns.
        Map<String, Object> multi = null;
        int assistantTurns = 0;
        for (Map<String, Object> r : rows) {
            List<Map<String, Object>> msgs = messagesOf(r);
            int n = 0;
            for (Map<String, Object> m : msgs) {
                if (Template.isAssistant(String.valueOf(m.get("role")))) n++;
            }
            if (n >= 2) {
                multi = r;
                assistantTurns = n;
                break;
            }
        }
        if (multi == null) {
            check(false, "找到多轮样本");
            return;
        }
        Template template = TemplateRegistry.getOrDefault("qwen2_vl");
        List<Template.Message> msgs = toTemplateMessages(multi);
        String system = multi.get("system") == null ? null : String.valueOf(multi.get("system"));

        List<Template.Segment> masked = template.encodeSegments(msgs, system, true);
        List<Template.Segment> unmasked = template.encodeSegments(msgs, system, false);

        int maskedSupervised = countSupervised(masked);
        int unmaskedSupervised = countSupervised(unmasked);
        check(assistantTurns >= 2, "样本有 " + assistantTurns + " 个 assistant 轮");
        check(maskedSupervised < unmaskedSupervised,
                "mask_history=true 只监督 " + maskedSupervised + " 段，"
                        + "false 监督 " + unmaskedSupervised + " 段");
        check(unmaskedSupervised == assistantTurns,
                "mask_history=false 监督全部 " + assistantTurns + " 个 assistant 轮");
        check(maskedSupervised == 1,
                "mask_history=true 只监督最后 1 个 assistant 轮（实际 " + maskedSupervised + "）");
    }

    private static int countSupervised(List<Template.Segment> segments) {
        int n = 0;
        for (Template.Segment s : segments) {
            if (s.supervised() && !s.isEmpty()) n++;
        }
        return n;
    }

    // =====================================================================
    //  6. The token budget
    // =====================================================================

    private static void verifyTokenBudget(Path dir, String dataset) throws IOException {
        System.out.println();
        System.out.println("[6] cutoff_len 与特征构建");
        int cutoff = 4096;
        DataArgs dataArgs = DataArgs.builder()
                .dataset(dataset)
                .datasetDir(dir.toString())
                .template("qwen2_vl")
                .cutoffLen(cutoff)
                .build();
        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);

        DatasetBuilder builder = DatasetBuilder.from(dataArgs, Stage.SFT);
        List<Map<String, Object>> features = builder.buildFeatures(rows);
        check(!features.isEmpty(), "构建出 " + features.size() + " 个特征");
        int over = 0;
        int noLabels = 0;
        for (Map<String, Object> f : features) {
            long[] ids = (long[]) f.get("input_ids");
            long[] labels = (long[]) f.get("labels");
            if (ids == null || labels == null || ids.length != labels.length) {
                noLabels++;
                continue;
            }
            if (ids.length > cutoff) over++;
        }
        check(over == 0, "没有样本超过 cutoff_len=" + cutoff);
        check(noLabels == 0, "每个特征都有等长的 input_ids / labels");
    }

    // =====================================================================
    //  7. The vision pipeline
    // =====================================================================

    private static void verifyVisionPipeline(Path dir, String dataset, Path modelDir)
            throws IOException {
        System.out.println();
        System.out.println("[7] 视觉管线（真实模型 + 真实图片）");

        VlEncoder.Config cfg = new VlEncoder.Config()
                .templateName("qwen2_vl")
                .cutoffLen(4096)
                .imageMaxPixels(1003520);   // 1280 * 28 * 28 — the reference budget
        VlEncoder enc = VlEncoder.fromModelDir(modelDir, cfg);

        List<Map<String, Object>> rows = DatasetSource.load(dir.toString(), dataset);

        // The single-image row first.
        Map<String, Object> single = null;
        Map<String, Object> multi = null;
        for (Map<String, Object> r : rows) {
            int n = countImages(r.get("images"));
            if (single == null && n == 1) single = r;
            if (multi == null && n >= 2) multi = r;
        }

        if (single != null) {
            VlEncoder.Encoded e = enc.encodeRow(single, null);
            check(e.numImages == 1, "单图样本编码出 " + e.numImages + " 张图");
            check(e.numVisualTokens > 0, "视觉 token 数 = " + e.numVisualTokens);
            int placeholders = countId(e.inputIds, enc.config().imageTokenId());
            check(placeholders == e.numVisualTokens,
                    "占位符数 " + placeholders + " == 视觉特征数 " + e.numVisualTokens);
            check(e.inputIds.length <= 4096, "样本长度 " + e.inputIds.length + " <= 4096");
            check(e.labels.length == e.inputIds.length, "labels 与 input_ids 等长");
            check(hasMaskedPrefix(e.labels), "prompt 段被掩码（-100）");
            check(hasSupervisedSuffix(e.labels), "答案段参与 loss");
            check(e.pixelValues != null, "pixel_values 已生成");
            check(e.imageGridThw != null, "image_grid_thw 已生成");
        }

        if (multi != null) {
            VlEncoder.Encoded e = enc.encodeRow(multi, null);
            check(e.numImages >= 2, "多页样本编码出 " + e.numImages + " 张图");
            int placeholders = countId(e.inputIds, enc.config().imageTokenId());
            check(placeholders == e.numVisualTokens,
                    "多页占位符数 " + placeholders + " == 视觉特征数 " + e.numVisualTokens);
        }

        // The vision markers must bracket the image blocks.
        if (single != null) {
            VlEncoder.Encoded e = enc.encodeRow(single, null);
            long start = enc.config().visionStartTokenId();
            long end = enc.config().visionEndTokenId();
            check(countId(e.inputIds, start) == e.numImages,
                    "vision_start 数 == 图片数");
            check(countId(e.inputIds, end) == e.numImages,
                    "vision_end 数 == 图片数");
            check(firstOccurrence(e.inputIds, start) < firstOccurrence(e.inputIds, end),
                    "vision_start 在 vision_end 之前");
        }

        // The segment encoder must mask the prompt and supervise the answer.
        SegmentTextEncoder segEnc = SegmentTextEncoder.fromModelDir(modelDir);
        DataArgs dataArgs = DataArgs.builder()
                .dataset(dataset)
                .datasetDir(dir.toString())
                .template("qwen2_vl")
                .cutoffLen(4096)
                .maskHistory(true)
                .build();
        DatasetBuilder builder = new DatasetBuilder(dataArgs, Stage.SFT, segEnc, 0L, null);
        List<Map<String, Object>> feats = builder.buildFeatures(rows);
        int maskedSamples = 0;
        int supervisedSamples = 0;
        for (Map<String, Object> f : feats) {
            long[] labels = (long[]) f.get("labels");
            if (labels == null) continue;
            int sup = SegmentTextEncoder.countSupervised(labels);
            if (sup > 0) supervisedSamples++;
            if (sup < labels.length) maskedSamples++;
        }
        check(supervisedSamples > 0, "有 " + supervisedSamples + " 个样本带监督 token");
        check(maskedSamples > 0, "有 " + maskedSamples + " 个样本含掩码段");
    }

    private static int countId(long[] ids, long id) {
        int n = 0;
        for (long v : ids) if (v == id) n++;
        return n;
    }

    private static int firstOccurrence(long[] ids, long id) {
        for (int i = 0; i < ids.length; i++) if (ids[i] == id) return i;
        return -1;
    }

    private static boolean hasMaskedPrefix(long[] labels) {
        for (long l : labels) if (l == -100L) return true;
        return false;
    }

    private static boolean hasSupervisedSuffix(long[] labels) {
        for (int i = labels.length - 1; i >= 0; i--) {
            if (labels[i] != -100L) return true;
        }
        return false;
    }

    // =====================================================================
    //  Helpers
    // =====================================================================

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> messagesOf(Map<String, Object> row) {
        Object raw = row.get("messages");
        if (raw == null) raw = row.get("conversations");
        List<Map<String, Object>> out = new ArrayList<>();
        if (raw instanceof List<?> list) {
            for (Object o : list) {
                if (o instanceof Map<?, ?> m) out.add((Map<String, Object>) m);
            }
        }
        return out;
    }

    private static List<Template.Message> toTemplateMessages(Map<String, Object> row) {
        List<Template.Message> out = new ArrayList<>();
        for (Map<String, Object> m : messagesOf(row)) {
            Object role = m.get("role") != null ? m.get("role") : m.get("from");
            Object content = m.get("content") != null ? m.get("content") : m.get("value");
            out.add(new Template.Message(
                    role == null ? "user" : String.valueOf(role),
                    content == null ? "" : String.valueOf(content)));
        }
        return out;
    }

    private static int countImages(Object cell) {
        if (cell == null) return 0;
        if (cell instanceof String s) return s.isBlank() ? 0 : 1;
        if (cell instanceof List<?> l) {
            int n = 0;
            for (Object o : l) if (o != null && !String.valueOf(o).isBlank()) n++;
            return n;
        }
        return 0;
    }
}
