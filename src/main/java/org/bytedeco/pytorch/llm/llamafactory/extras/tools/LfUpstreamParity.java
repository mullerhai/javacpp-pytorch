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
import org.bytedeco.pytorch.llm.llamafactory.data.SegmentTextEncoder;
import org.bytedeco.pytorch.llm.llamafactory.data.template.Template;
import org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry;
import org.bytedeco.pytorch.llm.llamafactory.hparams.DataArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * ★ The LF-15 / LF-16 / LF-17 regression checks against upstream
 * LLaMA-Factory 0.9.5.
 *
 * <h2>What each check pins down</h2>
 * <ul>
 *   <li><b>LF-15 — the role marker belongs to the prompt.</b> Upstream
 *       renders a turn through slots:
 *       {@code format_user = ["user\n{content}\nassistant\n"]} and
 *       {@code format_assistant = ["{content}\n"]}. The generation prefix
 *       therefore sits in the <b>user</b> slot and is masked out of the
 *       loss. The first implementation put it in the supervised assistant
 *       segment, so the multi-turn path trained the model to emit the
 *       literal string {@code "assistant\n"} before every answer — and
 *       disagreed with the single-turn path, which masks the same
 *       prefix.</li>
 *   <li><b>LF-16 — the eos convention follows the template.</b> Upstream
 *       appends the end-of-turn token only for the {@code efficient_eos}
 *       family. The {@code replace_eos} family ({@code qwen2_vl}) already
 *       carries the token inside the rendered text, so appending another one
 *       teaches the model to emit two end-of-turn tokens.</li>
 *   <li><b>LF-17 — the checkpoint's real tokenizer is used.</b> The
 *       byte-level fallback produces ids in the range 0–255, which bear no
 *       relation to a real model's vocabulary: the run would train on
 *       noise, with a loss that barely moves and no error to explain
 *       it.</li>
 * </ul>
 *
 * <pre>{@code
 * java ... LfUpstreamParity --model-dir <qwen2.5-vl dir> \
 *                         [--dataset-dir <dir> --dataset <name>]
 * }</pre>
 */
public final class LfUpstreamParity {

    private LfUpstreamParity() {}

    private static int checks;
    private static int failures;

    private static void check(boolean ok, String what) {
        checks++;
        System.out.println((ok ? "  OK   " : "  FAIL ") + what);
        if (!ok) failures++;
    }

    public static void main(String[] argv) throws IOException {
        Path modelDir = null;
        Path datasetDir = null;
        String dataset = "invoice_sft";
        for (int i = 0; i < argv.length; i++) {
            switch (argv[i]) {
                case "--model-dir" -> modelDir = Path.of(argv[++i]);
                case "--dataset-dir" -> datasetDir = Path.of(argv[++i]);
                case "--dataset" -> dataset = argv[++i];
                default -> { }
            }
        }
        System.out.println("== LF-15/16/17 上游对齐回归 ==");
        System.out.println();

        verifyMaskBoundary();
        verifySingleTurnAgreesWithMultiTurn();
        if (modelDir != null && Files.isDirectory(modelDir)) {
            verifyEosConvention(modelDir);
            verifyRealTokenizer(modelDir, datasetDir, dataset);
        } else {
            System.out.println("[3][4] 跳过：未提供 --model-dir");
        }

        System.out.println();
        System.out.println(checks + " 项检查，" + failures + " 项失败");
        System.exit(failures == 0 ? 0 : 1);
    }

    // =====================================================================
    //  LF-15: the role marker must not be a supervised target
    // =====================================================================

    private static void verifyMaskBoundary() {
        System.out.println("[1] LF-15 角色标记属于 prompt（不被监督）");
        Template template = TemplateRegistry.getOrDefault("qwen2_vl");

        List<Template.Message> msgs = List.of(
                new Template.Message("user", "第一问"),
                new Template.Message("assistant", "第一答"),
                new Template.Message("user", "第二问"),
                new Template.Message("assistant", "第二答"));

        List<Template.Segment> segs = template.encodeSegments(msgs, "SYS", false);

        // The assistant role marker must live in an unsupervised segment.
        boolean markerSupervised = false;
        int markerSegments = 0;
        for (Template.Segment s : segs) {
            if (s.text() != null && s.text().contains("<|im_start|>assistant")) {
                markerSegments++;
                if (s.supervised()) markerSupervised = true;
            }
        }
        check(markerSegments == 2,
                "两个 assistant 轮各有一个角色标记段（实际 " + markerSegments + "）");
        check(!markerSupervised, "角色标记所在的段不被监督（上游 format_user 语义）");

        // The supervised segments must carry the answer content only.
        int supervised = 0;
        for (Template.Segment s : segs) {
            if (s.supervised() && !s.isEmpty()) supervised++;
        }
        check(supervised == 2, "监督段数 = assistant 轮数 = 2（实际 " + supervised + "）");

        // The answers themselves must be supervised.
        boolean answerSupervised = false;
        for (Template.Segment s : segs) {
            if (s.supervised() && s.text() != null && s.text().contains("第一答")) {
                answerSupervised = true;
            }
        }
        check(answerSupervised, "assistant 的内容被监督");
    }

    // =====================================================================
    //  LF-15: the single-turn and multi-turn paths must agree
    // =====================================================================

    private static void verifySingleTurnAgreesWithMultiTurn() {
        System.out.println();
        System.out.println("[2] LF-15 单轮路径与多轮路径的掩码边界一致");
        Template template = TemplateRegistry.getOrDefault("qwen2_vl");

        List<Template.Message> one = List.of(
                new Template.Message("user", "问"),
                new Template.Message("assistant", "答"));

        // The single-turn path: the prefix is appended to the prompt, so it
        // is masked.
        String[] pair = template.encodeSupervised(one, "SYS");
        check(pair[0].endsWith("<|im_start|>assistant\n"),
                "单轮 prompt 以 assistant 前缀结尾（该前缀被掩码）");
        check(!pair[1].contains("<|im_start|>assistant"),
                "单轮 response 不含角色标记");

        // The multi-turn path must produce the same byte sequence for the
        // very same turn, and the same supervision boundary.
        List<Template.Segment> segs = template.encodeSegments(one, "SYS", false);
        StringBuilder rebuilt = new StringBuilder();
        int supervisedChars = 0;
        for (Template.Segment s : segs) {
            rebuilt.append(s.text());
            if (s.supervised()) supervisedChars += s.text().length();
        }
        check(rebuilt.toString().equals(pair[0] + pair[1]),
                "多轮渲染与单轮渲染的字节完全一致");

        // The supervised span must equal the response span.
        String supervisedText = "";
        for (Template.Segment s : segs) {
            if (s.supervised() && !s.isEmpty()) supervisedText += s.text();
        }
        check(supervisedText.equals(pair[1]),
                "多轮监督内容 == 单轮 response（实际 \""
                        + supervisedText + "\" vs \"" + pair[1] + "\"）");
    }

    // =====================================================================
    //  LF-16: the eos convention follows the template
    // =====================================================================

    private static void verifyEosConvention(Path modelDir) throws IOException {
        System.out.println();
        System.out.println("[3] LF-16 EOS 注入遵循模板约定");

        Template qwen2vl = TemplateRegistry.getOrDefault("qwen2_vl");
        Template qwen = TemplateRegistry.getOrDefault("qwen");

        // The qwen2_vl template carries its own eos inside the rendered
        // text, so no extra token may be appended.
        SegmentTextEncoder vlEnc = SegmentTextEncoder.fromModelDir(modelDir, qwen2vl);
        SegmentTextEncoder qwenEnc = SegmentTextEncoder.fromModelDir(modelDir, qwen);

        List<Template.Segment> segs = List.of(
                new Template.Segment("<|im_start|>assistant\n答案<|im_end|>\n", true));

        long[] vlIds = idsOf(vlEnc.encodeSegments(segs, 4096));
        long[] qwenIds = idsOf(qwenEnc.encodeSegments(segs, 4096));

        int eosId = (int) vlEnc.tokenizer().tokenToId("<|im_end|>");
        check(eosId >= 0, "找到 <|im_end|> 的 id = " + eosId);

        int vlEos = countId(vlIds, eosId);
        int qwenEos = countId(qwenIds, eosId);
        check(vlEos == 1,
                "qwen2_vl（replace_eos 家族）：序列里只有 1 个 eos（实际 " + vlEos + "）");
        check(qwenEos == 2,
                "qwen（efficient_eos 家族）：渲染 1 个 + 追加 1 个 = 2（实际 " + qwenEos + "）");
    }

    // =====================================================================
    //  LF-17: the checkpoint's real tokenizer is used
    // =====================================================================

    private static void verifyRealTokenizer(Path modelDir, Path datasetDir, String dataset)
            throws IOException {
        System.out.println();
        System.out.println("[4] LF-17 使用检查点真实分词器");

        DataArgs dataArgs = DataArgs.builder()
                .template("qwen2_vl")
                .cutoffLen(4096)
                .build();

        DatasetBuilder real = DatasetBuilder.fromModel(dataArgs, Stage.SFT, modelDir);
        DatasetBuilder fake = DatasetBuilder.from(dataArgs, Stage.SFT);

        // A short synthetic conversation is enough to compare the id ranges.
        List<Map<String, Object>> rows = new ArrayList<>();
        rows.add(Map.of("messages", List.of(
                Map.of("role", "user", "content", "抽取发票抬头"),
                Map.of("role", "assistant", "content", "{\"invoice_no\":\"12345\"}"))));

        Map<String, Object> realFeat = real.buildFeatures(rows).get(0);
        Map<String, Object> fakeFeat = fake.buildFeatures(rows).get(0);

        long[] realIds = (long[]) realFeat.get("input_ids");
        long[] fakeIds = (long[]) fakeFeat.get("input_ids");

        check(realIds.length > 0, "真实分词器产出 " + realIds.length + " 个 token");
        check(fakeIds.length > 0, "字节级分词器产出 " + fakeIds.length + " 个 token");

        int realMax = 0;
        for (long v : realIds) realMax = Math.max(realMax, (int) v);
        check(realMax > 1000,
                "真实 token id 落在检查点词表范围内（max = " + realMax + "）");

        int fakeMax = 0;
        for (long v : fakeIds) fakeMax = Math.max(fakeMax, (int) v);
        check(fakeMax <= 255,
                "字节级 token id 最大只有 " + fakeMax + "（与真实词表完全无关）");
        check(realIds.length != fakeIds.length || realMax != fakeMax,
                "两条路径的 token 序列确实不同（真实分词器确实被接上了）");
    }

    // =====================================================================
    //  Helpers
    // =====================================================================

    private static long[] idsOf(Map<String, Object> feat) {
        return (long[]) feat.get("input_ids");
    }

    private static int countId(long[] ids, long id) {
        int n = 0;
        for (long v : ids) if (v == id) n++;
        return n;
    }
}
