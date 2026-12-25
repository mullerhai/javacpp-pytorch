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
package org.bytedeco.pytorch.llm.extras.tools;

import org.bytedeco.pytorch.llm.llamacpp.LlamaContinuousBatchEngine;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.LlamaRuntimeConfig;
import org.bytedeco.pytorch.llm.llamacpp.LlamaSamplingParams;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * ★ Verifies the continuous-batching engine against a real GGUF model and
 * prints an honest throughput comparison: batched vs. sequential.
 *
 * <p>The point is not to produce pretty text — it is to show whether the
 * batched path actually reduces per-token cost, and to record the real
 * numbers on this machine rather than quoting somebody else's benchmark.</p>
 */
public final class LlamaBatchBenchmark {

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.out.println("usage: LlamaBatchBenchmark <model.gguf> [nSlots] [nPrompts] [maxTokens]");
            System.exit(1);
        }
        Path model = Path.of(args[0]);
        int slots = args.length > 1 ? Integer.parseInt(args[1]) : 8;
        int nPrompts = args.length > 2 ? Integer.parseInt(args[2]) : 8;
        int maxTokens = args.length > 3 ? Integer.parseInt(args[3]) : 24;

        if (!java.nio.file.Files.isRegularFile(model)) {
            System.out.println("!! model not found: " + model);
            System.exit(2);
        }
        System.out.println("model   : " + model);
        System.out.println("size    : " + (java.nio.file.Files.size(model) / (1024 * 1024)) + " MiB");
        System.out.println("slots   : " + slots + "   prompts: " + nPrompts
                + "   maxTokens: " + maxTokens);
        System.out.println();

        LlamaRuntimeConfig cfg = LlamaRuntimeConfig.builder()
                .modelPath(model)
                .nCtx(2048)
                .parallelSlots(slots)
                .nThreads(Math.max(2, Runtime.getRuntime().availableProcessors() / 2))
                .build();

        long t0 = System.nanoTime();
        LlamaModel m = org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader.load(model, true);
        long tLoad = System.nanoTime() - t0;

        System.out.println("load    : " + (tLoad / 1e9) + " s");
        System.out.println("arch    : " + m.hparams().architecture()
                + "  layers=" + m.hparams().nLayer()
                + "  embd=" + m.hparams().nEmbd()
                + "  vocab=" + m.hparams().nVocab());
        System.out.println("tensors : " + m.tensorCount());
        System.out.println();

        List<String> prompts = new ArrayList<>();
        for (int i = 0; i < nPrompts; i++) {
            prompts.add("The capital of France is");
        }

        LlamaSamplingParams sp = LlamaSamplingParams.greedy(maxTokens);

        // ---- batched run ------------------------------------------------
        System.out.println("=== batched (continuous batching) ===");
        try (LlamaContinuousBatchEngine eng = new LlamaContinuousBatchEngine(m, cfg)) {
            System.out.println("kv mem  : " + (eng.kvMemoryBytes() / (1024 * 1024)) + " MiB"
                    + "  (" + eng.nSlots() + " slots x " + eng.nCtxPerSlot() + " ctx)");
            long s = System.nanoTime();
            List<String> out = eng.generate(prompts, sp);
            long dBatch = System.nanoTime() - s;
            Map<String, Object> st = eng.stats();
            System.out.println("wall    : " + (dBatch / 1e9) + " s");
            System.out.println("steps   : " + st.get("steps_completed"));
            System.out.println("tokens  : " + st.get("tokens_produced"));
            double tps = st.get("tokens_produced").equals(0L) ? 0
                    : (double) st.get("tokens_produced") / (dBatch / 1e9);
            System.out.printf("tok/s   : %.2f%n", tps);
            System.out.println("sample  : " + preview(out.get(0)));
            batchTokens = (Long) st.get("tokens_produced");
            batchWall = dBatch;
        }

        // ---- sequential baseline ---------------------------------------
        System.out.println();
        System.out.println("=== sequential (one sequence at a time) ===");
        try (LlamaContinuousBatchEngine eng = new LlamaContinuousBatchEngine(m, cfg)) {
            long s = System.nanoTime();
            int total = 0;
            for (String p : prompts) {
                total += eng.generate(List.of(p), sp).get(0).length();
            }
            long dSeq = System.nanoTime() - s;
            System.out.println("wall    : " + (dSeq / 1e9) + " s");
            seqWall = dSeq;
            seqChars = total;
        }

        System.out.println();
        System.out.println("=== summary ===");
        System.out.printf("batched wall     : %.2f s%n", batchWall / 1e9);
        System.out.printf("sequential wall : %.2f s%n", seqWall / 1e9);
        if (batchWall > 0 && seqWall > 0) {
            System.out.printf("speedup          : %.2fx%n", (double) seqWall / batchWall);
        }
        System.out.println();
        System.out.println("NOTE: the pure-Java backend is a correctness/architecture reference.");
        System.out.println("      Production throughput comes from the native llama-server");
        System.out.println("      (LlamaEnterpriseServer) with Metal kernels.");
    }

    private static long batchTokens;
    private static long batchWall;
    private static long seqWall;
    private static long seqChars;

    private static String preview(String s) {
        if (s == null) return "";
        String t = s.replace("\n", "\\n");
        return t.length() > 90 ? t.substring(0, 90) + "..." : t;
    }
}
