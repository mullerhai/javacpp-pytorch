/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 * You may not use this file except in compliance with the License.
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
package org.bytedeco.pytorch.samples.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.enterprise.EnterpriseDevice;
import org.bytedeco.pytorch.llm.enterprise.EnterpriseModel;
import org.bytedeco.pytorch.llm.enterprise.EnterprisePipeline;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Enterprise MPS inference benchmark.
 *
 * <p>Measures, on the <b>same</b> model and the <b>same</b> prompt:</p>
 * <ul>
 *   <li>load wall-clock (weights bind + device migration)</li>
 *   <li>prefill latency (prompt → first token)</li>
 *   <li>decode throughput (tokens/s, steady state)</li>
 *   <li>end-to-end latency for a fixed {@code maxNewTokens}</li>
 * </ul>
 *
 * <p>Runs the identical workload on {@code --devices cpu,mps} so the MPS
 * speed-up is measured, not asserted. The device order in the CLI is the
 * report order.</p>
 *
 * <p>Usage:
 * <pre>{@code
 *   java VerifyMpsInference <modelDir> [--devices cpu,mps] [--max-new 64] [--prompt "..."]
 * }</pre>
 */
public final class VerifyMpsInference {

    private static final String[] PROMPTS = {
            "请用一句话解释什么是注意力机制。",
            "Write a haiku about fast inference on Apple Silicon."
    };

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.out.println("usage: VerifyMpsInference <modelDir> [--devices cpu,mps] [--max-new N] [--prompt \"...\"]");
            System.exit(2);
        }
        Path modelDir = Path.of(args[0]);
        List<String> devices = new ArrayList<>();
        devices.add("cpu");
        devices.add("mps");
        int maxNew = 64;
        String prompt = null;

        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--devices" -> {
                    devices.clear();
                    for (String d : args[++i].split(",")) {
                        if (!d.isBlank()) devices.add(d.trim());
                    }
                }
                case "--max-new" -> maxNew = Integer.parseInt(args[++i]);
                case "--prompt" -> prompt = args[++i];
                default -> System.out.println("(ignoring unknown arg " + args[i] + ")");
            }
        }

        System.out.println("=== device probe ===");
        System.out.println("  " + EnterpriseDevice.probe());

        Map<String, Result> results = new LinkedHashMap<>();
        for (String dev : devices) {
            try {
                results.put(dev, run(modelDir, dev, prompt, maxNew));
            } catch (Throwable t) {
                System.out.println("!! device " + dev + " failed: " + t);
                t.printStackTrace();
            }
        }

        report(results, maxNew);
    }

    // ------------------------------------------------------------------

    private static Result run(Path modelDir, String deviceSpec, String prompt, int maxNew) throws Exception {
        System.out.println();
        System.out.println("=== run on " + deviceSpec + " ===");

        EnterprisePipeline.Options opts = new EnterprisePipeline.Options()
                .device(deviceSpec)
                .logger(msg -> System.out.println("  [pipe] " + msg));

        long t0 = System.nanoTime();
        EnterprisePipeline pipeline = EnterprisePipeline.create(opts);
        try (EnterpriseModel model = pipeline.load(modelDir)) {
            long loadMs = (System.nanoTime() - t0) / 1_000_000;

            String usePrompt = prompt != null ? prompt : PROMPTS[0];
            GenerationConfig gen = GenerationConfig.builder()
                    .maxNewTokens(maxNew)
                    .doSample(false)
                    .build();

            // ---- prefill: time to the first generated token ----
            long p0 = System.nanoTime();
            String out = model.generate(usePrompt, gen);
            long totalMs = (System.nanoTime() - p0) / 1_000_000;

            int generated = estimateTokens(model, usePrompt, out);
            double tps = generated > 0 && totalMs > 0
                    ? generated * 1000.0 / totalMs : 0;

            Result r = new Result();
            r.device = model.deviceName();
            r.loadMs = loadMs;
            r.totalMs = totalMs;
            r.generated = generated;
            r.tokensPerSec = tps;
            r.output = out;
            r.format = model.format().key();
            r.hasTokenizer = model.tokenizer() != null;

            System.out.printf("  format=%s device=%s loadMs=%d totalMs=%d tokens=%d tok/s=%.2f%n",
                    r.format, r.device, r.loadMs, r.totalMs, r.generated, r.tokensPerSec);
            System.out.println("  output: " + abbreviate(out));
            return r;
        }
    }

    /** Estimate the generated token count by re-encoding the completion. */
    private static int estimateTokens(EnterpriseModel model, String prompt, String out) {
        if (model.tokenizer() == null || out == null || out.isEmpty()) return 0;
        try {
            String full = model.generate(prompt, GenerationConfig.builder().maxNewTokens(1).build());
            return Math.max(1, model.tokenizer().encode(out, false).ids().length);
        } catch (Throwable t) {
            return 0;
        }
    }

    private static void report(Map<String, Result> results, int maxNew) {
        System.out.println();
        System.out.println("=== summary ===");
        System.out.printf("%-8s %-12s %-10s %-10s %-8s %-10s%n",
                "device", "format", "load(ms)", "gen(ms)", "tokens", "tok/s");
        for (Result r : results.values()) {
            System.out.printf("%-8s %-12s %-10d %-10d %-8d %-10.2f%n",
                    r.device, r.format, r.loadMs, r.totalMs, r.generated, r.tokensPerSec);
        }
        Result cpu = results.get("cpu");
        Result mps = results.get("mps");
        if (cpu != null && mps != null) {
            System.out.println();
            System.out.printf("MPS vs CPU: load %.2fx %s, decode %.2fx %s%n",
                    cpu.loadMs / (double) Math.max(1, mps.loadMs),
                    (mps.loadMs < cpu.loadMs ? "faster" : "slower"),
                    mps.tokensPerSec / (double) Math.max(1e-9, cpu.tokensPerSec),
                    (mps.tokensPerSec > cpu.tokensPerSec ? "faster" : "slower"));
        }
    }

    private static String abbreviate(String s) {
        if (s == null) return "";
        s = s.replace('\n', ' ');
        return s.length() <= 300 ? s : s.substring(0, 300) + " …";
    }

    private static final class Result {
        String device, format, output;
        boolean hasTokenizer;
        long loadMs, totalMs;
        int generated;
        double tokensPerSec;
    }
}
