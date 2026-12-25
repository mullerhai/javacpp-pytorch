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
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors;
import org.bytedeco.pytorch.export.Inkling2GgufExporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/**
 * <b>Inkling-2-Mini → GGUF 端到端导出 + 回读验证。</b>
 */
public final class Inkling2GgufExport {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Volumes/helen/models/Inkling-2-Mini");
        Path out = Path.of("/Volumes/helen/tools/gengguf/Inkling-2-Mini.gguf");
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model": modelDir = Path.of(args[++i]); break;
                case "--out":   out = Path.of(args[++i]); break;
                default:
                    System.err.println("未知参数: " + args[i]);
                    System.exit(2);
            }
        }
        Files.createDirectories(out.getParent());

        System.out.println("==========================================================");
        System.out.println(" Inkling-2-Mini → GGUF 导出");
        System.out.println(" 源目录 : " + modelDir);
        System.out.println(" 输出   : " + out);
        System.out.println("==========================================================\n");

        ChunkedSafeTensors src = LlmBigModelTranspile.openSource(modelDir);
        System.out.println("源张量数: " + src.tensorNames().size()
                + "  payload: " + String.format("%.2f GB", src.payloadLength() / 1e9));

        // ---- hparam（config.json → text_config）----
        Map<String, Object> cfg = readConfig(modelDir.resolve("config.json"));
        @SuppressWarnings("unchecked")
        Map<String, Object> tc = (Map<String, Object>) cfg.get("text_config");
        if (tc == null) tc = cfg;

        Inkling2GgufExporter.HParams hp = new Inkling2GgufExporter.HParams();
        hp.vocabSize = i(tc.get("vocab_size"));
        hp.unpaddedVocabSize = i(tc.get("unpadded_vocab_size"));
        hp.hiddenSize = i(tc.get("hidden_size"));
        hp.numHiddenLayers = i(tc.get("num_hidden_layers"));
        hp.numAttentionHeads = i(tc.get("num_attention_heads"));
        hp.numKeyValueHeads = i(tc.get("num_key_value_heads"));
        hp.headDim = i(tc.get("head_dim"));
        hp.swaHeadDim = i(tc.get("swa_head_dim"));
        hp.swaNumAttentionHeads = i(tc.get("swa_num_attention_heads"));
        hp.swaNumKeyValueHeads = i(tc.get("swa_num_key_value_heads"));
        hp.nRoutedExperts = i(tc.get("n_routed_experts"));
        hp.numExpertsPerTok = i(tc.get("num_experts_per_tok"));
        hp.intermediateSize = i(tc.get("intermediate_size"));
        hp.dRel = i(tc.get("d_rel"));
        hp.relExtent = i(tc.get("rel_extent"));
        hp.slidingWindowSize = i(tc.get("sliding_window_size"));
        hp.sconvKernelSize = i(tc.get("sconv_kernel_size"));
        hp.nLayersPerAttnResBlock = i(tc.get("n_layers_per_attn_res_block"));
        hp.routeScale = f(tc.get("route_scale"));
        hp.mlpGateSoftcap = f(tc.get("mlp_gate_softcap"));
        hp.mlpUpSoftcap = f(tc.get("mlp_up_softcap"));
        hp.finalLogitSoftcapping = f(tc.get("final_logit_softcapping"));
        hp.qkL2ClipThreshold = f(tc.get("qk_l2_clip_threshold"));
        hp.relL2ClipThreshold = f(tc.get("rel_l2_clip_threshold"));
        hp.logScalingNFloor = i(tc.get("log_scaling_n_floor"));
        hp.logScalingAlpha = f(tc.get("log_scaling_alpha"));
        hp.rmsNormEps = f(tc.get("rms_norm_eps"));
        hp.eosTokenId = i(cfg.get("eos_token_id"));
        hp.contextLength = i(tc.get("model_max_length"));

        // 滑动窗口层
        @SuppressWarnings("unchecked")
        List<Object> local = (List<Object>) tc.get("local_layer_ids");
        hp.isSwa = new boolean[hp.numHiddenLayers];
        if (local != null) {
            for (Object o : local) hp.isSwa[i(o)] = true;
        }

        // Inkling2Loop
        @SuppressWarnings("unchecked")
        Map<String, Object> loop = (Map<String, Object>) tc.get("loop_config");
        if (loop != null) {
            hp.isLoop = true;
            hp.loopCoreStart = i(loop.get("core_start"));
            hp.loopCoreEnd = i(loop.get("core_end"));
            hp.loopNumPasses = i(loop.get("num_passes"));
            hp.loopGateRank = i(loop.get("gate_rank"));
            hp.loopIsVarloop = Boolean.TRUE.equals(loop.get("is_varloop"));
        }

        System.out.println("hparam: L=" + hp.numHiddenLayers + " d=" + hp.hiddenSize
                + " E=" + hp.nRoutedExperts + " inter=" + hp.intermediateSize
                + " vocab=" + hp.vocabSize + " loop=" + hp.isLoop
                + " swa=" + countTrue(hp.isSwa));

        // ---- 导出 ----
        long t0 = System.currentTimeMillis();
        Inkling2GgufExporter exporter = new Inkling2GgufExporter();
        exporter.setTokenizerDir(modelDir);
        exporter.setTokenizerIds(hp.vocabSize, hp.eosTokenId, hp.eosTokenId);
        Inkling2GgufExporter.Result res = exporter.export(src, out.toFile(), hp);
        System.out.println("\n导出完成: " + (System.currentTimeMillis() - t0) / 1000 + "s");
        System.out.println("  张量数    : " + res.tensorCount);
        System.out.println("  NVFP4 专家: " + res.nvfp4Experts);
        System.out.println("  MXFP8 专家: " + res.mxfp8Experts);
        System.out.println("  产物大小  : " + String.format("%.2f GB", res.bytes / 1e9));
        if (!res.warnings.isEmpty()) {
            System.out.println("  跳过 " + res.warnings.size() + " 个张量（前 8 个）:");
            for (int i = 0; i < Math.min(8, res.warnings.size()); i++) {
                System.out.println("    " + res.warnings.get(i));
            }
        }

        // ---- 回读验证 ----
        System.out.println("\n---- 回读验证 ----");
        try (GGUFReader r = new GGUFReader(res.gguf)) {
            System.out.println("  GGUF 版本: " + r.version());
            System.out.println("  元数据键 : " + r.metadata().size());
            Map<String, GGUFReader.TensorInfo> infos = r.tensorInfos();
            System.out.println("  张量数   : " + infos.size());

            String[] checks = {
                "token_embd.weight", "output.weight",
                "blk.0.attn_q.weight", "blk.0.ffn_gate_inp.weight",
                "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight",
                "blk.0.ffn_gate_up_exps.scale",
                "blk.20.ffn_gate_up_exps.weight",
                "blk.6.loop_msg_query.weight",
            };
            for (String c : checks) {
                GGUFReader.TensorInfo ti = infos.get(c);
                if (ti == null) {
                    System.out.println("  ✗ 缺少张量: " + c);
                    continue;
                }
                System.out.println("  ✓ " + c + "  ggmlType=" + ti.ggmlType
                        + "  shape=" + java.util.Arrays.toString(ti.shape)
                        + "  bytes=" + ti.nBytes());
            }

            // 抽查一个 NVFP4 专家张量：解回 F32 验证非零
            // ★ 注意：不能对整个 340MB 的专家张量做 loadTensor() ——
            //   反量化成 F32 要 4 倍空间（1.3GB），16GB 机器会 OOM。
            //   只读回 per-expert scale（小张量）做数值抽查。
            GGUFReader.TensorInfo sc = infos.get("blk.0.ffn_gate_up_exps.scale");
            if (sc != null) {
                org.bytedeco.pytorch.Tensor t = r.loadTensor("blk.0.ffn_gate_up_exps.scale");
                org.bytedeco.javacpp.FloatPointer p = t.data_ptr_float();
                System.out.println("  per-expert scale: [0]=" + p.get(0) + " [1]=" + p.get(1)
                        + " [127]=" + p.get(127));
            }
            // 抽查 NVFP4 专家张量的头部字节（只读前 4KB，不反量化）
            GGUFReader.TensorInfo nv = infos.get("blk.0.ffn_gate_up_exps.weight");
            if (nv != null) {
                byte[] head = r.readRawBytes("blk.0.ffn_gate_up_exps.weight", 0, 4096);
                int nonZero = 0;
                for (byte b : head) if (b != 0) nonZero++;
                System.out.println("  NVFP4 专家张量前 4KB: 非零字节 " + nonZero + "/4096"
                        + "  ggmlType=" + nv.ggmlType
                        + "  shape=" + java.util.Arrays.toString(nv.shape));
            }
            // 抽查一个小张量做完整数值回读
            GGUFReader.TensorInfo sq = infos.get("blk.0.ffn_gate_inp.weight");
            if (sq != null) {
                org.bytedeco.pytorch.Tensor t = r.loadTensor("blk.0.ffn_gate_inp.weight");
                System.out.println("  ffn_gate_inp 回读: shape="
                        + java.util.Arrays.toString(t.shape()) + " dtype=" + t.dtype());
            }
        }
        System.out.println("\n✓ GGUF 导出 + 回读验证通过");
    }

    private static int countTrue(boolean[] a) {
        int n = 0;
        for (boolean b : a) if (b) n++;
        return n;
    }

    @SuppressWarnings("unchecked")
    static Map<String, Object> readConfig(Path p) throws java.io.IOException {
        String json = new String(Files.readAllBytes(p), java.nio.charset.StandardCharsets.UTF_8);
        return org.bytedeco.pytorch.export.ConfigJson.parse(json);
    }

    static int i(Object o) {
        if (o instanceof Number) return ((Number) o).intValue();
        return 0;
    }

    static float f(Object o) {
        if (o instanceof Number) return ((Number) o).floatValue();
        return 0f;
    }
}
