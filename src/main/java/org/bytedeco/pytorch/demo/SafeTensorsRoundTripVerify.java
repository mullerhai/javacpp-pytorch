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

import org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors;
import org.bytedeco.pytorch.data.safetensors.PlainSafeTensors;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * <b>已导出的 safetensors 分片的回读验证（只读，不重新导出）。</b>
 *
 * <p>用途：19.5GB 的产物导出一次要 42 秒；验证是独立的一步，
 * 可以单独重跑而不用重新导出。</p>
 */
public final class SafeTensorsRoundTripVerify {

    public static void main(String[] args) throws Exception {
        Path srcDir = null;
        Path outDir = null;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--src":  srcDir = Path.of(args[++i]); break;
                case "--out":  outDir = Path.of(args[++i]); break;
                default:
                    System.err.println("未知参数: " + args[i]);
                    System.exit(2);
            }
        }
        if (srcDir == null || outDir == null) {
            System.err.println("用法: --src <源模型目录> --out <产物目录>");
            System.exit(2);
        }

        ChunkedSafeTensors src = LlmBigModelTranspile.openSource(srcDir);
        System.out.println("源: " + src.tensorNames().size() + " 张量, "
                + String.format("%.2f GB", src.payloadLength() / 1e9));

        List<Path> shards = new ArrayList<>();
        try (java.util.stream.Stream<Path> s = Files.list(outDir)) {
            s.filter(p -> p.getFileName().toString().endsWith(".safetensors"))
             .sorted().forEach(shards::add);
        }
        if (shards.isEmpty()) throw new IOException("产物目录里没有 .safetensors");

        long maxDiff = 0;
        int checked = 0;
        long t0 = System.currentTimeMillis();
        for (Path shard : shards) {
            PlainSafeTensors back = new PlainSafeTensors(shard);
            for (String name : back.tensorNames()) {
                ChunkedSafeTensors.TensorInfo a = src.header().get(name);
                if (a == null) continue;
                PlainSafeTensors.TensorInfo b = back.header().get(name);
                if (!Arrays.equals(a.shape, b.shape)) {
                    throw new IOException("shape 不一致: " + name
                            + " 源=" + Arrays.toString(a.shape)
                            + " 回读=" + Arrays.toString(b.shape));
                }
                if (!a.dtype.equals(b.dtype)) {
                    throw new IOException("dtype 不一致: " + name
                            + " 源=" + a.dtype + " 回读=" + b.dtype);
                }
                long d = compare(src, back, name);
                if (d > maxDiff) maxDiff = d;
                checked++;
            }
            System.out.println("  ✓ " + shard.getFileName() + " 校验完成 (累计 "
                    + checked + " 张量, maxdiff=" + maxDiff + ")");
        }
        System.out.println("==========================================================");
        System.out.println(" 回读验证: " + checked + " 个张量, maxdiff=" + maxDiff
                + ", 耗时 " + (System.currentTimeMillis() - t0) / 1000 + "s");
        System.out.println(maxDiff == 0 ? " ✓ 逐位一致（byte-exact）" : " ✗ 存在差异");
        System.out.println("==========================================================");
        System.exit(maxDiff == 0 ? 0 : 1);
    }

    static long compare(ChunkedSafeTensors a, PlainSafeTensors b, String name)
            throws IOException {
        byte[] ba = a.readRawBytes(name);
        byte[] bb = b.readRawBytes(name);
        if (ba.length != bb.length) {
            throw new IOException("字节数不一致: " + name
                    + " 源=" + ba.length + " 回读=" + bb.length);
        }
        long maxDiff = 0;
        for (int i = 0; i < ba.length; i++) {
            int d = Math.abs((ba[i] & 0xFF) - (bb[i] & 0xFF));
            if (d > maxDiff) maxDiff = d;
        }
        return maxDiff;
    }
}
