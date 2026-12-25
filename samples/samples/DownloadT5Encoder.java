/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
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
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.hub.HfToken;
import org.bytedeco.pytorch.llm.hub.HfTransfer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * ★ 用项目自己的 HfHub / HfTransfer 下载 UMT5-XXL 文本编码器。
 *
 * <p>之所以单独做一个 sample：16 GB 的 Mac mini M6 上，UMT5-XXL 的
 * Q4_K_M（3.48 GB）与 DiT 的 Q4_K_M（3.43 GB）加起来已经 6.9 GB，
 * 再加上 VAE（1.34 GB）就是 8.1 GB。Metal 的「显存」在统一内存机器上
 * 就是物理内存，DiT 采样时 T5 已经用完了，DiT 的注意力激活再加上去
 * 就会顶爆内存。</p>
 *
 * <p>Q3_K_M 只有 2.91 GB，比 Q4_K_M 省 570 MB，正好是这块余量。</p>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.DownloadT5Encoder --quant Q3_K_M
 * }</pre>
 */
public final class DownloadT5Encoder {

    /** The UMT5-XXL text encoder repository (GGUF quantisations). */
    public static final String T5_REPO = "city96/umt5-xxl-encoder-gguf";

    public static void main(String[] args) throws Exception {
        String quant = "Q3_K_M";
        boolean mirror = true;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--quant": quant = args[++i]; break;
                case "--no-mirror": mirror = false; break;
                default: break;
            }
        }

        String endpoint = mirror ? HfToken.MIRROR_CN : HfToken.DEFAULT_ENDPOINT;
        System.out.println("端点   : " + endpoint);
        System.out.println("仓库   : " + T5_REPO);
        System.out.println("量化   : " + quant);
        System.out.println("令牌   : " + HfToken.mask(HfToken.resolve()));

        HfTransfer transfer = HfTransfer.create()
                // ★ 16 路并发 + 8 MiB 分块：镜像带宽被单连接限速，
                //   并发拉取才能跑满。
                .maxWorkers(16)
                .chunkSize(8 << 20)
                .connectTimeoutMs(20_000)
                .readTimeoutMs(180_000)
                .build();

        HfHub hub = HfHub.create()
                .endpoint(endpoint)
                .token(HfToken.resolve())
                .transfer(transfer)
                .logger(s -> System.out.println("  " + s))
                .build();

        String file = "umt5-xxl-encoder-" + quant + ".gguf";
        System.out.println("\n--- 下载 " + file + " ---");
        Path got = hub.hfHubDownloadFile(T5_REPO, file);

        if (!Files.isRegularFile(got)) {
            System.err.println("下载失败：文件不存在 " + got);
            System.exit(1);
        }
        long size = Files.size(got);
        System.out.println("\n=== 完成 ===");
        System.out.println("路径 : " + got);
        System.out.println("大小 : " + (size / (1024.0 * 1024.0)) + " MB");
    }
}
