/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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

import org.bytedeco.pytorch.llm.diffusion.wan.WanVideoPipeline;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * ★ CLI for Wan2.2 video generation.
 *
 * <p>Example:</p>
 * <pre>
 * java -cp ... org.bytedeco.pytorch.llm.extras.tools.WanVideoGen \
 *      --prompt "a golden retriever running on the beach" \
 *      --width 1280 --height 704 --frames 33 --steps 20 \
 *      --out /tmp/wan_out
 * </pre>
 */
public final class WanVideoGen {

    public static void main(String[] args) throws Exception {
        Map<String, String> o = parse(args);
        if (o.containsKey("help")) {
            usage();
            return;
        }

        WanVideoPipeline pipeline = WanVideoPipeline.create();
        WanVideoPipeline.WanModels models = WanVideoPipeline.resolveModels(pipeline.sdCliPath());
        if (models == null) {
            System.out.println("!! could not resolve the Wan2.2 model components");
            System.exit(2);
            return;
        }

        System.out.println("diffusion model : " + models.diffusionModel());
        System.out.println("vae             : " + models.vae());
        System.out.println("t5xxl           : " + models.t5xxl());
        System.out.println("backend         : " + models.sdCli());
        System.out.println();

        WanVideoPipeline.WanParams p = new WanVideoPipeline.WanParams()
                .prompt(o.getOrDefault("prompt", "a cat walking on the street"))
                .negativePrompt(o.getOrDefault("negative", ""))
                .width(Integer.parseInt(o.getOrDefault("width", "1280")))
                .height(Integer.parseInt(o.getOrDefault("height", "704")))
                .frames(Integer.parseInt(o.getOrDefault("frames", "33")))
                .steps(Integer.parseInt(o.getOrDefault("steps", "20")))
                .cfgScale(Float.parseFloat(o.getOrDefault("cfg", "5")))
                .flowShift(Float.parseFloat(o.getOrDefault("flow-shift", "5")))
                .outputDir(Path.of(o.getOrDefault("out", "/tmp/wan_out")))
                .outputName(o.getOrDefault("name", "wan22"));

        if (o.containsKey("seed")) p.seed(Long.parseLong(o.get("seed")));

        System.out.println("command:");
        System.out.println("  " + String.join(" ", pipeline.buildCommand(models, p)));
        System.out.println();

        long t0 = System.nanoTime();
        WanVideoPipeline.WanResult r = pipeline.generate(models, p);
        System.out.println();
        System.out.println("ok      : " + r.ok());
        System.out.println("elapsed : " + (r.elapsedMs() / 1000.0) + " s");
        System.out.println("frames  : " + r.frames().size());
        for (Path f : r.frames()) {
            System.out.println("  " + f);
        }
        if (!r.ok()) System.exit(1);
    }

    private static Map<String, String> parse(String[] args) {
        Map<String, String> o = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if (!a.startsWith("--")) continue;
            String key = a.substring(2);
            if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                o.put(key, args[++i]);
            } else {
                o.put(key, "true");
            }
        }
        return o;
    }

    private static void usage() {
        System.out.println("Wan2.2 video generation");
        System.out.println();
        System.out.println("  --prompt <text>       the text prompt (default: a cat walking on the street)");
        System.out.println("  --negative <text>     the negative prompt");
        System.out.println("  --width <n>           frame width (default 1280)");
        System.out.println("  --height <n>          frame height (default 704)");
        System.out.println("  --frames <n>          number of frames (default 33)");
        System.out.println("  --steps <n>           denoising steps (default 20)");
        System.out.println("  --cfg <f>             guidance scale (default 5)");
        System.out.println("  --flow-shift <f>      flow shift (default 5)");
        System.out.println("  --seed <n>            random seed");
        System.out.println("  --out <dir>           output directory (default /tmp/wan_out)");
        System.out.println("  --name <str>          output name prefix (default wan22)");
    }
}
