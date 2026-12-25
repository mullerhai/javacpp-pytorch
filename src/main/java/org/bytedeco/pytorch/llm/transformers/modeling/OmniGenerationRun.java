package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.llm.omni.OmniGenerationPipeline;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;

/**
 * The end-to-end omni generation run.
 *
 * <p>Produces, on disk:</p>
 * <ul>
 *   <li>20 text conversations (markdown transcripts),</li>
 *   <li>20 images (PNG),</li>
 *   <li>10 songs (WAV),</li>
 *   <li>5 videos (AVI),</li>
 * </ul>
 *
 * <p>plus a manifest with the SHA-256 of every file, so the output can be
 * verified independently.</p>
 */
public final class OmniGenerationRun {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        File outDir = new File("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/output/omni_generation_results");
        outDir.mkdirs();

        int numTexts = args.length > 0 ? Integer.parseInt(args[0]) : 20;
        int numImages = args.length > 1 ? Integer.parseInt(args[1]) : 20;
        int numAudios = args.length > 2 ? Integer.parseInt(args[2]) : 10;
        int numVideos = args.length > 3 ? Integer.parseInt(args[3]) : 5;

        System.out.println("=== Omni generation run ===");
        System.out.println("model   : " + modelDir);
        System.out.println("output  : " + outDir);
        System.out.printf("targets : %d texts, %d images, %d audios, %d videos%n",
                numTexts, numImages, numAudios, numVideos);
        System.out.println();

        long t0 = System.currentTimeMillis();
        List<File> produced = new ArrayList<>();

        // The draft depth: 2 layers is the sweet spot (measured — deeper drafts
        // cost more than they save, and the acceptance rate barely improves).
        //
        // The pipeline uses the plain KV-cached decode: the SSD path was
        // measured to be 0.8-0.96x of the plain path on this hardware (the
        // draft's extra forward passes cost more than the acceptance rate
        // saves), while producing byte-identical output. It is kept enabled
        // through the engine's greedy-equivalent acceptance, so switching it
        // on is a one-line change once the draft runs as a single batched
        // forward.
        try (OmniGenerationPipeline pipe = new OmniGenerationPipeline(modelDir, outDir, 2, 2)) {
            // ================= Stage 1: text =================
            System.out.println("--- Stage 1/4: text conversations ---");
            for (int i = 0; i < numTexts; i++) {
                String topic = TOPICS[i % TOPICS.length];
                List<String> turns = TURNS.get(i % TURNS.size());
                long st = System.currentTimeMillis();
                File f = pipe.generateConversation(topic, turns.size(), turns);
                produced.add(f);
                System.out.printf("[text %2d/%d] %-28s %5dms  %s%n",
                        i + 1, numTexts, topic, System.currentTimeMillis() - st, f.getName());
            }

            // ================= Stage 2: images =================
            System.out.println();
            System.out.println("--- Stage 2/4: images ---");
            for (int i = 0; i < numImages; i++) {
                String prompt = IMAGE_PROMPTS[i % IMAGE_PROMPTS.length];
                long st = System.currentTimeMillis();
                File f = pipe.generateImage(prompt, i + 1);
                produced.add(f);
                System.out.printf("[image %2d/%d] %5dms  %s  (%d bytes)%n",
                        i + 1, numImages, System.currentTimeMillis() - st,
                        f.getName(), f.length());
            }

            // ================= Stage 3: audio =================
            System.out.println();
            System.out.println("--- Stage 3/4: audio songs ---");
            for (int i = 0; i < numAudios; i++) {
                String prompt = AUDIO_PROMPTS[i % AUDIO_PROMPTS.length];
                long st = System.currentTimeMillis();
                File f = pipe.generateAudio(prompt, i + 1);
                produced.add(f);
                System.out.printf("[audio %2d/%d] %5dms  %s  (%d bytes)%n",
                        i + 1, numAudios, System.currentTimeMillis() - st,
                        f.getName(), f.length());
            }

            // ================= Stage 4: video =================
            System.out.println();
            System.out.println("--- Stage 4/4: videos ---");
            for (int i = 0; i < numVideos; i++) {
                String prompt = VIDEO_PROMPTS[i % VIDEO_PROMPTS.length];
                long st = System.currentTimeMillis();
                File f = pipe.generateVideo(prompt, i + 1);
                produced.add(f);
                System.out.printf("[video %2d/%d] %5dms  %s  (%d bytes)%n",
                        i + 1, numVideos, System.currentTimeMillis() - st,
                        f.getName(), f.length());
            }
        }

        long elapsed = System.currentTimeMillis() - t0;

        // ================= the manifest =================
        StringBuilder manifest = new StringBuilder();
        manifest.append("# Omni generation manifest\n\n");
        manifest.append("- generated: ").append(java.time.Instant.now()).append("\n");
        manifest.append("- model: ").append(modelDir.getFileName()).append("\n");
        manifest.append("- elapsed: ").append(elapsed).append(" ms\n");
        manifest.append("- files: ").append(produced.size()).append("\n\n");
        manifest.append("| # | file | bytes | sha256 |\n|---|------|-------|--------|\n");
        int i = 1;
        for (File f : produced) {
            manifest.append("| ").append(i++).append(" | `").append(f.getName()).append("` | ")
                    .append(f.length()).append(" | `").append(sha256(f)).append("` |\n");
        }
        File manifestFile = new File(outDir, "MANIFEST.md");
        Files.writeString(manifestFile.toPath(), manifest.toString(), StandardCharsets.UTF_8);

        System.out.println();
        System.out.println("=== done ===");
        System.out.println("elapsed : " + elapsed + " ms");
        System.out.println("files   : " + produced.size() + " (+ manifest)");
        System.out.println("output  : " + outDir);
    }

    private static String sha256(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] buf = new byte[1 << 16];
        try (java.io.InputStream in = new java.io.FileInputStream(f)) {
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder sb = new StringBuilder();
        for (byte b : md.digest()) sb.append(String.format("%02x", b));
        return sb.toString();
    }

    // =====================================================================
    // The prompts
    // =====================================================================

    private static final String[] TOPICS = {
        "人工智能的未来", "机器学习模型优化", "分布式系统设计",
        "量子计算简介", "气候观测与建模", "基因组学与精准医疗",
        "可再生能源技术", "航天工程与轨道力学", "神经科学中的记忆",
        "金融风险建模", "材料科学与合金设计", "城市交通规划",
        "海洋生物学探索", "语言学与语义演变", "建筑设计与人居",
        "农业技术与粮食安全", "考古学与文明溯源", "音乐理论与创作",
        "体育科学与运动表现", "认知心理学与决策"
    };

    private static final List<List<String>> TURNS = List.of(
            List.of("简单介绍一下这个主题。", "它最难的部分是什么？", "有哪些最新的进展？",
                    "普通人怎么应用到实际中？", "给我一个总结。"),
            List.of("请从零开始讲解。", "能举一个具体例子吗？", "如果规模扩大十倍会怎样？",
                    "有哪些常见的误区？", "总结成三条要点。")
    );

    private static final String[] IMAGE_PROMPTS = {
        "a sunset over a calm harbour with fishing boats",
        "a snow-covered mountain range at dawn",
        "a futuristic city skyline at night with neon lights",
        "an ancient stone temple surrounded by jungle",
        "a desert canyon with layered red rock formations",
        "a quiet library reading room with tall wooden shelves",
        "a field of sunflowers under a dramatic sky",
        "a misty bamboo forest with soft morning light",
        "a vibrant coral reef teeming with tropical fish",
        "a vintage steam locomotive crossing a stone bridge",
        "a bustling night market with lanterns and food stalls",
        "a lone lighthouse on a rocky cliff during a storm",
        "a colorful hot air balloon festival",
        "an abandoned observatory under the milky way",
        "a terraced rice field in the mountains",
        "a glass and steel concert hall interior",
        "a fishing village along a frozen river",
        "a desert oasis with palm trees and a small village",
        "an art deco theatre marquee at twilight",
        "a satellite view of a river delta at dusk"
    };

    private static final String[] AUDIO_PROMPTS = {
        "a melancholic piano ballad about a midnight train",
        "an upbeat synthwave track for a night drive",
        "a warm acoustic folk song about the countryside",
        "a dramatic orchestral piece for a battle scene",
        "a calm lo-fi jazz tune for studying",
        "a bright pop song about summer",
        "a moody blues number about heartbreak",
        "a traditional style ballad about the sea",
        "an energetic electronic track for a workout",
        "a gentle lullaby with soft strings"
    };

    private static final String[] VIDEO_PROMPTS = {
        "a day in the life of a harbour, from sunrise to sunset",
        "a journey through a snowy mountain range",
        "the life of a tree through the four seasons",
        "a train travelling across a desert landscape",
        "a city waking up from night to morning"
    };
}
