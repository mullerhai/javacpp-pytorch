package org.bytedeco.pytorch.data.multimodal;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Enterprise-grade self-test suite for the multimodal data pipeline.
 *
 * <p>Run with:</p>
 * <pre>
 *   mvn -q exec:java -Dexec.mainClass=org.bytedeco.pytorch.data.multimodal.MultimodalDatasetTest
 * </pre>
 */
public final class MultimodalDatasetTest {
    private MultimodalDatasetTest() {}

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("PASS " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            System.out.println("FAIL " + name + (detail.isEmpty() ? "" : " :: " + detail));
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("======================================================================");
        System.out.println("  Multimodal Data Pipeline Enterprise Test Suite");
        System.out.println("======================================================================");

        testSample();
        testCollatorImages();
        testCollatorText();
        testCollatorScalars();
        testCollatorPartial();
        testManifest();
        testDataLoader();
        testDataLoaderParallel();

        System.out.println();
        System.out.println("======================================================================");
        System.out.printf("  Result: %d passed, %d failed%n", passed, failed);
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    private static void testSample() {
        System.out.println("-- sample --");
        MultimodalSample s = MultimodalSample.builder()
                .add("image", new float[]{1f, 2f, 3f, 4f}, new int[]{2, 2, 1})
                .add("text", "hello")
                .add("ids", new int[]{7, 8, 9}, new int[]{3})
                .meta("id", "s1")
                .build();

        check("the sample has 3 modalities", s.modalities().size() == 3, "" + s.modalities());
        check("has()", s.has("image") && !s.has("audio"), "");
        check("floatArray", Arrays.equals(s.floatArray("image"), new float[]{1f, 2f, 3f, 4f}), "");
        check("intArray", Arrays.equals(s.intArray("ids"), new int[]{7, 8, 9}), "");
        check("string", "hello".equals(s.string("text")), s.string("text"));
        check("shape", Arrays.equals(s.shape("image"), new int[]{2, 2, 1}),
              Arrays.toString(s.shape("image")));
        check("metadata", "s1".equals(s.meta("id")), "" + s.meta("id"));

        // A missing modality must fail loudly rather than return null.
        try {
            s.get("audio");
            check("a missing modality throws", false, "no exception");
        } catch (IllegalArgumentException e) {
            check("a missing modality throws", true, "");
        }
    }

    private static void testCollatorImages() {
        System.out.println("-- collator: images --");
        MultimodalCollator collator = MultimodalCollator.builder().build();

        // Two images of different sizes, with the channel axis last.
        MultimodalSample a = MultimodalSample.of("image",
                new float[]{1, 2, 3, 4, 5, 6, 7, 8},        // 2x2x2
                new int[]{2, 2, 2});
        MultimodalSample b = MultimodalSample.of("image",
                new float[]{9, 9, 9, 9, 9, 9},              // 3x1x2
                new int[]{3, 1, 2});

        MultimodalBatch batch = collator.collate(Arrays.asList(a, b));
        check("the batch size", batch.batchSize() == 2, "" + batch.batchSize());
        check("the image shape is padded to the max",
              Arrays.equals(batch.shape("image"), new int[]{2, 3, 2, 2}),
              Arrays.toString(batch.shape("image")));

        float[] img = batch.floatArray("image");
        check("the padded buffer size", img.length == 2 * 3 * 2 * 2, "" + img.length);
        // The first sample occupies the first 4 rows of the padded image
        // (2x2 of the 3x2 grid); the rest must be zero.
        check("the first sample's data is preserved", img[0] == 1 && img[1] == 2, "");
        check("the padding is zero", img[4 * 2] == 0f, "" + img[4 * 2]);
        // The second sample starts at the offset 3*2*2 = 12.
        check("the second sample's data is placed correctly", img[12] == 9, "" + img[12]);

        float[] mask = batch.mask("image");
        check("the mask marks the valid pixels", mask != null, "");
        if (mask != null) {
            // The first sample has 2x2 = 4 valid pixels, each with 2 channels.
            check("the mask marks the first sample's pixels",
                    mask[0] == 1f && mask[6] == 1f && mask[8] == 0f,
                    "" + mask[0] + "," + mask[6] + "," + mask[8]);
        }
    }

    private static void testCollatorText() {
        System.out.println("-- collator: text --");
        MultimodalCollator collator = MultimodalCollator.builder().textPaddingIndex(0).build();

        MultimodalSample a = MultimodalSample.builder().add("text", "ab").build();
        MultimodalSample b = MultimodalSample.builder().add("text", "abcd").build();

        MultimodalBatch batch = collator.collate(Arrays.asList(a, b));
        int[] shape = batch.shape("text");
        check("the text is padded to the longest", shape[1] == 4, Arrays.toString(shape));
        check("the text buffer size", batch.intArray("text").length == 8,
              "" + batch.intArray("text").length);

        int[] ids = batch.intArray("text");
        check("the padding index is used", ids[2] == 0 && ids[3] == 0,
                ids[2] + "," + ids[3]);
        check("the second sample is not padded", ids[7] != 0, "" + ids[7]);

        float[] mask = batch.mask("text");
        check("the text mask marks the real tokens",
                mask[0] == 1f && mask[1] == 1f && mask[2] == 0f && mask[3] == 0f, "");
        int[] counts = batch.validCounts("text");
        check("the valid token counts", counts[0] == 2 && counts[1] == 4,
                Arrays.toString(counts));

        // The CONCAT mode joins the texts instead of padding them.
        MultimodalCollator concat = MultimodalCollator.builder()
                .textPadMode(MultimodalCollator.TextPadMode.CONCAT).build();
        MultimodalBatch cbatch = concat.collate(Arrays.asList(a, b));
        check("the concat mode joins the texts",
                cbatch.string("text").contains("ab") && cbatch.string("text").contains("abcd"),
                cbatch.string("text"));
    }

    private static void testCollatorScalars() {
        System.out.println("-- collator: scalars --");
        MultimodalCollator collator = MultimodalCollator.builder().build();

        MultimodalSample a = MultimodalSample.builder()
                .add("image", new float[]{1, 2, 3, 4}, new int[]{2, 2, 1})
                .add("label", 3)
                .build();
        MultimodalSample b = MultimodalSample.builder()
                .add("image", new float[]{5, 6, 7, 8}, new int[]{2, 2, 1})
                .add("label", 7)
                .build();

        MultimodalBatch batch = collator.collate(Arrays.asList(a, b));
        check("the label is not padded", batch.shape("label")[0] == 2,
              Arrays.toString(batch.shape("label")));
        check("the label values", batch.floatArray("label")[0] == 3f
                && batch.floatArray("label")[1] == 7f, "");
    }

    private static void testCollatorPartial() {
        System.out.println("-- collator: partial modalities --");
        MultimodalCollator collator = MultimodalCollator.builder().build();

        // The second sample lacks the audio modality.
        MultimodalSample a = MultimodalSample.builder()
                .add("audio", new float[]{1, 2, 3, 4}, new int[]{4})
                .build();
        MultimodalSample b = MultimodalSample.builder()
                .add("audio", new float[]{5, 6}, new int[]{2})
                .build();
        MultimodalSample c = MultimodalSample.builder()
                .add("text", "no audio here")
                .build();

        MultimodalBatch batch = collator.collate(Arrays.asList(a, b, c));
        check("the batch still has 3 samples", batch.batchSize() == 3, "" + batch.batchSize());
        check("the audio is padded to the longest", batch.shape("audio")[1] == 4,
              Arrays.toString(batch.shape("audio")));
        float[] audio = batch.floatArray("audio");
        check("the absent sample is all zeros",
                audio[8] == 0f && audio[9] == 0f && audio[10] == 0f && audio[11] == 0f, "");
        float[] mask = batch.mask("audio");
        check("the absent sample has a zero mask",
                mask[8] == 0f && mask[9] == 0f && mask[10] == 0f && mask[11] == 0f, "");
        check("the second sample keeps its values", audio[4] == 5 && audio[5] == 6, "");
    }

    private static void testManifest() throws Exception {
        System.out.println("-- manifest --");
        Path dir = Files.createTempDirectory("mmds");
        Files.writeString(dir.resolve("a.txt"), "alpha", StandardCharsets.UTF_8);
        Files.writeString(dir.resolve("b.txt"), "beta", StandardCharsets.UTF_8);
        Files.writeString(dir.resolve("c.txt"), "gamma", StandardCharsets.UTF_8);

        Path manifest = dir.resolve("manifest.jsonl");
        Files.write(manifest, Arrays.asList(
                "{\"id\": \"1\", \"text\": \"a.txt\", \"label\": 0}",
                "{\"id\": \"2\", \"text\": \"b.txt\", \"label\": 1}",
                "{\"id\": \"3\", \"text\": \"c.txt\", \"label\": 0}"),
                StandardCharsets.UTF_8);

        MultimodalDataset dataset = MultimodalDataset.fromManifest(manifest.toString());
        check("the manifest is parsed", dataset.size() == 3, "" + dataset.size());
        check("the id is parsed", "2".equals(dataset.id(1)), "" + dataset.id(1));
        check("the modality counts", dataset.modalityCounts().get("text") == 3,
              "" + dataset.modalityCounts());

        MultimodalSample s = dataset.get(0);
        check("the text is loaded", "alpha".equals(s.string("text")), s.string("text"));

        // The cache must return the same object on the second access.
        AtomicInteger loads = new AtomicInteger();
        MultimodalDataset cached = MultimodalDataset.fromManifest(manifest.toString())
                .loader("text", p -> {
                    loads.incrementAndGet();
                    return Files.readString(p, StandardCharsets.UTF_8);
                })
                .cache("text", 16);
        cached.get(0);
        cached.get(0);
        check("the cache avoids a second load", loads.get() == 1, "loads=" + loads.get());
        cached.get(1);
        check("a different file is loaded", loads.get() == 2, "loads=" + loads.get());
    }

    private static void testDataLoader() {
        System.out.println("-- dataloader --");
        List<MultimodalSample> samples = new ArrayList<>();
        for (int i = 0; i < 10; i++) {
            samples.add(MultimodalSample.builder()
                    .add("image", new float[]{i, i + 1, i + 2, i + 3}, new int[]{2, 2, 1})
                    .add("label", i % 3)
                    .build());
        }
        MultimodalDataset dataset = MultimodalDataset.ofSamples(samples);
        MultimodalCollator collator = MultimodalCollator.builder().build();

        MultimodalDataLoader loader = new MultimodalDataLoader(dataset, 4, 0, 2, collator);
        check("the number of batches", loader.numBatches() == 3, "" + loader.numBatches());

        int count = 0;
        int totalSamples = 0;
        for (MultimodalBatch batch : loader) {
            count++;
            totalSamples += batch.batchSize();
        }
        check("the batch count", count == 3, "" + count);
        check("every sample is delivered", totalSamples == 10, "" + totalSamples);
        loader.close();

        // The shuffled order must still deliver every sample.
        MultimodalDataLoader shuffled = new MultimodalDataLoader(dataset, 4, 0, 2, collator, true, 42L);
        int shuffledCount = 0;
        for (MultimodalBatch batch : shuffled) {
            shuffledCount += batch.batchSize();
        }
        check("the shuffled loader delivers every sample", shuffledCount == 10, "" + shuffledCount);
        shuffled.close();
    }

    private static void testDataLoaderParallel() {
        System.out.println("-- dataloader: parallel --");
        List<MultimodalSample> samples = new ArrayList<>();
        for (int i = 0; i < 50; i++) {
            samples.add(MultimodalSample.builder()
                    .add("image", new float[]{i, i + 1, i + 2, i + 3}, new int[]{2, 2, 1})
                    .add("label", i % 3)
                    .build());
        }
        MultimodalDataset dataset = MultimodalDataset.ofSamples(samples);
        MultimodalCollator collator = MultimodalCollator.builder().build();

        MultimodalDataLoader loader = new MultimodalDataLoader(dataset, 8, 4, 3, collator, true, 7L);
        int count = 0;
        int total = 0;
        for (MultimodalBatch batch : loader) {
            count++;
            total += batch.batchSize();
            // Every batch must be well formed.
            if (batch.shape("image")[0] != batch.batchSize()) {
                check("the batch shape is consistent", false, Arrays.toString(batch.shape("image")));
                break;
            }
        }
        check("the parallel loader produces every batch", count == 7, "" + count);
        check("the parallel loader delivers every sample", total == 50, "" + total);
        loader.close();
    }
}
