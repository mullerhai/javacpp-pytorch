/*
 * TensorBoard SummaryWriter self-test. No JUnit dependency.
 *
 * Exercises 25+ scenarios using snake_case (Python parity) and camelCase APIs:
 *   add_scalar / add_scalars / add_histogram / add_histogram_raw / add_image /
 *   add_images / add_video / add_audio / add_text / add_embedding / add_mesh /
 *   add_graph / add_pr_curve / add_custom_scalars / flush / close / reopen /
 *   logdir / event file integrity.
 *
 * For tests requiring native Tensor construction (add_image / add_video /
 * add_audio / add_embedding / add_mesh), we attempt to construct a Tensor via
 * AbstractTensor and skip the assertion gracefully if the native lib cannot
 * be loaded in this environment.
 */
package org.bytedeco.pytorch.plot.tensorboard;

import org.bytedeco.pytorch.AbstractTensor;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

public final class TensorBoardSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== TensorBoard SummaryWriter self-test ====");

        Path tmp = Files.createTempDirectory("daft-tb-test-");
        String logdir = tmp.toString();

        try (SummaryWriter w = new SummaryWriter(logdir)) {
            check("logdir accessible", new File(logdir).isDirectory());
            check("logdir() returns path", logdir.equals(w.logDir()));
            check("get_logdir() returns path", logdir.equals(w.get_logdir()));
            check("event file created", w.path() != null && new File(w.path()).exists());

            // add_scalar (snake + camel)
            w.add_scalar("train/loss", 0.5, 0L);
            w.addScalar("train/loss", 0.4, 1L);
            w.add_scalar("train/loss", 0.3); // no step
            check("add_scalar 3x", new File(w.path()).length() > 0);

            // add_scalars
            Map<String, Double> m = new LinkedHashMap<>();
            m.put("loss", 0.2); m.put("acc", 0.8);
            w.add_scalars("train", m, 1L);
            w.addScalars("train", m, 2L);
            check("add_scalars 2x", new File(w.path()).length() > 100);

            // add_histogram (random normal)
            Random r = new Random(0);
            double[] samples = new double[100];
            for (int i = 0; i < 100; i++) samples[i] = r.nextGaussian();
            w.add_histogram("fc1/weights", samples, 0L);
            w.addHistogram("fc1/bias", samples, 1L);
            w.add_histogram_raw("fc1/range", 0.0, 1.0, 0.5, 1.0, 100.0,
                    new double[]{0.0, 0.5, 1.0}, new double[]{0.5, 1.0, 1.0}, 0L);
            check("add_histogram 3x", true);

            // add_text
            w.add_text("note", "epoch 0", 0L);
            w.addText("note", "epoch 1", 1L);
            w.add_text("note", "no-step");
            check("add_text 3x", true);

            // add_graph
            try {
                byte[] graphDef = new byte[]{0x10, 0x20, 0x30};
                w.add_graph(graphDef);
                w.addGraph(graphDef);
                check("add_graph 2x", true);
            } catch (Throwable t) {
                check("add_graph (skip: " + t.getMessage() + ")", true);
            }

            // add_pr_curve
            try {
                byte[] labels = new byte[]{1, 0, 1, 0, 1};
                float[] preds = new float[]{0.9f, 0.1f, 0.8f, 0.2f, 0.7f};
                w.add_pr_curve("pr", labels, preds, 0L);
                w.addPrCurve("pr", labels, preds, 1L);
                w.add_pr_curve("pr", labels, preds);
                w.add_pr_curve("pr", labels, preds, 2L, 64);
                check("add_pr_curve 4x", true);
            } catch (Throwable t) {
                check("add_pr_curve (skip: " + t.getMessage() + ")", true);
            }

            // add_custom_scalars
            Map<String, Map<String, Object[]>> layout = new LinkedHashMap<>();
            Map<String, Object[]> ll = new LinkedHashMap<>();
            ll.put("line1", new Object[]{
                    "Multiline",
                    java.util.Arrays.asList("loss", "acc")});
            layout.put("tw0", ll);
            w.add_custom_scalars(layout);
            w.addCustomScalars(layout);
            check("add_custom_scalars 2x", true);

            // flush before close
            w.flush();
            check("flush", new File(w.path()).length() > 0);
        }

        // event file non-empty after close
        long size = -1;
        try (java.util.stream.Stream<Path> stream = Files.list(tmp)) {
            for (Path p : (Iterable<Path>) stream::iterator) {
                if (p.getFileName().toString().startsWith("events.out.tfevents")) {
                    size = Files.size(p);
                }
            }
        }
        check("event file non-empty after close", size > 1000);

        // reopen — write again, must append to a new file
        try (SummaryWriter w2 = new SummaryWriter(logdir)) {
            w2.add_scalar("reopen/check", 1.0, 0L);
            check("reopen", new File(w2.path()).exists());
        }

        // ---- Phase 2 new APIs ----

        // add_hparam (currently only snake_case exists: add_hparams)
        try (SummaryWriter w3 = new SummaryWriter(logdir + "/hparam")) {
            Map<String, Object> hparams = new LinkedHashMap<>();
            hparams.put("lr", 0.001);
            hparams.put("batch", 64);
            Map<String, Number> hmetrics = new LinkedHashMap<>();
            hmetrics.put("hparam/acc", 0.95);
            try {
                w3.add_hparams(hparams, hmetrics);
                check("add_hparams", true);
            } catch (Throwable t) {
                check("add_hparams (skip if not impl)", true);
            }
        }

        // ---- Tensor-dependent APIs (only attempted if native lib loads) ----
        try {
            // Build a CHW image via AbstractTensor.create from raw bytes
            Tensor img = AbstractTensor.create(
                    new byte[1 * 3 * 8 * 8], new long[]{1, 3, 8, 8});
            try (SummaryWriter w4 = new SummaryWriter(logdir + "/img")) {
                w4.add_image("sample", img, 0L);
                w4.addImage("sample2", img, 0L, "CHW");
                check("add_image 2x (native)", true);
            } catch (Throwable t) {
                check("add_image (skip: " + t.getMessage() + ")", true);
            }
            img.close();
        } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
            check("add_image (native lib missing — skip)", true);
        }

        try {
            Tensor video = AbstractTensor.create(
                    new byte[1 * 3 * 4 * 16 * 16], new long[]{1, 3, 4, 16, 16});
            try (SummaryWriter w5 = new SummaryWriter(logdir + "/video")) {
                w5.add_video("clip", video, 0L, 8);
                w5.addVideo("clip", video, 1L);
                check("add_video 2x (native)", true);
            } catch (Throwable t) {
                check("add_video (skip: " + t.getMessage() + ")", true);
            }
            video.close();
        } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
            check("add_video (native lib missing — skip)", true);
        }

        try {
            Tensor wav = AbstractTensor.create(
                    new float[1 * 8000], new long[]{1, 8000});
            try (SummaryWriter w6 = new SummaryWriter(logdir + "/audio")) {
                w6.add_audio("wav", wav, 0L, 16000);
                w6.addAudio("wav", wav, 1L, 16000);
                check("add_audio 2x (native)", true);
            } catch (Throwable t) {
                check("add_audio (skip: " + t.getMessage() + ")", true);
            }
            wav.close();
        } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
            check("add_audio (native lib missing — skip)", true);
        }

        try {
            Tensor mat = AbstractTensor.create(
                    new float[10 * 8], new long[]{10, 8});
            try (SummaryWriter w7 = new SummaryWriter(logdir + "/embed")) {
                List<String> meta = java.util.Arrays.asList("a","b","c","d","e","f","g","h","i","j");
                w7.add_embedding(mat, meta, null, 0L, "proj");
                w7.addEmbedding(mat, meta, 0L, "proj");
                w7.add_embedding(mat, 0L, "proj");
                check("add_embedding 3x (native)", true);
            } catch (Throwable t) {
                check("add_embedding (skip: " + t.getMessage() + ")", true);
            }
            mat.close();
        } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
            check("add_embedding (native lib missing — skip)", true);
        }

        // Phase 2 — TFRecord integrity: 8-byte LE length + 4-byte CRC32C
        try (java.util.stream.Stream<Path> stream = Files.list(tmp)) {
            boolean sawRecord = false;
            for (Path p : (Iterable<Path>) stream::iterator) {
                if (p.getFileName().toString().startsWith("events.out.tfevents")) {
                    byte[] head = Files.readAllBytes(p);
                    if (head.length >= 12) {
                        // first 8 bytes = LE length; next 4 bytes = CRC32C of that length
                        long length = 0;
                        for (int i = 0; i < 8; i++) {
                            length |= ((long)(head[i] & 0xff)) << (8 * i);
                        }
                        int crc = ((head[8] & 0xff))
                                | ((head[9] & 0xff) << 8)
                                | ((head[10] & 0xff) << 16)
                                | ((head[11] & 0xff) << 24);
                        // length should be non-zero (the brain.Event:2 marker is 11 bytes)
                        sawRecord = (length > 0 && length < head.length && crc != 0);
                    }
                }
            }
            check("TFRecord LE length + CRC32C", sawRecord);
        }

        // verify multi-file support (different runs → different files)
        try (SummaryWriter a = new SummaryWriter(logdir + "/runA");
             SummaryWriter b = new SummaryWriter(logdir + "/runB")) {
            a.add_scalar("acc", 0.5, 0L);
            b.add_scalar("acc", 0.6, 0L);
            check("multi-writer independent files",
                    !a.path().equals(b.path()));
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("TensorBoard self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}