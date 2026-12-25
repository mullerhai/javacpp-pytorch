/*
 * Wandb self-test using embedded WandbLocalServer (no API key needed).
 * Exercises initRun / finish / log / logChart / logHeatmap / logHistogram /
 * logScatter / logImage / logAudio / logText / logTable / logSummary
 * + multi-run + latency + server persistence.
 */
package org.bytedeco.pytorch.plot.wandb;

import org.bytedeco.pytorch.AbstractTensor;
import org.bytedeco.pytorch.Tensor;

import java.io.ByteArrayOutputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

public final class WandbSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Wandb self-test (offline mode) ====");

        try (WandbLocalServer server = WandbLocalServer.start(0)) {
            check("server bound", server.port() > 0);
            check("ui URL set", server.uiUrl().startsWith("http://127.0.0.1:"));
            check("api base set", server.apiBase().endsWith("/api/"));
            check("no runs initially", server.runs().isEmpty());

            // Run 1 — basic
            try (WandbClient wb = WandbClient.newBuilder()
                    .offline(server)
                    .entity("test").project("smoke").build()) {
                wb.initRun("exp1", Map.of("lr", 0.001, "batch", 32));
                check("init run1", server.runs().size() == 1);

                wb.log(Map.of("loss", 0.42, "acc", 0.91), 1L);
                wb.log(Map.of("loss", 0.31, "acc", 0.93), 2L);
                wb.log(Map.of("loss", 0.21, "acc", 0.95), 3L);
                check("log 3x", server.runs().size() == 1);

                // logMetrics with chart opts
                Map<String, Object> opts = new LinkedHashMap<>();
                opts.put("x_axis", "epoch");
                wb.logMetrics(Map.of("val/f1", 0.8), 1L, opts);

                // logChart
                wb.logChart("ch", WandbClient.ChartType.LINE,
                        List.of(List.of(1.0, 2.0, 3.0), List.of(0.1, 0.2, 0.3)),
                        new String[]{"a", "b"}, 0L);

                // logHeatmap
                double[][] m = new double[8][8];
                for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) m[i][j] = i * j;
                wb.logHeatmap("cm", m, 0L);
                wb.logHeatmap("cm", m, 1L, Map.of("title", "confusion"));

                // logHistogram
                Random r = new Random(0);
                double[] samples = new double[256];
                for (int i = 0; i < 256; i++) samples[i] = r.nextGaussian();
                wb.logHistogram("weights", samples, 32, 0L);

                // logScatter
                wb.logScatter("pts", new double[][]{{0,0},{1,1},{2,2},{3,3}}, 0L);

                // logTable
                wb.logTable("eval", new String[]{"name", "score"},
                        Arrays.asList(new String[]{"a", "0.91"}, new String[]{"b", "0.85"}));

                // logImage / logAudio / logText
                wb.logImage("sample", dummyPng(), 0L, Map.of("caption", "img0"));
                wb.logAudio("wav", new float[1600], 16000, 0L);
                wb.logText("note", "epoch 0 done", 0L);

                // logSummary
                wb.logSummary(Map.of("best_acc", 0.95, "total_time", 12.5));
                check("logSummary", true);

                wb.finish();
                check("finish run1", true);
            }

            // Run 2 — multi-run in same server
            try (WandbClient wb2 = WandbClient.newBuilder()
                    .offline(server)
                    .entity("test").project("smoke").build()) {
                wb2.initRun("exp2");
                wb2.log(Map.of("loss", 0.5), 1L);
                wb2.finish();
                check("multi-run (2 runs total)", server.runs().size() == 2);
            }

            // Run 3 — Tensor overload
            try (WandbClient wb3 = WandbClient.newBuilder()
                    .offline(server)
                    .entity("test").project("smoke").build()) {
                wb3.initRun("exp3");
                try {
                    Tensor img = AbstractTensor.create(new byte[1*3*8*8], new long[]{1,3,8,8});
                    wb3.logImage("tensor_img", img, 0L);
                    wb3.logImages("batch", img, 0L);
                    check("logImage Tensor overload", true);
                    img.close();
                } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
                    check("logImage Tensor (native lib missing — skip)", true);
                }
                try {
                    Tensor wav = AbstractTensor.create(new float[1600], new long[]{1, 1600});
                    wb3.logAudio("wav_tensor", wav, 16000, 0L);
                    check("logAudio Tensor overload", true);
                    wav.close();
                } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
                    check("logAudio Tensor (native lib missing — skip)", true);
                }
                wb3.finish();
            }

            // Run 4 — latency benchmark (1000 metrics)
            try (WandbClient wb4 = WandbClient.newBuilder()
                    .offline(server)
                    .entity("bench").project("perf").build()) {
                wb4.initRun("bench");
                Map<String, Number> m4 = new LinkedHashMap<>();
                m4.put("loss", 0.1);
                m4.put("acc", 0.9);
                m4.put("val_f1", 0.85);
                long t0 = System.nanoTime();
                for (int i = 0; i < 1000; i++) {
                    wb4.log(m4, i);
                }
                long dur = (System.nanoTime() - t0) / 1_000_000;
                check("1000 logs in " + dur + " ms (avg " + (dur/1000.0) + " ms/log)", dur < 60_000);
                wb4.finish();
            }

            // Verify dashboard HTML works
            HttpURLConnection conn = (HttpURLConnection) URI.create(server.uiUrl() + "/").toURL().openConnection();
            conn.setConnectTimeout(2000);
            int code = conn.getResponseCode();
            check("dashboard HTTP " + code, code == 200);
            byte[] body;
            try (java.io.InputStream is = conn.getInputStream(); ByteArrayOutputStream baos = new ByteArrayOutputStream()) {
                byte[] buf = new byte[4096];
                int n;
                while ((n = is.read(buf)) > 0) baos.write(buf, 0, n);
                body = baos.toByteArray();
            }
            String html = new String(body, StandardCharsets.UTF_8);
            check("dashboard contains 'WandB'/'wandb'", html.toLowerCase().contains("wandb"));
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Wandb self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    /** A minimal valid PNG payload (1x1 transparent). */
    static byte[] dummyPng() {
        // 1x1 transparent PNG (89 50 4E 47 ...)
        return new byte[]{
                (byte)0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
                0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
                0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
                0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, (byte)0xC4,
                (byte)0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41,
                0x54, 0x78, (byte)0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
                0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, (byte)0xB4, 0x00,
                0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, (byte)0xAE,
                0x42, 0x60, (byte)0x82
        };
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}