/*
 * SwanLab self-test using embedded SwanLabLocalServer.
 * Exercises init / finish / log / logHeatmap / logHistogram / logScatter /
 * logLineChart / logBar / logImage / logAudio / logText / logTable / logSummary
 * + multi-run + latency.
 */
package org.bytedeco.pytorch.plot.swanlab;

import org.bytedeco.pytorch.AbstractTensor;
import org.bytedeco.pytorch.Tensor;

import java.io.ByteArrayOutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

public final class SwanLabSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== SwanLab self-test (offline mode) ====");

        try (SwanLabLocalServer server = SwanLabLocalServer.start(0)) {
            check("server bound", server.port() > 0);
            check("ui URL set", server.uiUrl().startsWith("http://127.0.0.1:"));

            // Run 1 — basic init + log + heatmap + histogram + scatter
            try (SwanLabClient sw = SwanLabClient.newBuilder()
                    .offline(server)
                    .workspace("test").project("smoke").build()) {
                sw.init(Map.of("lr", 0.001, "batch", 32));
                check("init run1", true);

                sw.log(Map.of("loss", 0.42, "acc", 0.91), 1L);
                sw.log(Map.of("loss", 0.31, "acc", 0.93), 2L);
                sw.log(Map.of("loss", 0.21, "acc", 0.95), 3L);

                // logHeatmap (raw double[][] + opts + Tensor)
                double[][] m = new double[8][8];
                for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) m[i][j] = i + j;
                sw.logHeatmap("cm", m, 0L);
                sw.logHeatmap("cm", m, 1L, Map.of("title", "confusion"));

                // logHistogram
                Random r = new Random(0);
                double[] samples = new double[256];
                for (int i = 0; i < 256; i++) samples[i] = r.nextGaussian();
                sw.logHistogram("weights", samples, 32, 0L);

                // logScatter
                sw.logScatter("pts", new double[][]{{0,0},{1,1},{2,2},{3,3}}, 0L);

                // logLineChart (SwanLab-specific multi-line)
                sw.logLineChart("train", List.of(List.of(0.4, 0.3, 0.2, 0.1), List.of(0.1, 0.2, 0.3, 0.4)),
                        new String[]{"loss", "val_loss"}, 0L);

                // logBar
                sw.logBar("bars", new double[]{1.0, 2.0, 3.0},
                        new String[]{"a", "b", "c"}, 0L);

                // logImage / logAudio / logText
                sw.logImage("sample", dummyPng(), 0L, Map.of("caption", "img0"));
                sw.logAudio("wav", new float[1600], 16000, 0L);
                sw.logText("note", "epoch 0 done", 0L);

                // logTable
                sw.logTable("eval", new String[]{"name", "score"},
                        Arrays.asList(new String[]{"a", "0.91"}, new String[]{"b", "0.85"}));

                sw.logSummary(Map.of("best_acc", 0.95, "total_time", 12.5));
                sw.finish();
                check("finish run1", true);
            }

            // Run 2 — multi-run
            try (SwanLabClient sw2 = SwanLabClient.newBuilder()
                    .offline(server)
                    .workspace("test").project("smoke").build()) {
                sw2.init();
                sw2.log(Map.of("loss", 0.5), 1L);
                sw2.finish();
                check("multi-run completed", true);
            }

            // Run 3 — Tensor overload
            try (SwanLabClient sw3 = SwanLabClient.newBuilder()
                    .offline(server)
                    .workspace("test").project("smoke").build()) {
                sw3.init();
                try {
                    Tensor img = AbstractTensor.create(new byte[1*3*8*8], new long[]{1,3,8,8});
                    sw3.logImage("tensor_img", img, 0L);
                    check("logImage Tensor overload", true);
                    img.close();
                } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
                    check("logImage Tensor (native lib missing — skip)", true);
                }
                try {
                    Tensor wav = AbstractTensor.create(new float[1600], new long[]{1, 1600});
                    sw3.logAudio("wav_tensor", wav, 16000, 0L);
                    check("logAudio Tensor overload", true);
                    wav.close();
                } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
                    check("logAudio Tensor (native lib missing — skip)", true);
                }
                try {
                    Tensor heat = AbstractTensor.create(new float[8*8], new long[]{8, 8});
                    sw3.logHeatmap("tensor_cm", heat, 0L);
                    check("logHeatmap Tensor overload", true);
                    heat.close();
                } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
                    check("logHeatmap Tensor (native lib missing — skip)", true);
                }
                sw3.finish();
            }

            // Run 4 — latency
            try (SwanLabClient sw4 = SwanLabClient.newBuilder()
                    .offline(server)
                    .workspace("bench").project("perf").build()) {
                sw4.init();
                Map<String, Number> m4 = new LinkedHashMap<>();
                m4.put("loss", 0.1);
                m4.put("acc", 0.9);
                long t0 = System.nanoTime();
                for (int i = 0; i < 1000; i++) {
                    sw4.log(m4, i);
                }
                long dur = (System.nanoTime() - t0) / 1_000_000;
                check("1000 logs in " + dur + " ms (avg " + (dur/1000.0) + " ms/log)", dur < 60_000);
                sw4.finish();
            }

            // Dashboard
            HttpURLConnection conn = (HttpURLConnection) URI.create(server.uiUrl() + "/").toURL().openConnection();
            conn.setConnectTimeout(2000);
            int code = conn.getResponseCode();
            check("dashboard HTTP " + code, code == 200);
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("SwanLab self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static byte[] dummyPng() {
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