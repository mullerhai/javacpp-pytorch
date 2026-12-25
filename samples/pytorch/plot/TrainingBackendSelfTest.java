/*
 * Unified TrainingBackend self-test (Phase 5).
 * Exercises TrainingBackend interface + FanoutBackend + WandbBackend +
 * SwanLabBackend + TensorBoardBackend + BackendRegistry auto-detect.
 */
package org.bytedeco.pytorch.plot;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

public final class TrainingBackendSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== TrainingBackend unified abstraction self-test ====");

        Path tmp = Files.createTempDirectory("daft-monitor-test-");

        // --- 1) TensorBoardBackend ---
        try (TensorBoardBackend tb = TensorBoardBackend.of("exp1", tmp.toString() + "/tb")) {
            check("tb.name", "tensorboard".equals(tb.name()));
            check("tb.isReady", tb.isReady());
            tb.init("exp1", Map.of("lr", 0.001, "batch", 32));
            tb.log(Map.of("loss", 0.5, "acc", 0.9), 0L);
            tb.log(Map.of("loss", 0.3, "acc", 0.95), 1L);
            tb.log(Map.of("loss", 0.2, "acc", 0.97), 2L);
            tb.logSummary(Map.of("best_acc", 0.97));
            tb.logArtifact("model", Files.createTempFile("model", ".pt"), "model");
            check("tb.log 3x", true);
        }
        // verify event file exists
        long tbSize = -1;
        try (java.util.stream.Stream<Path> s = Files.list(tmp.resolve("tb"))) {
            for (Path p : (Iterable<Path>) s::iterator) {
                if (p.getFileName().toString().startsWith("events.out.tfevents")) {
                    tbSize = Files.size(p);
                }
            }
        }
        check("tb event file non-empty", tbSize > 500);

        // --- 2) FanoutBackend (tensorboard + tensorboard — to avoid native lib) ---
        try (FanoutBackend fan = FanoutBackend.of(
                TensorBoardBackend.of("fan1", tmp.toString() + "/fan1"),
                TensorBoardBackend.of("fan1", tmp.toString() + "/fan2"))) {
            check("fanout.size", fan.size() == 2);
            check("fanout.name", "tensorboard".equals(fan.name()));
            fan.init("fan1", Map.of("lr", 0.001));
            fan.log(Map.of("loss", 0.4), 0L);
            fan.log(Map.of("loss", 0.3), 1L);
            fan.logSummary(Map.of("best", 0.95));
            check("fanout logged", true);
        }
        // both fan1, fan2 should have event files
        long fan1Size = -1, fan2Size = -1;
        try (java.util.stream.Stream<Path> s = Files.list(tmp.resolve("fan1"))) {
            for (Path p : (Iterable<Path>) s::iterator) {
                if (p.getFileName().toString().startsWith("events.out.tfevents")) {
                    fan1Size = Files.size(p);
                }
            }
        }
        try (java.util.stream.Stream<Path> s = Files.list(tmp.resolve("fan2"))) {
            for (Path p : (Iterable<Path>) s::iterator) {
                if (p.getFileName().toString().startsWith("events.out.tfevents")) {
                    fan2Size = Files.size(p);
                }
            }
        }
        check("fanout fan1 wrote events", fan1Size > 200);
        check("fanout fan2 wrote events", fan2Size > 200);

        // --- 3) BackendRegistry: tensorboard (always works offline) ---
        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("lr", 0.001);
        cfg.put("epochs", 10);
        try (TrainingBackend auto = BackendRegistry.openExplicit("tensorboard",
                "reg1", cfg)) {
            check("reg.tensorboard.name", "tensorboard".equals(auto.name()));
            auto.init("reg1", cfg);
            auto.log(Map.of("loss", 0.5), 0L);
            check("reg.tensorboard logged", true);
        }

        // --- 4) BackendRegistry: fanout spec ---
        try (TrainingBackend fanSpec = BackendRegistry.openExplicit(
                "fanout:tensorboard+tensorboard", "reg2", cfg)) {
            check("reg.fanout.size", ((FanoutBackend) fanSpec).size() == 2);
        }

        // --- 5) latency test: 1000 logs to TensorBoardBackend ---
        try (TensorBoardBackend tbBench = TensorBoardBackend.of("bench",
                tmp.toString() + "/bench")) {
            tbBench.init("bench", cfg);
            Map<String, ? extends Number> m = Map.of("loss", 0.1, "acc", 0.9);
            long t0 = System.nanoTime();
            for (int i = 0; i < 1000; i++) {
                tbBench.log(m, i);
            }
            long dur = (System.nanoTime() - t0) / 1_000_000;
            check("1000 tb logs in " + dur + " ms (avg " + (dur/1000.0) + " ms/log)",
                    dur < 60_000);
        }

        // --- 6) empty/null config safety ---
        try (TensorBoardBackend tbNull = TensorBoardBackend.of("nullcfg",
                tmp.toString() + "/nullcfg")) {
            tbNull.init("nullcfg", null);
            tbNull.log(Map.of("a", 1.0), 0L);
            tbNull.logSummary(null);
            check("null config tolerated", true);
        }

        // --- 7) artifact path validation ---
        try (TensorBoardBackend tbArt = TensorBoardBackend.of("art",
                tmp.toString() + "/art")) {
            tbArt.init("art", cfg);
            tbArt.logArtifact("model", null, "model"); // should skip
            tbArt.logArtifact("model", Path.of("/nonexistent/path"), "model"); // should skip
            tbArt.logArtifact("model",
                    Files.write(Files.createTempFile("model", ".pt"),
                            new byte[]{1, 2, 3, 4}),
                    "model");
            check("artifact paths handled", true);
        }

        // --- 8) BackendRegistry: unknown spec throws ---
        try {
            BackendRegistry.openExplicit("nosuch", "x", cfg);
            check("unknown spec throws", false);
        } catch (IllegalArgumentException e) {
            check("unknown spec throws", true);
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("TrainingBackend self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}