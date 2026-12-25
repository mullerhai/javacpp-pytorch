/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

/** Launcher for {@link VerifyTensorParallelParity}: one JVM per rank. */
public final class VerifyTensorParallelParityLauncher {

    private VerifyTensorParallelParityLauncher() {}

    public static void main(String[] args) throws Exception {
        int worldSize = args.length > 0 ? Integer.parseInt(args[0]) : 2;

        Path storeDir = Paths.get(System.getProperty("java.io.tmpdir"),
                "vista-tp-store-" + System.nanoTime());
        Files.createDirectories(storeDir);
        Path storeFile = storeDir.resolve("store");

        String cp = System.getProperty("java.class.path");
        String javaBin = System.getProperty("java.home") + "/bin/java";

        Path logDir = Paths.get(System.getProperty("java.io.tmpdir"), "vista-tp-logs");
        Files.createDirectories(logDir);

        List<Process> procs = new ArrayList<>();
        List<Path> logs = new ArrayList<>();
        long start = System.currentTimeMillis();

        for (int rank = 0; rank < worldSize; rank++) {
            Path log = logDir.resolve("rank" + rank + ".log");
            logs.add(log);
            ProcessBuilder pb = new ProcessBuilder(
                    javaBin, "-cp", cp,
                    "--add-modules", "jdk.incubator.vector",
                    "org.bytedeco.pytorch.samples.VerifyTensorParallelParity",
                    String.valueOf(rank), String.valueOf(worldSize), storeFile.toString());
            pb.redirectErrorStream(true);
            pb.redirectOutput(log.toFile());
            procs.add(pb.start());
        }

        int failures = 0;
        for (int rank = 0; rank < worldSize; rank++) {
            Process p = procs.get(rank);
            boolean finished = p.waitFor(180, TimeUnit.SECONDS);
            if (!finished) {
                System.out.println("  rank " + rank + " TIMED OUT");
                p.destroyForcibly();
                failures++;
                continue;
            }
            int code = p.exitValue();
            String text = Files.readString(logs.get(rank));
            long pass = count(text, "  \u2713 ");
            long fail = count(text, "  \u2717 ");
            System.out.println("  rank " + rank + ": exit=" + code + " pass=" + pass + " fail=" + fail);
            if (code != 0) {
                failures++;
                for (String line : text.split("\n")) {
                    if (line.contains("\u2717")) System.out.println("      " + line.trim());
                }
            }
        }

        System.out.println();
        System.out.println("========================================================================");
        System.out.println("  TP 数值一致性验证: " + (failures == 0 ? "全部通过" : "存在失败"));
        System.out.println("  ranks=" + worldSize + "  耗时=" + (System.currentTimeMillis() - start) + "ms");
        System.out.println("========================================================================");
        System.exit(failures == 0 ? 0 : 1);
    }

    private static long count(String text, String needle) {
        long n = 0;
        int idx = 0;
        while ((idx = text.indexOf(needle, idx)) >= 0) {
            n++;
            idx += needle.length();
        }
        return n;
    }
}
