/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.distributed.enums.BackendType;
import org.bytedeco.pytorch.distributed.enums.StoreType;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * Multi-process launcher for {@link DistributedEnterpriseBenchmark}.
 *
 * <p>Spawns {@code worldSize} JVMs, each running one rank, and aggregates the
 * results. Every rank must pass every check; a failure on any rank fails the
 * whole suite, because a distributed trainer that is only correct on rank 0 is
 * not correct.
 */
public final class DistributedEnterpriseLauncher {

    private DistributedEnterpriseLauncher() {}

    public static void main(String[] args) throws Exception {
        int worldSize = args.length > 0 ? Integer.parseInt(args[0]) : 2;

        // A shared FileStore path is the rendezvous point for all ranks.
        // The name must be unique per launch: concurrent launches that share
        // one store file would collide on their rendezvous keys.
        Path storePath = Paths.get(System.getProperty("java.io.tmpdir"),
                "vista-dist-bench-" + System.nanoTime());
        Files.createDirectories(storePath.getParent());

        String cp = System.getProperty("java.class.path");
        String javaBin = System.getProperty("java.home") + "/bin/java";

        // The log directory must ALSO be unique per launch, otherwise a
        // concurrent run overwrites the previous run's rank logs and the
        // aggregated report mixes two different jobs.
        Path logDir = Paths.get(System.getProperty("java.io.tmpdir"),
                "vista-dist-bench-logs-" + System.nanoTime());
        Files.createDirectories(logDir);

        System.out.println("Launching " + worldSize + " ranks (worldSize=" + worldSize
                + ", store=" + storePath + ")");

        List<Process> procs = new ArrayList<>();
        List<Path> logs = new ArrayList<>();
        long start = System.currentTimeMillis();

        for (int rank = 0; rank < worldSize; rank++) {
            Path log = logDir.resolve("rank" + rank + ".log");
            logs.add(log);
            ProcessBuilder pb = new ProcessBuilder(
                    javaBin,
                    "-cp", cp,
                    "--add-modules", "jdk.incubator.vector",
                    "org.bytedeco.pytorch.samples.DistributedEnterpriseBenchmark",
                    String.valueOf(rank), String.valueOf(worldSize), storePath.toString());
            pb.redirectErrorStream(true);
            pb.redirectOutput(log.toFile());
            procs.add(pb.start());
        }

        int failures = 0;
        for (int rank = 0; rank < worldSize; rank++) {
            Process p = procs.get(rank);
            boolean finished = p.waitFor(300, TimeUnit.SECONDS);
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
            System.out.println("  rank " + rank + ": exit=" + code
                    + " pass=" + pass + " fail=" + fail);
            if (code != 0) {
                failures++;
                for (String line : text.split("\n")) {
                    if (line.contains("\u2717")) System.out.println("      " + line.trim());
                }
            }
        }

        // Print the benchmark report produced by rank 0.
        String rank0 = Files.readString(logs.get(0));
        int idx = rank0.indexOf("=== BENCHMARK REPORT ===");
        if (idx >= 0) {
            System.out.println();
            System.out.println(rank0.substring(idx));
        }

        long elapsed = System.currentTimeMillis() - start;
        System.out.println();
        System.out.println("========================================================================");
        System.out.println("  分布式企业级压测: " + (failures == 0 ? "全部通过" : "存在失败"));
        System.out.println("  ranks=" + worldSize + "  耗时=" + elapsed + "ms");
        System.out.println("  日志目录: " + logDir);
        System.out.println("========================================================================");
        System.exit(failures == 0 ? 0 : 1);
    }

    private static long count(String text, String needle) {
        long n = 0;
        int i = 0;
        while ((i = text.indexOf(needle, i)) >= 0) {
            n++;
            i += needle.length();
        }
        return n;
    }
}
