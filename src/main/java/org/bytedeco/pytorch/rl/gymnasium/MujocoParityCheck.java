/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Bit-exactness check of {@code InvertedPendulum-v5} against a Python reference.
 *
 * <p>The reference file is produced by:</p>
 *
 * <pre>{@code
 * env = gym.make("InvertedPendulum-v5")
 * obs, info = env.reset(seed=42)
 * rows = [list(map(float, obs))]
 * for a in [0.3, -0.7, 0.9, 0.0, 0.5, -0.2, 0.8, -1.0]:
 *     obs, r, term, trunc, info = env.step(np.array([a]))
 *     rows.append(list(map(float, obs)) + [float(r), 1.0 if term else 0.0, 1.0 if trunc else 0.0])
 * }</pre>
 */
public final class MujocoParityCheck {

    private MujocoParityCheck() {
    }

    public static void main(String[] args) throws Exception {
        Path refPath = Path.of(args.length > 0 ? args[0] : "/tmp/pend_ref.json");
        if (!Files.exists(refPath)) {
            System.out.println("[SKIP] reference file not found: " + refPath);
            System.exit(0);
        }
        String json = Files.readString(refPath);
        double[][] rows = readRows(json);

        System.out.println("reference rows: " + rows.length);

        int failures = 0;
        double maxDelta = 0.0;

        Env<double[], double[]> env = Gymnasium.make("InvertedPendulum-v5");
        try {
            org.bytedeco.pytorch.rl.gymnasium.core.ObsResult<double[]> res =
                    env.reset(42, null);
            double[] obs = res.observation();

            failures += compare("reset obs", obs, rows[0], 0);
            maxDelta = Math.max(maxDelta, maxAbsDiff(obs, rows[0]));

            double[] acts = {0.3, -0.7, 0.9, 0.0, 0.5, -0.2, 0.8, -1.0};
            for (int i = 0; i < acts.length; i++) {
                org.bytedeco.pytorch.rl.gymnasium.core.StepResult<double[]> step =
                        env.step(new double[]{acts[i]});
                double[] got = step.observation();
                // The reference row is [obs…, reward, terminated, truncated].
                double[] refObs = new double[got.length];
                System.arraycopy(rows[i + 1], 0, refObs, 0, got.length);
                double[] ref = rows[i + 1];

                failures += compare("step " + i + " obs", got, refObs, 0);
                maxDelta = Math.max(maxDelta, maxAbsDiff(got, refObs));

                failures += check("step " + i + " reward", step.reward(), ref[4]);
                failures += check("step " + i + " terminated",
                        step.terminated() ? 1.0 : 0.0, ref[5]);
                failures += check("step " + i + " truncated",
                        step.truncated() ? 1.0 : 0.0, ref[6]);
            }
        } finally {
            env.close();
        }

        System.out.println();
        System.out.println("max |Δ| : " + maxDelta);
        System.out.println(failures == 0
                ? "BIT-EXACT ✔ (InvertedPendulum-v5 matched Python to the last bit)"
                : failures + " MISMATCH(ES)");
        System.exit(failures == 0 ? 0 : 1);
    }

    private static double maxAbsDiff(double[] a, double[] b) {
        double m = 0.0;
        int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) {
            m = Math.max(m, Math.abs(a[i] - b[i]));
        }
        return m;
    }

    private static int compare(String what, double[] got, double[] ref, int tol) {
        if (got.length != ref.length) {
            System.out.println("[FAIL] " + what + ": length " + got.length + " vs " + ref.length);
            return 1;
        }
        int bad = 0;
        for (int i = 0; i < ref.length; i++) {
            double d = Math.abs(got[i] - ref[i]);
            if (d > tol) {
                System.out.printf("[FAIL] %s[%d]: java=%.17g python=%.17g delta=%.3e%n",
                        what, i, got[i], ref[i], d);
                bad++;
            }
        }
        if (bad == 0) {
            System.out.println("[ OK ] " + what);
        }
        return bad;
    }

    private static int check(String what, double got, double expected) {
        if (got == expected) {
            System.out.println("[ OK ] " + what + " = " + got);
            return 0;
        }
        System.out.printf("[FAIL] %s: java=%s python=%s%n", what, got, expected);
        return 1;
    }

    /** Extract the {@code rows} array of the reference JSON. */
    private static double[][] readRows(String json) {
        int start = json.indexOf("\"rows\"");
        if (start < 0) {
            throw new IllegalArgumentException("\"rows\" not found in reference");
        }
        int lb = json.indexOf('[', start);
        int rb = json.lastIndexOf(']');
        String body = json.substring(lb + 1, rb);

        java.util.List<double[]> rows = new java.util.ArrayList<>();
        Matcher m = Pattern.compile("\\[(.*?)]").matcher(body);
        while (m.find()) {
            String[] parts = m.group(1).split(",");
            double[] row = new double[parts.length];
            for (int i = 0; i < parts.length; i++) {
                row[i] = Double.parseDouble(parts[i].trim());
            }
            rows.add(row);
        }
        return rows.toArray(new double[0][]);
    }
}
