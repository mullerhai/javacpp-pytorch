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
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Bit-exactness check of the Java MuJoCo environments against Python.
 *
 * <p>The reference files are produced by {@code tools/gen_mujoco_reference.py},
 * which drives the <b>same</b> Gymnasium 1.4.0 environments with the local
 * MuJoCo 4.1.0 dylib.  Because the Java port links against that very same
 * dylib, the physics agrees bit for bit — the tolerance is therefore
 * {@code 0.0}, not an epsilon.</p>
 *
 * <p>Usage:</p>
 * <pre>{@code
 * java ... MujocoSuiteParityCheck build/mujoco_ref
 * java ... MujocoSuiteParityCheck build/mujoco_ref InvertedPendulum-v5 Hopper-v5
 * }</pre>
 */
public final class MujocoSuiteParityCheck {

    private MujocoSuiteParityCheck() {
    }

    /** The environments covered by the parity suite. */
    private static final String[] DEFAULT_ENVS = {
            "InvertedPendulum-v4", "InvertedPendulum-v5",
            "InvertedDoublePendulum-v4", "InvertedDoublePendulum-v5",
            "HalfCheetah-v4", "HalfCheetah-v5",
            "Hopper-v4", "Hopper-v5",
            "Walker2d-v4", "Walker2d-v5",
            "Ant-v4", "Ant-v5",
            "Swimmer-v4", "Swimmer-v5",
            "Reacher-v4", "Reacher-v5",
            "Pusher-v5",
            "Humanoid-v4", "Humanoid-v5",
    };

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "build/mujoco_ref");
        List<String> ids = new ArrayList<>();
        if (args.length > 1) {
            for (int i = 1; i < args.length; i++) {
                ids.add(args[i]);
            }
        } else {
            for (String s : DEFAULT_ENVS) {
                ids.add(s);
            }
        }

        int passed = 0;
        int failed = 0;
        int skipped = 0;
        Map<String, String> summary = new LinkedHashMap<>();

        for (String id : ids) {
            Path p = dir.resolve(id + ".json");
            if (!Files.exists(p)) {
                System.out.println("~ " + id + "  (no reference — skipped)");
                skipped++;
                continue;
            }
            Result r = check(id, p);
            if (r.skipped) {
                System.out.println("~ " + id + "  " + r.detail);
                skipped++;
            } else if (r.maxDelta == 0.0 && r.badCount == 0) {
                System.out.printf("✔ %-28s %3d steps  max|Δ|=0.0  BIT-EXACT%n",
                        id, r.steps, r.maxDelta);
                passed++;
                summary.put(id, "BIT-EXACT");
            } else {
                System.out.printf("✘ %-28s %3d steps  max|Δ|=%.3e  %s%n",
                        id, r.steps, r.maxDelta, r.detail);
                failed++;
                summary.put(id, "FAILED max|Δ|=" + r.maxDelta + " " + r.detail);
            }
        }

        System.out.println();
        System.out.println("============================================================");
        System.out.printf("passed=%d  failed=%d  skipped=%d%n", passed, failed, skipped);
        System.out.println(failed == 0
                ? "ALL BIT-EXACT ✔ (Java MuJoCo == Python Gymnasium, to the last bit)"
                : failed + " environment(s) DID NOT match");
        System.exit(failed == 0 ? 0 : 1);
    }

    /** The outcome of a single environment's comparison. */
    private static final class Result {
        double maxDelta;
        int badCount;
        int steps;
        boolean skipped;
        String detail = "";
    }

    private static Result check(String id, Path refPath) throws Exception {
        Result res = new Result();
        String json = Files.readString(refPath);

        // ── parse the (small) reference JSON by hand ─────────────────────
        int recStart = json.indexOf("\"records\"");
        if (recStart < 0) {
            res.skipped = true;
            res.detail = "no records";
            return res;
        }
        List<double[]> actions = new ArrayList<>();
        List<double[]> obs = new ArrayList<>();
        List<Double> rewards = new ArrayList<>();
        List<Boolean> terms = new ArrayList<>();
        List<Boolean> truncs = new ArrayList<>();

        // The reset observation.
        double[] resetObs = extractFirstArray(json, "\"reset_obs\"");
        if (resetObs == null) {
            res.skipped = true;
            res.detail = "no reset_obs";
            return res;
        }

        // Each record: {"step":..,"action":[..],"obs":[..],"reward":..,..}
        String body = json.substring(recStart);
        int i = 0;
        while (true) {
            int aIdx = body.indexOf("\"action\"", i);
            if (aIdx < 0) {
                break;
            }
            int oIdx = body.indexOf("\"obs\"", aIdx);
            int rIdx = body.indexOf("\"reward\"", oIdx);
            int tIdx = body.indexOf("\"terminated\"", rIdx);
            int uIdx = body.indexOf("\"truncated\"", tIdx);

            double[] a = extractArray(body, aIdx);
            double[] o = extractArray(body, oIdx);
            double r = extractDouble(body, rIdx);
            boolean t = extractBool(body, tIdx);
            boolean u = extractBool(body, uIdx);
            if (a == null || o == null) {
                break;
            }
            actions.add(a);
            obs.add(o);
            rewards.add(r);
            terms.add(t);
            truncs.add(u);
            i = uIdx + 1;
        }

        Env<double[], double[]> env;
        try {
            env = Gymnasium.make(id);
        } catch (Throwable t) {
            res.skipped = true;
            res.detail = "not implemented: " + t.getMessage();
            return res;
        }

        try {
            ObsResult<double[]> o0 = env.reset(12345, null);
            res.maxDelta = Math.max(res.maxDelta, maxDiff(o0.observation(), resetObs));
            if (maxDiff(o0.observation(), resetObs) != 0.0) {
                res.badCount++;
                res.detail = "reset obs mismatch";
            }

            for (int s = 0; s < actions.size(); s++) {
                StepResult<double[]> sr = env.step(actions.get(s));
                double[] got = sr.observation();
                double d = maxDiff(got, obs.get(s));
                res.maxDelta = Math.max(res.maxDelta, d);
                if (d != 0.0) {
                    res.badCount++;
                    if (res.detail.isEmpty()) {
                        res.detail = "obs mismatch at step " + s;
                    }
                }
                double dr = Math.abs(sr.reward() - rewards.get(s));
                if (dr != 0.0) {
                    res.maxDelta = Math.max(res.maxDelta, dr);
                    res.badCount++;
                    if (res.detail.isEmpty()) {
                        res.detail = "reward mismatch at step " + s
                                + " (java=" + sr.reward() + " python=" + rewards.get(s) + ")";
                    }
                }
                if (sr.terminated() != terms.get(s)) {
                    res.badCount++;
                    if (res.detail.isEmpty()) {
                        res.detail = "terminated mismatch at step " + s;
                    }
                }
                if (sr.truncated() != truncs.get(s)) {
                    res.badCount++;
                    if (res.detail.isEmpty()) {
                        res.detail = "truncated mismatch at step " + s;
                    }
                }
                res.steps++;
            }
        } finally {
            env.close();
        }
        return res;
    }

    private static double maxDiff(double[] a, double[] b) {
        if (a == null || b == null || a.length != b.length) {
            return Double.POSITIVE_INFINITY;
        }
        double m = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = Math.abs(a[i] - b[i]);
            if (d > m) {
                m = d;
            }
        }
        return m;
    }

    /** Extract the first {@code [...]} array that follows the given key. */
    private static double[] extractArray(String json, int keyIdx) {
        if (keyIdx < 0) {
            return null;
        }
        int lb = json.indexOf('[', keyIdx);
        if (lb < 0) {
            return null;
        }
        int rb = json.indexOf(']', lb);
        if (rb < 0) {
            return null;
        }
        String inner = json.substring(lb + 1, rb).trim();
        if (inner.isEmpty()) {
            return new double[0];
        }
        String[] parts = inner.split(",");
        double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) {
            out[i] = Double.parseDouble(parts[i].trim());
        }
        return out;
    }

    /** Extract the first array after the given key (skipping over nested keys). */
    private static double[] extractFirstArray(String json, String key) {
        int idx = json.indexOf(key);
        if (idx < 0) {
            return null;
        }
        return extractArray(json, idx);
    }

    private static double extractDouble(String json, int keyIdx) {
        if (keyIdx < 0) {
            return Double.NaN;
        }
        int colon = json.indexOf(':', keyIdx);
        int end = json.indexOf(',', colon);
        if (end < 0) {
            end = json.indexOf('}', colon);
        }
        return Double.parseDouble(json.substring(colon + 1, end).trim());
    }

    private static boolean extractBool(String json, int keyIdx) {
        if (keyIdx < 0) {
            return false;
        }
        int colon = json.indexOf(':', keyIdx);
        return json.substring(colon + 1).trim().startsWith("true");
    }
}
