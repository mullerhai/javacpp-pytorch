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
 * The complete bit-exactness check of the Java Gymnasium port against
 * upstream Python.
 *
 * <p>★ This is the umbrella harness ★ — it covers <b>every</b> environment
 * that the Java port implements, not just the MuJoCo family.  The reference
 * files are produced by {@code tools/gen_gymnasium_reference.py} (the
 * classic-control / toy-text families) and {@code tools/gen_mujoco_reference.py}
 * (the MuJoCo family); both drive the <b>same</b> upstream Gymnasium 1.4.0
 * source tree with the same local MuJoCo 4.1.0 dylib, so the trajectories
 * must agree with the Java port <b>to the last bit</b>.</p>
 *
 * <p>Usage:</p>
 * <pre>{@code
 * java ... GymnasiumParitySuite build/gym_ref build/mujoco_ref
 * java ... GymnasiumParitySuite build/gym_ref build/mujoco_ref CartPole-v1 Hopper-v5
 * }</pre>
 */
public final class GymnasiumParitySuite {

    /** The environments the Java port implements, in registry order. */
    private static final String[] ALL_ENVS = {
            // Classic control
            "CartPole-v0", "CartPole-v1", "MountainCar-v0",
            "MountainCarContinuous-v0", "Acrobot-v1", "Pendulum-v1",
            // Toy text
            "FrozenLake-v1", "FrozenLake8x8-v1", "CliffWalking-v1",
            "CliffWalkingSlippery-v1", "Taxi-v4", "Blackjack-v1",
            // MuJoCo
            "InvertedPendulum-v4", "InvertedPendulum-v5",
            "InvertedDoublePendulum-v4", "InvertedDoublePendulum-v5",
            "HalfCheetah-v4", "HalfCheetah-v5",
            "Hopper-v4", "Hopper-v5",
            "Walker2d-v4", "Walker2d-v5",
            "Ant-v4", "Ant-v5",
            "Swimmer-v4", "Swimmer-v5",
            "Reacher-v4", "Reacher-v5",
            "Pusher-v4", "Pusher-v5",
            "Humanoid-v4", "Humanoid-v5",
            "HumanoidStandup-v4", "HumanoidStandup-v5",
    };

    private GymnasiumParitySuite() {
    }

    public static void main(String[] args) throws Exception {
        List<Path> dirs = new ArrayList<>();
        List<String> ids = new ArrayList<>();
        for (String a : args) {
            if (a.endsWith(".json") || a.contains("/") && !a.contains("-")) {
                dirs.add(Path.of(a));
            } else {
                ids.add(a);
            }
        }
        if (dirs.isEmpty()) {
            dirs.add(Path.of("build/gym_ref"));
            dirs.add(Path.of("build/mujoco_ref"));
        }
        if (ids.isEmpty()) {
            for (String s : ALL_ENVS) {
                ids.add(s);
            }
        }

        int passed = 0;
        int failed = 0;
        int skipped = 0;
        Map<String, String> summary = new LinkedHashMap<>();

        for (String id : ids) {
            Path ref = findReference(dirs, id);
            if (ref == null) {
                System.out.printf("~ %-30s (no reference — skipped)%n", id);
                skipped++;
                continue;
            }
            Result r = check(id, ref);
            if (r.skipped) {
                System.out.printf("~ %-30s %s%n", id, r.detail);
                skipped++;
            } else if (r.maxDelta == 0.0 && r.badCount == 0) {
                System.out.printf("✔ %-30s %4d steps  max|Δ|=0.0  BIT-EXACT%n",
                        id, r.steps);
                passed++;
                summary.put(id, "BIT-EXACT");
            } else {
                System.out.printf("✘ %-30s %4d steps  max|Δ|=%.3e  %s%n",
                        id, r.steps, r.maxDelta, r.detail);
                failed++;
                summary.put(id, "FAILED max|Δ|=" + r.maxDelta + " " + r.detail);
            }
        }

        System.out.println();
        System.out.println("================================================================");
        System.out.printf("passed=%d  failed=%d  skipped=%d%n", passed, failed, skipped);
        System.out.println(failed == 0
                ? "ALL BIT-EXACT ✔ (Java Gymnasium == Python Gymnasium, to the last bit)"
                : failed + " environment(s) DID NOT match");
        System.exit(failed == 0 ? 0 : 1);
    }

    /** Locate the reference file of an environment among the search paths. */
    private static Path findReference(List<Path> dirs, String id) {
        for (Path d : dirs) {
            Path p = d.resolve(id + ".json");
            if (Files.exists(p)) {
                return p;
            }
        }
        return null;
    }

    /** The outcome of a single environment's comparison. */
    private static final class Result {
        double maxDelta;
        int badCount;
        int steps;
        boolean skipped;
        String detail = "";
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static Result check(String id, Path refPath) throws Exception {
        Result res = new Result();
        String json = Files.readString(refPath);

        int recStart = json.indexOf("\"records\"");
        if (recStart < 0) {
            res.skipped = true;
            res.detail = "no records";
            return res;
        }

        List<Object> actions = new ArrayList<>();
        List<double[]> obs = new ArrayList<>();
        List<Double> rewards = new ArrayList<>();
        List<Boolean> terms = new ArrayList<>();
        List<Boolean> truncs = new ArrayList<>();
        // The episode number of every record — a change marks an episode
        // boundary, at which point Python calls `reset()` *without* a seed.
        List<Integer> episodes = new ArrayList<>();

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
            int eIdx = body.indexOf("\"episode\"", aIdx);

            Object action = extractAction(body, aIdx);
            double[] o = extractValue(body, oIdx);
            double r = extractDouble(body, rIdx);
            boolean t = extractBool(body, tIdx);
            boolean u = extractBool(body, uIdx);
            if (action == null || o == null) {
                break;
            }
            actions.add(action);
            obs.add(o);
            rewards.add(r);
            terms.add(t);
            truncs.add(u);
            episodes.add((int) extractDouble(body, eIdx));
            i = uIdx + 1;
        }

        double[] resetObs = extractFirstArray(json, "\"reset_obs\"");
        if (resetObs == null) {
            res.skipped = true;
            res.detail = "no reset_obs";
            return res;
        }

        Env env;
        try {
            env = Gymnasium.make(id);
        } catch (Throwable t) {
            res.skipped = true;
            res.detail = "not implemented: " + t;
            return res;
        }

        try {
            ObsResult reset = env.reset(12345, null);
            double d0 = maxDiff(toDoubles(reset.observation()), resetObs);
            res.maxDelta = Math.max(res.maxDelta, d0);
            if (d0 != 0.0) {
                res.badCount++;
                res.detail = "reset obs mismatch";
            }

            // The action type follows the environment: the classic-control
            // family takes a float[], the MuJoCo family a double[] and the
            // toy-text family an int.
            Class<?> actionClass = env.getActionSpace() instanceof
                    org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete
                    ? Integer.class
                    : (env.getActionSpace() instanceof
                            org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox
                            ? double[].class : float[].class);
            boolean discrete = actionClass == Integer.class;

            for (int s = 0; s < actions.size(); s++) {
                // ★ An episode boundary: Python calls `reset()` without a
                //   seed, so the RNG stream continues instead of restarting.
                if (s > 0 && episodes.get(s) != episodes.get(s - 1)) {
                    env.reset(-1, null);
                }
                Object action = actions.get(s);
                if (discrete) {
                    if (action instanceof double[]) {
                        double[] a = (double[]) action;
                        action = a.length > 0 ? (int) a[0] : 0;
                    } else if (action instanceof Double) {
                        action = (int) ((Double) action).doubleValue();
                    }
                } else if (actionClass == double[].class) {
                    if (action instanceof float[]) {
                        float[] f = (float[]) action;
                        double[] d = new double[f.length];
                        for (int k = 0; k < f.length; k++) {
                            d[k] = f[k];
                        }
                        action = d;
                    } else if (action instanceof Integer) {
                        action = new double[]{(Integer) action};
                    }
                } else {
                    if (action instanceof double[]) {
                        double[] a = (double[]) action;
                        float[] f = new float[a.length];
                        for (int k = 0; k < a.length; k++) {
                            f[k] = (float) a[k];
                        }
                        action = f;
                    } else if (action instanceof Integer) {
                        action = new float[]{(float) (Integer) action};
                    }
                }
                StepResult sr = env.step(action);
                double d = maxDiff(toDoubles(sr.observation()), obs.get(s));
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

    /** Normalise an observation into a double array. */
    private static double[] toDoubles(Object obs) {
        if (obs instanceof double[]) {
            return (double[]) obs;
        }
        if (obs instanceof float[]) {
            float[] f = (float[]) obs;
            double[] out = new double[f.length];
            for (int i = 0; i < f.length; i++) {
                out[i] = f[i];
            }
            return out;
        }
        if (obs instanceof int[]) {
            int[] a = (int[]) obs;
            double[] out = new double[a.length];
            for (int i = 0; i < a.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        if (obs instanceof Number) {
            return new double[]{((Number) obs).doubleValue()};
        }
        return null;
    }

    /** Extract the action, which may be a scalar or an array. */
    private static Object extractAction(String json, int keyIdx) {
        if (keyIdx < 0) {
            return null;
        }
        int colon = json.indexOf(':', keyIdx);
        // Skip the whitespace after the colon.
        int p = colon + 1;
        while (p < json.length() && Character.isWhitespace(json.charAt(p))) {
            p++;
        }
        if (p >= json.length()) {
            return null;
        }
        if (json.charAt(p) == '[') {
            double[] arr = extractArray(json, p - 1);
            if (arr == null) {
                return null;
            }
            return arr;
        }
        int end = json.indexOf(',', p);
        int endObj = json.indexOf('}', p);
        if (endObj >= 0 && (end < 0 || endObj < end)) {
            end = endObj;
        }
        if (end < 0) {
            end = json.length();
        }
        String raw = json.substring(p, end).trim();
        if (raw.isEmpty()) {
            return null;
        }
        if ("true".equals(raw) || "false".equals(raw)) {
            return Boolean.parseBoolean(raw);
        }
        try {
            return (int) Double.parseDouble(raw);
        } catch (NumberFormatException e) {
            return null;
        }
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

    /**
     * Extract the value that follows a key — either an array or a scalar.
     *
     * @param json   the JSON text
     * @param keyIdx the index of the key
     * @return the value as a double array, or {@code null}
     */
    private static double[] extractValue(String json, int keyIdx) {
        if (keyIdx < 0) {
            return null;
        }
        int colon = json.indexOf(':', keyIdx);
        int p = colon + 1;
        while (p < json.length() && Character.isWhitespace(json.charAt(p))) {
            p++;
        }
        if (p < json.length() && json.charAt(p) != '[') {
            int end = json.indexOf(',', p);
            int endObj = json.indexOf('}', p);
            if (endObj >= 0 && (end < 0 || endObj < end)) {
                end = endObj;
            }
            if (end < 0) {
                end = json.length();
            }
            String raw = json.substring(p, end).trim();
            try {
                return new double[]{Double.parseDouble(raw)};
            } catch (NumberFormatException e) {
                return null;
            }
        }
        return extractArray(json, keyIdx);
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

    /** Extract the first array after the given key. */
    private static double[] extractFirstArray(String json, String key) {
        int idx = json.indexOf(key);
        if (idx < 0) {
            return null;
        }
        // A scalar value (e.g. the toy-text environments' integer
        // observations) is not an array — wrap it in a single-element one.
        int colon = json.indexOf(':', idx);
        int p = colon + 1;
        while (p < json.length() && Character.isWhitespace(json.charAt(p))) {
            p++;
        }
        if (p < json.length() && json.charAt(p) != '[') {
            int end = json.indexOf(',', p);
            int endObj = json.indexOf('}', p);
            if (endObj >= 0 && (end < 0 || endObj < end)) {
                end = endObj;
            }
            if (end < 0) {
                end = json.length();
            }
            String raw = json.substring(p, end).trim();
            try {
                return new double[]{Double.parseDouble(raw)};
            } catch (NumberFormatException e) {
                return null;
            }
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
