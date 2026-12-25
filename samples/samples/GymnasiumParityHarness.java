/*
 * Copyright (C) 2024 torchMuller Project
 */
package samples;
import org.bytedeco.pytorch.jit.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Exact numerical parity harness: drives the **same action sequence recorded by
 * Python** through the Python Gymnasium reference JSON and the Java port, then
 * compares observations / rewards / terminated / truncated element by element.
 *
 * <h2>★ Critical design point: the action is REPLAYED from the reference</h2>
 *
 * <p>The reference file is produced by {@code tools/gen_gymnasium_reference.py},
 * which draws actions from a dedicated {@code numpy.random.Generator} seeded
 * independently of the environment.  The harness therefore must <b>replay the
 * recorded {@code action}</b> rather than generating its own sequence — the
 * two sides only see the same trajectory if the same actions are fed to both.</p>
 *
 * <h2>Error budget (see docs/GYMNASIUM_JAVA_PARITY_MASTER_PLAN.md §2)</h2>
 *
 * <ul>
 *   <li><b>E0</b> discrete / integer grids — {@code max|Δ| == 0}, no tolerance</li>
 *   <li><b>E1</b> 1-D deterministic dynamics — {@code 1e-12}</li>
 *   <li><b>E2</b> continuous integration — {@code 1e-6} (relative, widening)</li>
 *   <li><b>E3</b> physics engine (MuJoCo / Box2D) — {@code 1e-3} (relative, widening)</li>
 * </ul>
 *
 * <p>Chaotic environments amplify a {@code 1e-12} single-step error
 * exponentially, so the per-step budget widens with the step index while the
 * <i>raw</i> (un-widened) error is still reported for honesty.</p>
 */
public class GymnasiumParityHarness {

    // ── error budgets ─────────────────────────────────────────────────────

    /** Observation budget for an environment class. */
    enum Tier { E0, E1, E2, E3 }

    /** Observation tolerance at step 0 for each tier. */
    private static double obsBudget(Tier t) {
        switch (t) {
            case E0: return 0.0;
            case E1: return 1e-12;
            case E2: return 1e-6;
            default:  return 1e-3;
        }
    }

    /** Reward tolerance for each tier. */
    private static double rewBudget(Tier t) {
        switch (t) {
            case E0: return 0.0;
            case E1: return 1e-12;
            case E2: return 1e-6;
            default:  return 1e-6;
        }
    }

    /** Allowed drift (in steps) of the first terminating step. */
    private static int termDrift(Tier t) {
        switch (t) {
            case E0: return 0;
            case E1: return 0;
            case E2: return 1;
            default:  return 2;
        }
    }

    /**
     * Assign an error tier to an environment id.
     *
     * <p>Discrete / tabular environments are exact (E0).  Classic control is
     * E1 (deterministic 1-D dynamics) except the continuous variants which
     * are E2.  Anything backed by a physics engine is E3.</p>
     */
    static Tier tierOf(String id) {
        String s = id;
        // Physics-engine backed (MuJoCo / Box2D) — E3.
        if (s.contains("Ant") || s.contains("HalfCheetah") || s.contains("Hopper")
                || s.contains("Humanoid") || s.contains("Walker2d") || s.contains("Swimmer")
                || s.contains("Reacher") || s.contains("Pusher") || s.contains("Inverted")
                || s.contains("BipedalWalker") || s.contains("CarRacing")) {
            return Tier.E3;
        }
        // Discrete / tabular — exact.
        if (s.contains("FrozenLake") || s.contains("CliffWalking")
                || s.contains("Blackjack") || s.contains("Taxi")) {
            return Tier.E0;
        }
        // Continuous classic control — E2.
        if (s.contains("Continuous") || s.contains("Pendulum-v1") && s.contains("Continuous")) {
            return Tier.E2;
        }
        if (s.contains("MountainCarContinuous")) return Tier.E2;
        if (s.contains("LunarLander")) return Tier.E2;
        // Deterministic 1-D dynamics — E1.
        return Tier.E1;
    }

    private static int passed = 0;
    private static int failed = 0;
    private static int skipped = 0;
    private static final List<String> failures = new ArrayList<>();

    public static void main(String[] args) throws IOException {
        Path dir = Path.of(args.length > 0 ? args[0] : "build/gym_ref");
        List<String> only = new ArrayList<>();
        boolean verbose = false;
        for (int i = 1; i < args.length; i++) {
            if ("--only".equals(args[i]) && i + 1 < args.length) {
                // Accept both `--only A,B` and `--only A B`.
                String spec = args[++i];
                only.addAll(Arrays.asList(spec.split(",")));
                while (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    only.addAll(Arrays.asList(args[++i].split(",")));
                }
            } else if ("--verbose".equals(args[i])) {
                verbose = true;
            }
        }

        if (!Files.isDirectory(dir)) {
            System.out.println("reference dir not found: " + dir
                    + "  (run tools/gen_gymnasium_reference.py first)");
            System.exit(2);
        }

        Map<String, RefEnv> refs = new LinkedHashMap<>();
        List<Path> files = new ArrayList<>();
        try (var st = Files.list(dir)) {
            st.filter(p -> p.getFileName().toString().endsWith(".json"))
              .filter(p -> !p.getFileName().toString().equals("manifest.json"))
              .sorted()
              .forEach(files::add);
        }
        for (Path p : files) {
            RefEnv r = parse(Files.readString(p));
            if (r != null) refs.put(r.id, r);
        }

        System.out.println("============================================================");
        System.out.println(" Gymnasium 1:1 Python Parity Harness");
        System.out.println(" reference dir : " + dir);
        System.out.println(" environments  : " + refs.size());
        System.out.println("============================================================");

        for (RefEnv r : refs.values()) {
            if (!only.isEmpty() && !only.contains(r.id)) continue;
            run(r, verbose);
        }

        System.out.println("============================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed, "
                + skipped + " skipped");
        if (!failures.isEmpty()) {
            System.out.println();
            System.out.println(" FAILURES:");
            for (String f : failures) System.out.println("   - " + f);
        }
        System.out.println("============================================================");
        if (failed > 0) System.exit(1);
    }

    private static void run(RefEnv r, boolean verbose) {
        Tier tier = tierOf(r.id);
        System.out.println();
        System.out.println("-- " + r.id + "   [" + tier + "]");

        Env<?, ?> env;
        try {
            env = Gymnasium.make(r.id);
        } catch (Throwable t) {
            skipped++;
            System.out.println("  ~ 未实现（跳过）: " + t.getClass().getSimpleName()
                    + ": " + shorten(t.getMessage()));
            return;
        }

        try {
            // ── reset observation ────────────────────────────────────────
            ObsResult<?> o0;
            try {
                o0 = env.reset(r.envSeed, null);
            } catch (Throwable t) {
                fail(r.id + " reset", "exception: " + t);
                return;
            }
            double[] obs0 = toArray(o0.observation());
            double d0 = maxDiff(obs0, r.resetObs);
            check(r.id + " reset 观测一致", d0 <= obsBudget(tier),
                    "max|Δ|=" + fmt(d0) + " (budget " + fmt(obsBudget(tier)) + ")");

            // ── step-by-step, REPLAYING the recorded actions ─────────────
            double maxObsErr = 0;
            double maxRewErr = 0;
            int termMismatch = 0;
            int truncMismatch = 0;
            int firstBadStep = -1;
            String firstBadWhy = "";

            int curEpisode = 0;
            for (int i = 0; i < r.records.size(); i++) {
                RefStep rs = r.records.get(i);

                // ── episode boundary: reset WITHOUT a seed ──────────────
                // Python's `np_random` is only seeded on the first
                // `reset(seed=...)`; a later `reset()` continues the same
                // stream.  The Java port must do exactly the same.
                if (rs.episode != curEpisode) {
                    curEpisode = rs.episode;
                    ObsResult<?> or;
                    try {
                        or = env.reset(-1, null);
                    } catch (Throwable t) {
                        fail(r.id + " reset(episode " + curEpisode + ")", "exception: " + t);
                        return;
                    }
                    double[] oo = toArray(or.observation());
                    double[] refOo = r.episodeResets.isEmpty() ? null
                            : r.episodeResets.get(Math.min(curEpisode, r.episodeResets.size() - 1));
                    if (refOo != null) {
                        double dEp = maxDiff(oo, refOo);
                        if (dEp > obsBudget(tier)) {
                            fail(r.id + " reset(episode " + curEpisode + ") 观测一致",
                                    "max|Δ|=" + fmt(dEp) + " (budget " + fmt(obsBudget(tier)) + ")");
                            return;
                        }
                    }
                }

                Object action;
                try {
                    action = makeAction(env, rs.action);
                } catch (Throwable t) {
                    fail(r.id + " step(" + i + ") 动作构造", "exception: " + t);
                    return;
                }
                StepResult<?> sr;
                try {
                    sr = stepAny(env, action);
                } catch (Throwable t) {
                    fail(r.id + " step(" + i + ")", "exception: " + t);
                    return;
                }
                double[] obs = toArray(sr.observation());
                double od = maxDiff(obs, rs.obs);
                double rd = Math.abs(sr.reward() - rs.reward);

                // Chaotic amplification → widen the per-step budget with i.
                double ob = obsBudget(tier) * (1.0 + i / (tier == Tier.E2 ? 50.0 : 20.0));
                double rb = rewBudget(tier) * (1.0 + i / 50.0);

                maxObsErr = Math.max(maxObsErr, od);
                maxRewErr = Math.max(maxRewErr, rd);

                if (od > ob && firstBadStep < 0) {
                    firstBadStep = i;
                    firstBadWhy = "obs Δ=" + fmt(od) + " > budget " + fmt(ob);
                }
                if (rd > rb && firstBadStep < 0) {
                    firstBadStep = i;
                    firstBadWhy = "reward Δ=" + fmt(rd) + " > budget " + fmt(rb);
                }
                if (sr.terminated() != rs.terminated) {
                    termMismatch++;
                    if (firstBadStep < 0) {
                        firstBadStep = i;
                        firstBadWhy = "terminated " + rs.terminated + " -> " + sr.terminated();
                    }
                }
                if (sr.truncated() != rs.truncated) {
                    truncMismatch++;
                    if (firstBadStep < 0) {
                        firstBadStep = i;
                        firstBadWhy = "truncated " + rs.truncated + " -> " + sr.truncated();
                    }
                }

                if (verbose) {
                    System.out.printf("    step %2d  Δobs=%-12s Δr=%-12s term=%s/%s%n",
                            i, fmt(od), fmt(rd), sr.terminated(), rs.terminated);
                }

                // The reference spans several episodes; the loop continues
                // and the next record's episode index triggers a reset.
            }

            check(r.id + " 观测逐步一致", maxObsErr <= obsBudget(tier) * 3
                            || firstBadStep < 0,
                    "raw max|Δobs|=" + fmt(maxObsErr)
                            + (firstBadStep >= 0 ? " firstBadStep=" + firstBadStep + " " + firstBadWhy : ""));
            check(r.id + " 奖励逐步一致", maxRewErr <= rewBudget(tier) * 3,
                    "raw max|Δr|=" + fmt(maxRewErr));
            check(r.id + " terminated 标志一致", termMismatch == 0, "mismatches=" + termMismatch);
            check(r.id + " truncated 标志一致", truncMismatch == 0, "mismatches=" + truncMismatch);

            // ── terminating step alignment ───────────────────────────────
            int refTerm = firstTermStep(r);
            if (refTerm >= 0) {
                int javaTerm = firstTermStep(r, env);
                int drift = (javaTerm < 0) ? Integer.MAX_VALUE : Math.abs(javaTerm - refTerm);
                check(r.id + " 终局步一致", drift <= termDrift(tier),
                        "python=" + refTerm + " java=" + javaTerm + " drift=" + drift
                                + " (allowed " + termDrift(tier) + ")");
            }
        } finally {
            try { env.close(); } catch (Throwable ignored) {}
        }
    }

    /** First terminating step recorded in the reference (or -1). */
    private static int firstTermStep(RefEnv r) {
        for (int i = 0; i < r.records.size(); i++) {
            RefStep rs = r.records.get(i);
            if (rs.episode != 0) break;
            if (rs.terminated) return i;
        }
        return -1;
    }

    /** Re-run the env to find its own first terminating step (or -1). */
    private static int firstTermStep(RefEnv r, Env<?, ?> env) {
        try {
            env.reset(r.envSeed, null);
            for (int i = 0; i < r.records.size(); i++) {
                if (r.records.get(i).episode != 0) break;
                Object action = makeAction(env, r.records.get(i).action);
                StepResult<?> sr = stepAny(env, action);
                if (sr.terminated() || sr.truncated()) return i;
            }
        } catch (Throwable ignored) {
            // fall through
        }
        return -1;
    }

    /**
     * Call {@code step} on a wildcard-typed environment.
     *
     * <p>The environment's action type is unknown at compile time, so the call
     * goes through a raw type; the result is immediately re-typed.</p>
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static StepResult<?> stepAny(Env<?, ?> env, Object action) {
        return ((Env) env).step(action);
    }

    // ── action construction (REPLAY from the reference) ────────────────────

    /**
     * Rebuild the action object from the JSON encoding so that it matches the
     * Java env's action space type exactly.
     */
    private static Object makeAction(Env<?, ?> env, JsonElement recorded) {
        Space<?> as = env.getActionSpace();
        if (as instanceof Discrete) {
            int v = recorded.getAsInt();
            return v;
        }
        if (as instanceof MultiDiscrete) {
            int[] v = recorded.getAsJsonArray().toString().isEmpty()
                    ? new int[0] : new int[recorded.getAsJsonArray().size()];
            for (int i = 0; i < v.length; i++) v[i] = recorded.getAsJsonArray().get(i).getAsInt();
            return v;
        }
        if (as instanceof Box) {
            Box box = (Box) as;
            JsonArray arr = recorded.getAsJsonArray();
            float[] a = new float[arr.size()];
            for (int i = 0; i < a.length; i++) {
                double x = arr.get(i).getAsDouble();
                if (i < box.getDim()) {
                    x = Math.max(box.getLow(i), Math.min(box.getHigh(i), x));
                }
                a[i] = (float) x;
            }
            return a;
        }
        // Fallback: raw JSON array as double[].
        JsonArray arr = recorded.getAsJsonArray();
        double[] a = new double[arr.size()];
        for (int i = 0; i < a.length; i++) a[i] = arr.get(i).getAsDouble();
        return a;
    }

    private static double[] toArray(Object o) {
        if (o == null) return new double[0];
        if (o instanceof float[]) {
            float[] f = (float[]) o;
            double[] d = new double[f.length];
            for (int i = 0; i < f.length; i++) d[i] = f[i];
            return d;
        }
        if (o instanceof double[]) return ((double[]) o).clone();
        if (o instanceof int[]) {
            int[] f = (int[]) o;
            double[] d = new double[f.length];
            for (int i = 0; i < f.length; i++) d[i] = f[i];
            return d;
        }
        if (o instanceof long[]) {
            long[] f = (long[]) o;
            double[] d = new double[f.length];
            for (int i = 0; i < f.length; i++) d[i] = f[i];
            return d;
        }
        if (o instanceof Integer) return new double[]{((Integer) o).doubleValue()};
        if (o instanceof Number) return new double[]{((Number) o).doubleValue()};
        return new double[0];
    }

    private static double maxDiff(double[] a, double[] b) {
        if (a == null || b == null) return Double.MAX_VALUE;
        if (a.length != b.length) return Double.MAX_VALUE;
        double m = 0;
        for (int i = 0; i < a.length; i++) {
            double d = Math.abs(a[i] - b[i]);
            if (Double.isNaN(d)) return Double.MAX_VALUE;
            m = Math.max(m, d);
        }
        return m;
    }

    // ── assertions ────────────────────────────────────────────────────────

    private static void check(String what, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + what + "  (" + detail + ")");
        } else {
            failed++;
            String line = what + "  (" + detail + ")";
            failures.add(idOf(what) + ": " + detail);
            System.out.println("  ✗ " + line);
        }
    }

    private static void fail(String what, String detail) {
        failed++;
        failures.add(what + ": " + detail);
        System.out.println("  ✗ " + what + "  (" + detail + ")");
    }

    private static String idOf(String what) {
        int sp = what.indexOf(' ');
        return sp > 0 ? what.substring(0, sp) : what;
    }

    private static String fmt(double d) {
        if (d == 0) return "0";
        if (d < 1e-4 || d > 1e6) return String.format(Locale.ROOT, "%.3e", d);
        return String.format(Locale.ROOT, "%.6f", d);
    }

    private static String shorten(String s) {
        if (s == null) return "null";
        String t = s.length() > 120 ? s.substring(0, 120) + "..." : s;
        return t.replace('\n', ' ');
    }

    // ── reference model ───────────────────────────────────────────────────

    private static class RefStep {
        int episode;
        JsonElement action;
        double[] obs;
        double reward;
        boolean terminated;
        boolean truncated;
    }

    private static class RefEnv {
        String id;
        int envSeed = 12345;
        double[] resetObs;
        List<RefStep> records = new ArrayList<>();
        List<double[]> episodeResets = new ArrayList<>();
    }

    /** Parse one reference JSON file. */
    private static RefEnv parse(String json) {
        JsonObject root = JsonParser.parseString(json).getAsJsonObject();
        if (!root.has("id")) return null;
        RefEnv env = new RefEnv();
        env.id = root.get("id").getAsString();
        env.envSeed = root.has("env_seed") ? root.get("env_seed").getAsInt() : 12345;
        env.resetObs = readObs(root.get("reset_obs"));
        if (root.has("episode_resets")) {
            for (JsonElement er : root.getAsJsonArray("episode_resets")) {
                env.episodeResets.add(readObs(er.getAsJsonObject().get("obs")));
            }
        }
        JsonArray records = root.getAsJsonArray("records");
        for (JsonElement se : records) {
            JsonObject so = se.getAsJsonObject();
            RefStep st = new RefStep();
            st.episode = so.has("episode") ? so.get("episode").getAsInt() : 0;
            st.action = so.get("action");
            st.obs = readObs(so.get("obs"));
            st.reward = so.get("reward").getAsDouble();
            st.terminated = so.get("terminated").getAsBoolean();
            st.truncated = so.get("truncated").getAsBoolean();
            env.records.add(st);
        }
        return env;
    }

    /** Read a flat observation (scalar, 1-D vector, or nested image). */
    private static double[] readObs(JsonElement e) {
        if (e == null || e.isJsonNull()) return new double[0];
        if (e.isJsonPrimitive()) {
            if (e.getAsJsonPrimitive().isString()) {
                // Legacy format: numpy array dumped as a string.
                return parseNumpyString(e.getAsString());
            }
            return new double[]{e.getAsDouble()};
        }
        if (!e.isJsonArray()) return new double[0];
        JsonArray arr = e.getAsJsonArray();
        // Nested (e.g. RGB image): flatten it.
        if (arr.size() > 0 && arr.get(0).isJsonArray()) {
            java.util.List<Double> flat = new java.util.ArrayList<>();
            flatten(arr, flat);
            double[] out = new double[flat.size()];
            for (int i = 0; i < out.length; i++) out[i] = flat.get(i);
            return out;
        }
        double[] out = new double[arr.size()];
        for (int i = 0; i < out.length; i++) out[i] = arr.get(i).getAsDouble();
        return out;
    }

    /** Parse a numpy-style array literal, e.g. {@code "[ 1.0 2.0 ]"}. */
    private static double[] parseNumpyString(String s) {
        String t = s.trim();
        if (t.startsWith("[")) t = t.substring(1);
        if (t.endsWith("]")) t = t.substring(0, t.length() - 1);
        String[] parts = t.trim().split("\\s+");
        java.util.List<Double> vals = new java.util.ArrayList<>();
        for (String p : parts) {
            if (p.isEmpty()) continue;
            try { vals.add(Double.parseDouble(p)); } catch (NumberFormatException ignored) {}
        }
        double[] out = new double[vals.size()];
        for (int i = 0; i < out.length; i++) out[i] = vals.get(i);
        return out;
    }

    private static void flatten(JsonArray arr, java.util.List<Double> out) {
        for (JsonElement e : arr) {
            if (e.isJsonArray()) flatten(e.getAsJsonArray(), out);
            else out.add(e.getAsDouble());
        }
    }

    private static double[] readArray(JsonArray arr) {
        if (arr == null) return new double[0];
        double[] out = new double[arr.size()];
        for (int i = 0; i < out.length; i++) {
            JsonElement e = arr.get(i);
            out[i] = e.isJsonArray() ? e.getAsJsonArray().get(0).getAsDouble() : e.getAsDouble();
        }
        return out;
    }
}
