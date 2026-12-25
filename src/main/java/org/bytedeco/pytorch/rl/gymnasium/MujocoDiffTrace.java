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
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Prints the element-wise difference between the Java trajectory and the
 * Python reference, so that a mismatch can be localised.
 *
 * <p>Usage: {@code MujocoDiffTrace build/mujoco_ref Humanoid-v5}</p>
 */
public final class MujocoDiffTrace {

    private MujocoDiffTrace() {
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "build/mujoco_ref");
        String id = args.length > 1 ? args[1] : "Humanoid-v5";
        int maxSteps = args.length > 2 ? Integer.parseInt(args[2]) : Integer.MAX_VALUE;

        String json = Files.readString(dir.resolve(id + ".json"));
        List<double[]> actions = new ArrayList<>();
        List<double[]> obs = new ArrayList<>();
        List<Double> rewards = new ArrayList<>();
        List<Boolean> terms = new ArrayList<>();
        List<String> infos = new ArrayList<>();

        double[] resetObs = extractArray(json, json.indexOf("\"reset_obs\""));
        int recStart = json.indexOf("\"records\"");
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
            int nIdx = body.indexOf("\"info\"", uIdx);
            actions.add(extractArray(body, aIdx));
            obs.add(extractArray(body, oIdx));
            rewards.add(Double.parseDouble(body.substring(body.indexOf(':', rIdx) + 1,
                    body.indexOf(',', rIdx)).trim()));
            terms.add(body.substring(body.indexOf(':', tIdx) + 1).trim().startsWith("true"));
            infos.add(extractObject(body, nIdx));
            i = oIdx + 1;
        }

        Env<double[], double[]> env = Gymnasium.make(id);
        ObsResult<double[]> o0 = env.reset(12345, null);
        report("reset", o0.observation(), resetObs);
        int limit = Math.min(maxSteps, actions.size());
        for (int s = 0; s < limit; s++) {
            StepResult<double[]> sr = env.step(actions.get(s));
            report("step " + s, sr.observation(), obs.get(s));
            double dr = Math.abs(sr.reward() - rewards.get(s));
            if (dr != 0.0) {
                System.out.printf("  step %d REWARD java=%.17g python=%.17g diff=%.3e%n",
                        s, sr.reward(), rewards.get(s), dr);
                System.out.println("    python info: " + infos.get(s));
                System.out.println("    java   info: " + sr.info());
            }
            if (sr.terminated() != terms.get(s)) {
                System.out.println("  step " + s + " TERMINATED java=" + sr.terminated()
                        + " python=" + terms.get(s));
            }
        }
        env.close();
    }

    private static void report(String label, double[] got, double[] exp) {
        if (got == null || exp == null) {
            System.out.println(label + ": MISSING");
            return;
        }
        if (got.length != exp.length) {
            System.out.println(label + ": LENGTH got=" + got.length + " exp=" + exp.length);
        }
        int n = Math.min(got.length, exp.length);
        List<String> diffs = new ArrayList<>();
        for (int k = 0; k < n; k++) {
            double d = Math.abs(got[k] - exp[k]);
            if (d != 0.0) {
                diffs.add(String.format("[%d] java=%.17g python=%.17g d=%.3e",
                        k, got[k], exp[k], d));
            }
        }
        if (diffs.isEmpty()) {
            System.out.println(label + ": identical");
        } else {
            System.out.println(label + ": " + diffs.size() + " differing elements");
            for (int k = 0; k < Math.min(diffs.size(), 12); k++) {
                System.out.println("    " + diffs.get(k));
            }
        }
    }

    private static double[] extractArray(String json, int keyIdx) {
        if (keyIdx < 0) {
            return null;
        }
        int lb = json.indexOf('[', keyIdx);
        int rb = json.indexOf(']', lb);
        String inner = json.substring(lb + 1, rb).trim();
        if (inner.isEmpty()) {
            return new double[0];
        }
        String[] parts = inner.split(",");
        double[] out = new double[parts.length];
        for (int k = 0; k < parts.length; k++) {
            out[k] = Double.parseDouble(parts[k].trim());
        }
        return out;
    }

    /** Extract the raw text of the JSON object that follows the key. */
    private static String extractObject(String json, int keyIdx) {
        if (keyIdx < 0) {
            return "<none>";
        }
        int lb = json.indexOf('{', keyIdx);
        if (lb < 0) {
            return "<none>";
        }
        int depth = 0;
        for (int k = lb; k < json.length(); k++) {
            char c = json.charAt(k);
            if (c == '{') {
                depth++;
            } else if (c == '}') {
                depth--;
                if (depth == 0) {
                    return json.substring(lb, k + 1);
                }
            }
        }
        return "<unterminated>";
    }
}
