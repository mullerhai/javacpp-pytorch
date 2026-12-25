/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.api;

import org.bytedeco.pytorch.llm.llamafactory.eval.EvalRunner;
import org.bytedeco.pytorch.llm.llamafactory.eval.EvalResult;
import org.bytedeco.pytorch.llm.llamafactory.eval.MmluLikeHarness;

import java.lang.reflect.Method;

/**
 * LF-8 / LF-7: the server hardening and the evaluation integrity contract.
 *
 * <ol>
 *   <li>The token bucket rejects once the burst is exhausted and refills
 *       over time.</li>
 *   <li>The Wilson interval brackets the accuracy and is well defined for
 *       the degenerate sample sizes.</li>
 *   <li><b>The evaluation backdoor is gone</b> — {@code heuristicChoice} no
 *       longer exists, and the harness cannot silently substitute a
 *       synthetic answer for a failed generation.</li>
 * </ol>
 */
public final class Lf7Lf8IntegrityTest {

    private Lf7Lf8IntegrityTest() {}

    public static int checkCount() { return 15; }

    public static int run() {
        int fails = 0;
        fails += checkRateLimiter();
        fails += checkWilson();
        fails += checkNoHeuristicBackdoor();
        return fails;
    }

    // -----------------------------------------------------------------------

    private static int checkRateLimiter() {
        int fails = 0;
        try {
            // A bucket of 3, refilling at 1000/s so the refill test is quick.
            TokenBucketRateLimiter rl = new TokenBucketRateLimiter(3, 1000);
            int allowed = 0;
            for (int i = 0; i < 3; i++) {
                if (rl.tryAcquire()) allowed++;
            }
            fails += expectEq("the burst is allowed", 3, allowed);
            fails += expectTrue("the 4th request is rejected", !rl.tryAcquire());
            fails += expectEq("the rejection is counted", 1L, rl.rejectedCount());

            // The bucket refills.
            long t0 = System.currentTimeMillis();
            while (System.currentTimeMillis() - t0 < 200) {
                if (rl.tryAcquire()) break;
                Thread.sleep(2);
            }
            fails += expectTrue("the bucket refills", rl.tryAcquire());

            // Retry-After is positive when the bucket is empty.
            TokenBucketRateLimiter slow = new TokenBucketRateLimiter(1, 0.5);
            slow.tryAcquire();
            fails += expectTrue("retry-after is positive", slow.retryAfterSeconds() > 0.0);

            // The unlimited limiter never rejects.
            TokenBucketRateLimiter unlimited = TokenBucketRateLimiter.unlimited();
            boolean allAllowed = true;
            for (int i = 0; i < 1000; i++) {
                if (!unlimited.tryAcquire()) { allAllowed = false; break; }
            }
            fails += expectTrue("the unlimited limiter never rejects", allAllowed);
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            fails++;
            System.out.println("[FAIL] the rate limiter test was interrupted");
        }
        return fails;
    }

    private static int checkWilson() {
        int fails = 0;
        // 0 trials → the degenerate interval.
        double[] empty = EvalRunner.wilsonInterval(0, 0);
        fails += expectEq("an empty sample has a zero low bound", 0.0, empty[0]);
        fails += expectEq("an empty sample has a zero high bound", 0.0, empty[1]);

        // 10/10 → the interval is below 1 (the point estimate is 1).
        double[] perfect = EvalRunner.wilsonInterval(10, 10);
        fails += expectTrue("a perfect score is not certain", perfect[1] < 1.0);
        fails += expectTrue("the low bound is positive", perfect[0] > 0.0);

        // 0/10 → the interval starts at 0 (the Wilson lower bound of a
        // zero-success sample is exactly 0) but reaches well above it, so
        // a zero score is not a certainty.
        double[] zero = EvalRunner.wilsonInterval(0, 10);
        fails += expectEq("a zero score has a zero low bound", 0.0, zero[0]);
        fails += expectTrue("a zero score is not certain", zero[1] > 0.0);

        // The interval must bracket the point estimate.
        double[] mid = EvalRunner.wilsonInterval(5, 10);
        fails += expectTrue("the interval brackets the estimate",
                mid[0] <= 0.5 && mid[1] >= 0.5);

        // A larger sample gives a narrower interval.
        double[] small = EvalRunner.wilsonInterval(50, 100);
        double[] large = EvalRunner.wilsonInterval(500, 1000);
        double smallWidth = small[1] - small[0];
        double largeWidth = large[1] - large[0];
        fails += expectTrue("a larger sample gives a narrower interval",
                largeWidth < smallWidth);

        return fails;
    }

    private static int checkNoHeuristicBackdoor() {
        int fails = 0;
        // The method must be gone — a reflective check, because a compile
        // error would be a weaker guarantee than "it is not on the class".
        try {
            Method m = MmluLikeHarness.class.getDeclaredMethod("heuristicChoice",
                    MmluLikeHarness.Item.class);
            fails++;
            System.out.println("[FAIL] heuristicChoice still exists on "
                    + MmluLikeHarness.class.getName() + " — the evaluation "
                    + "backdoor is back");
        } catch (NoSuchMethodException expected) {
            // Good — the method is gone.
        }

        // The result must carry the failure count and the confidence interval.
        EvalResult r = new EvalResult("t", 10, 5, java.util.List.of(), java.util.Map.of())
                .failures(2)
                .confidenceIntervalLow(0.2)
                .confidenceIntervalHigh(0.7);
        fails += expectEq("the failure count is carried", 2, r.failures());
        fails += expectEq("the low bound is carried", 0.2, r.confidenceIntervalLow());
        fails += expectEq("the high bound is carried", 0.7, r.confidenceIntervalHigh());
        fails += expectTrue("the failure count is in the report",
                r.toMap().containsKey("failures"));
        fails += expectTrue("the interval is in the report",
                r.toMap().containsKey("ci95_low") && r.toMap().containsKey("ci95_high"));

        // The n-shot prompt must be built from the given demos.
        MmluLikeHarness.Item demo = new MmluLikeHarness.Item(
                "d1", "What is 2+2?", new String[]{"3", "4", "5"}, "B");
        MmluLikeHarness.Item q = new MmluLikeHarness.Item(
                "q1", "What is the sky's colour?", new String[]{"blue", "green"}, "A");
        String prompt = MmluLikeHarness.formatPrompt(q, java.util.List.of(demo));
        fails += expectTrue("the demo question is in the prompt",
                prompt.contains("What is 2+2?"));
        fails += expectTrue("the demo answer is in the prompt", prompt.contains("Answer: B"));
        fails += expectTrue("the query is in the prompt",
                prompt.contains("What is the sky's colour?"));

        return fails;
    }

    // -----------------------------------------------------------------------

    private static int expectTrue(String what, boolean cond) {
        if (cond) return 0;
        System.out.println("[FAIL] " + what);
        return 1;
    }

    private static int expectEq(String what, Object expected, Object actual) {
        if (java.util.Objects.equals(expected, actual)) return 0;
        System.out.println("[FAIL] " + what + ": expected " + expected + ", got " + actual);
        return 1;
    }

    public static void main(String[] args) throws Exception {
        int failures = run();
        int checks = checkCount();
        System.out.println("Lf7Lf8IntegrityTest: " + (checks - failures) + "/" + checks
                + " checks passed");
        if (failures > 0) System.exit(1);
    }
}
