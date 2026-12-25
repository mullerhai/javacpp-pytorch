/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.rlhf.prm;

import org.bytedeco.pytorch.llm.rlhf.verifier.Verifier;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifiers;

import java.util.ArrayList;
import java.util.List;

/**
 * The process reward model itself.
 *
 * <p>A PRM produces a step-level correctness distribution over a reasoning
 * trajectory. The two mainstream ways of obtaining one are:</p>
 *
 * <ul>
 *   <li><b>Token-level PRM</b> (a.k.a. the OpenAI "Let's Verify Step by
 *       Step" approach): a classifier over every token position, with the
 *       score read off at the step boundaries. Cheap to train from
 *       step-attributed data, but noisy, and it tends to degenerate into
 *       "the last token decides everything".</li>
 *   <li><b>Step-level PRM</b>: a separate head per step, or a token-level
 *       model with a per-step pooling. Cleaner semantics.</li>
 * </ul>
 *
 * <p>This class implements the <b>orchestration</b> — it takes a trajectory,
 * asks a {@link ProcessReward.StepVerifier} for a label per step, and
 * produces both the trajectory-level score and the credit-assignment
 * signal.</p>
 *
 * <p>The most valuable documented use of a PRM is <b>inference-time
 * reranking</b> ("a PRM as inference verifier is often worth the cost;
 * this is its strongest documented use"), and as a <b>filter</b> for RLVR
 * rollouts. This class supports both: {@link #score} for reranking and
 * {@link #rerank} for best-of-N with a PRM.</p>
 */
public final class ProcessRewardModel {

    private final ProcessReward.StepVerifier stepVerifier;

    public ProcessRewardModel(ProcessReward.StepVerifier stepVerifier) {
        this.stepVerifier = stepVerifier;
    }

    /**
     * Builds a PRM whose step labels come from a set of programmatic
     * verifiers applied to each step.
     *
     * <p>This is the "verifier-derived PRM" pattern: rather than training a
     * separate PRM head, reuse the verifiable checks. It is free and
     * deterministic, and it is the recommended first step before training
     * a learned PRM.</p>
     */
    public static ProcessRewardModel fromVerifiers(List<Verifier> verifiers) {
        return new ProcessRewardModel(new ProcessReward.StepVerifier() {
            @Override
            public ProcessReward.Step verifyStep(String problem, String stepText, int stepIndex) {
                boolean allOk = true;
                String why = "";
                for (Verifier v : verifiers) {
                    Verifier.Verdict vd = v.verify(problem, stepText);
                    if (!vd.isCorrect()) {
                        allOk = false;
                        if (why.isEmpty()) why = v.name() + ": " + vd.reason();
                    }
                }
                return new ProcessReward.Step(stepText, allOk, allOk ? 1.0 : 0.0, why);
            }
        });
    }

    /**
     * The underlying step verifier.
     *
     * <p>Exposed so that a caller can build a richer labeller on top of it
     * — for example the {@link SelfConsistencyLabeler}, which calls the
     * verifier several times per step to measure the agreement between
     * independent judgements.</p>
     */
    public ProcessReward.StepVerifier stepVerifier() { return stepVerifier; }

    /**
     * Labels a whole trajectory.
     *
     * @param problem   the task
     * @param reasoning the model's reasoning text
     * @return the labelled trajectory
     */
    public ProcessReward.Trajectory label(String problem, String reasoning) {
        List<String> steps = ProcessReward.splitIntoSteps(reasoning);
        ProcessReward.Trajectory traj = new ProcessReward.Trajectory();
        for (int i = 0; i < steps.size(); i++) {
            traj.add(stepVerifier.verifyStep(problem, steps.get(i), i));
        }
        return traj;
    }

    /**
     * The trajectory-level process score, in [0, 1].
     */
    public double score(String problem, String reasoning) {
        return label(problem, reasoning).processScore();
    }

    /**
     * The index of the first incorrect step, or -1.
     */
    public int firstErrorIndex(String problem, String reasoning) {
        return label(problem, reasoning).firstErrorIndex();
    }

    /**
     * Reranks candidate completions by their process score — the
     * "PRM as inference verifier" pattern.
     *
     * @param candidates the candidate completions
     * @return the candidates sorted best-first
     */
    public List<String> rerank(String problem, List<String> candidates) {
        List<String> sorted = new ArrayList<>(candidates);
        sorted.sort((a, b) -> Double.compare(score(problem, b), score(problem, a)));
        return sorted;
    }

    /**
     * Best-of-N selection with the PRM.
     */
    public String bestOfN(String problem, List<String> candidates) {
        List<String> sorted = rerank(problem, candidates);
        return sorted.isEmpty() ? null : sorted.get(0);
    }

    /**
     * A PRM built from a mixture of verifiers: the math/exact-match check is
     * applied to the whole completion (outcome) and the step labels come
     * from the per-step decomposition.
     */
    public static ProcessRewardModel outcomeAndSteps(Verifier outcomeVerifier) {
        return new ProcessRewardModel(new ProcessReward.StepVerifier() {
            @Override
            public ProcessReward.Step verifyStep(String problem, String stepText, int stepIndex) {
                Verifier.Verdict vd = outcomeVerifier.verify(problem, stepText);
                return new ProcessReward.Step(stepText, vd.isCorrect(), vd.confidence(), vd.reason());
            }
        });
    }

    /**
     * A helper for the "no reasoning requested" case, where the completion
     * is a single step.
     */
    public static ProcessRewardModel singleStep() {
        return new ProcessRewardModel(new ProcessReward.StepVerifier() {
            @Override
            public ProcessReward.Step verifyStep(String problem, String stepText, int stepIndex) {
                return new ProcessReward.Step(stepText, true, 1.0, "");
            }
        });
    }
}
