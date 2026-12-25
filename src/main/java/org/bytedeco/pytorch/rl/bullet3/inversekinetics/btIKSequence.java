/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
package org.bytedeco.pytorch.rl.bullet3.inversekinetics;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Sequences and orchestrates multiple inverse kinematics operations.
 *
 * <p>Real-world IK problems often require more than a single solver call.
 * {@code btIKSequence} provides a composable pipeline for:</p>
 * <ul>
 *   <li><b>Multi-target IK</b>: Sequentially reaching multiple targets
 *       (e.g., pick-and-place waypoints)</li>
 *   <li><b>Hierarchical IK</b>: Solving IK for different body parts
 *       (e.g., whole-body IK with separate arm, leg, and spine chains)</li>
 *   <li><b>IK with post-processing</b>: Applying constraints or smoothing
 *       after the main IK solve</li>
 *   <li><b>IK blending</b>: Interpolating between IK solutions for
 *       smooth transitions</li>
 *   <li><b>Retry with fallback</b>: Trying multiple algorithms or
 *       parameters until one succeeds</li>
 * </ul>
 *
 * <h2>Architecture</h2>
 *
 * <p>The sequence is built as a list of {@link Step} objects, each
 * representing a discrete operation. Steps are executed in order:</p>
 *
 * <pre>{@code
 * btIKSequence seq = new btIKSequence();
 * seq.addStep(new btIKSequence.TargetStep(target1, solver1));
 * seq.addStep(new btIKSequence.TargetStep(target2, solver2));
 * seq.addStep(new btIKSequence.PostProcessStep(constraint));
 * seq.solve(maxIterations, tolerance);
 * }</pre>
 *
 * <h2>Step Types</h2>
 *
 * <h3>TargetStep</h3>
 * <p>Sets a new target and solves using a configured solver:</p>
 * <pre>{@code
 * new TargetStep(targetPosition, solver)
 * }</pre>
 *
 * <h3>ConstraintStep</h3>
 * <p>Applies constraints without changing the target:</p>
 * <pre>{@code
 * new ConstraintStep(constraint)
 * }</pre>
 *
 * <h3>BlendStep</h3>
 * <p>Blends between current and target joint positions:</p>
 * <pre>{@code
 * new BlendStep(targetPositions, alpha)  // alpha ∈ [0,1]
 * }</pre>
 *
 * <h3>ChainStep</h3>
 * <p>Solves a sub-chain IK (e.g., for hierarchical skeletons):</p>
 * <pre>{@code
 * new ChainStep(chainRoot, chainJoints, solver)
 * }</pre>
 *
 * <h3>ConditionalStep</h3>
 * <p>Conditionally executes a step based on error or iteration count:</p>
 * <pre>{@code
 * new ConditionalStep(
 *     subStep,           // step to execute
 *     errorThreshold,    // execute if error > threshold
 *     maxRetries         // execute at most this many times
 * )
 * }</pre>
 *
 * @author torchMuller Project
 */
public final class btIKSequence implements btIKInterface {
    private static final long serialVersionUID = 1L;

    // ---- Sequence steps ----

    private final List<Step> steps;
    private final List<btIKConstraint> globalConstraints;

    // ---- Current state ----

    private btVector3[] jointPositions;
    private int numJoints;

    // ---- Target ----

    private btVector3 targetPosition;
    private btQuaternion targetOrientation;

    // ---- Runtime statistics ----

    private int iterations;
    private int totalIterations;
    private boolean converged;
    private double error;
    private List<String> stepLog;

    // ---- Step interface ----

    /**
     * Represents a single step in the IK sequence.
     */
    public interface Step extends Serializable {
        /**
         * Executes this step.
         *
         * @param info solver info containing current state
         * @return true if this step succeeded (converged or made progress)
         */
        boolean execute(btIKSolverInfo info);
    }

    /**
     * Creates an empty IK sequence.
     */
    public btIKSequence() {
        this.steps = new ArrayList<>();
        this.globalConstraints = new ArrayList<>();
        this.jointPositions = new btVector3[0];
        this.numJoints = 0;
        this.targetPosition = new btVector3();
        this.iterations = 0;
        this.totalIterations = 0;
        this.converged = false;
        this.error = Double.MAX_VALUE;
        this.stepLog = new ArrayList<>();
    }

    /**
     * Creates an IK sequence with initial joint positions.
     */
    public btIKSequence(btVector3[] jointPositions) {
        this();
        this.jointPositions = new btVector3[jointPositions.length];
        for (int i = 0; i < jointPositions.length; i++) {
            this.jointPositions[i] = new btVector3(jointPositions[i]);
        }
        this.numJoints = jointPositions.length;
    }

    // ===================================================================
    // Step builders
    // ===================================================================

    /**
     * Adds a step to the sequence.
     *
     * @param step the step to add
     * @return this for chaining
     */
    public btIKSequence addStep(Step step) {
        steps.add(step);
        return this;
    }

    /**
     * Removes a step from the sequence.
     *
     * @param step the step to remove
     * @return true if the step was found and removed
     */
    public boolean removeStep(Step step) {
        return steps.remove(step);
    }

    /**
     * Clears all steps from the sequence.
     */
    public void clearSteps() {
        steps.clear();
        stepLog.clear();
    }

    // ===================================================================
    // Pre-built step types
    // ===================================================================

    /**
     * A step that sets a target and solves using a configured solver.
     */
    public static class TargetStep implements Step {
        private static final long serialVersionUID = 1L;

        private final btVector3 target;
        private final btQuaternion targetOrientation;
        private final btIKInterface solver;
        private final int maxIterations;
        private final double tolerance;
        private boolean executed;

        public TargetStep(btVector3 target, btIKInterface solver) {
            this(target, null, solver, 100, 1e-4);
        }

        public TargetStep(btVector3 target, btQuaternion targetOrientation,
                           btIKInterface solver, int maxIterations, double tolerance) {
            this.target = new btVector3(target);
            this.targetOrientation = targetOrientation != null
                ? new btQuaternion(targetOrientation) : null;
            this.solver = solver;
            this.maxIterations = maxIterations;
            this.tolerance = tolerance;
            this.executed = false;
        }

        public boolean execute(btIKSolverInfo info) {
            executed = true;
            solver.setTargetPosition(target);
            if (targetOrientation != null) {
                solver.setTargetOrientation(targetOrientation);
            }
            return solver.solve(maxIterations, tolerance);
        }

        public boolean wasExecuted() { return executed; }
        public btVector3 getTarget() { return new btVector3(target); }
    }

    /**
     * A step that applies a constraint.
     */
    public static class ConstraintStep implements Step {
        private static final long serialVersionUID = 1L;

        private final btIKConstraint constraint;
        private final boolean required;

        public ConstraintStep(btIKConstraint constraint) {
            this(constraint, false);
        }

        public ConstraintStep(btIKConstraint constraint, boolean required) {
            this.constraint = constraint;
            this.required = required;
        }

        @Override
        public boolean execute(btIKSolverInfo info) {
            boolean satisfied = constraint.apply(
                constraint.getJointIndex(),
                info.getJointTransform(constraint.getJointIndex()),
                info
            );
            return !required || satisfied;
        }

        public btIKConstraint getConstraint() { return constraint; }
    }

    /**
     * A step that blends between current and target joint positions.
     *
     * <p>Linear interpolation: {@code pos_new = (1 - alpha) * pos_current + alpha * pos_target}</p>
     *
     * <p>Use {@code alpha = 0} to keep current, {@code alpha = 1} to fully
     * apply target, and values in between for smooth transitions.</p>
     */
    public static class BlendStep implements Step {
        private static final long serialVersionUID = 1L;

        private final btVector3[] targetPositions;
        private final double alpha;

        public BlendStep(btVector3[] targetPositions, double alpha) {
            this.targetPositions = new btVector3[targetPositions.length];
            for (int i = 0; i < targetPositions.length; i++) {
                this.targetPositions[i] = new btVector3(targetPositions[i]);
            }
            this.alpha = btIKUtil.clamp(alpha, 0.0, 1.0);
        }

        @Override
        public boolean execute(btIKSolverInfo info) {
            btVector3[] current = info.getJointPositions();
            if (current.length != targetPositions.length) return false;

            for (int i = 0; i < current.length; i++) {
                btVector3 blended = btVector3.lerp(current[i], targetPositions[i], alpha);
                info.setJointPosition(i, blended);
            }
            return true;
        }
    }

    /**
     * A step that conditionally executes a sub-step.
     *
     * <p>The sub-step is executed if either:</p>
     * <ul>
     *   <li>The current position error exceeds {@code errorThreshold}</li>
     *   <li>The retry counter is below {@code maxRetries}</li>
     * </ul>
     */
    public static class ConditionalStep implements Step {
        private static final long serialVersionUID = 1L;

        private final Step subStep;
        private final double errorThreshold;
        private final int maxRetries;
        private int retryCount;

        public ConditionalStep(Step subStep, double errorThreshold, int maxRetries) {
            this.subStep = subStep;
            this.errorThreshold = errorThreshold;
            this.maxRetries = maxRetries;
            this.retryCount = 0;
        }

        @Override
        public boolean execute(btIKSolverInfo info) {
            if (retryCount >= maxRetries) return true;
            if (info.getPositionError() <= errorThreshold) return true;

            retryCount++;
            return subStep.execute(info);
        }

        public int getRetryCount() { return retryCount; }
        public void reset() { retryCount = 0; }
    }

    /**
     * A step that runs a sub-sequence of steps.
     */
    public static class SubSequenceStep implements Step {
        private static final long serialVersionUID = 1L;

        private final List<Step> subSteps;

        public SubSequenceStep() {
            this.subSteps = new ArrayList<>();
        }

        public SubSequenceStep(List<Step> steps) {
            this.subSteps = new ArrayList<>(steps);
        }

        public SubSequenceStep addStep(Step step) {
            subSteps.add(step);
            return this;
        }

        @Override
        public boolean execute(btIKSolverInfo info) {
            boolean allSuccess = true;
            for (Step step : subSteps) {
                if (!step.execute(info)) {
                    allSuccess = false;
                }
            }
            return allSuccess;
        }
    }

    /**
     * A step that logs the current state.
     */
    public static class LogStep implements Step {
        private static final long serialVersionUID = 1L;

        private final String message;
        private final List<String> log;

        public LogStep(String message, List<String> log) {
            this.message = message;
            this.log = log;
        }

        @Override
        public boolean execute(btIKSolverInfo info) {
            log.add(message + " | error=" + String.format("%.6f", info.getPositionError())
                + " | iter=" + info.getIterations());
            return true;
        }
    }

    /**
     * A step that smooths joint positions using a moving average filter.
     *
     * <p>This can be used to reduce jitter when the sequence is called
     * repeatedly in real-time applications.</p>
     */
    public static class SmoothStep implements Step {
        private static final long serialVersionUID = 1L;

        private final int windowSize;
        private final List<btVector3[]> history;
        private final int maxHistory;

        public SmoothStep(int windowSize) {
            this.windowSize = windowSize;
            this.history = new ArrayList<>();
            this.maxHistory = windowSize;
        }

        @Override
        public boolean execute(btIKSolverInfo info) {
            // Add current to history
            history.add(info.getJointPositions());

            // Trim history
            while (history.size() > maxHistory) {
                history.remove(0);
            }

            // Compute moving average if we have enough samples
            if (history.size() >= 2) {
                int count = history.size();
                int n = history.get(0).length;
                for (int i = 0; i < n; i++) {
                    double sumX = 0, sumY = 0, sumZ = 0;
                    for (int h = 0; h < count; h++) {
                        sumX += history.get(h)[i].x();
                        sumY += history.get(h)[i].y();
                        sumZ += history.get(h)[i].z();
                    }
                    double inv = 1.0 / count;
                    info.setJointPosition(i, new btVector3(sumX * inv, sumY * inv, sumZ * inv));
                }
            }
            return true;
        }

        public void clearHistory() {
            history.clear();
        }
    }

    // ===================================================================
    // btIKInterface implementation
    // ===================================================================

    @Override
    public void setTargetPosition(btVector3 target) {
        this.targetPosition.setValue(target);
    }

    @Override
    public void setTargetOrientation(btQuaternion target) {
        this.targetOrientation = new btQuaternion(target);
    }

    /**
     * Executes the full sequence of IK steps.
     *
     * <p>Each step is executed in order. The sequence terminates early
     * if a step fails and {@code stopOnFailure} is true.</p>
     *
     * @param maxIterations  maximum iterations per individual solver step
     * @param tolerance      convergence tolerance
     * @param stopOnFailure  stop sequence if any step fails
     * @return true if all steps completed successfully
     */
    public boolean solve(int maxIterations, double tolerance, boolean stopOnFailure) {
        iterations = 0;
        totalIterations = 0;
        converged = true;
        stepLog.clear();

        // Build solver info
        btIKSolverInfo info = new btIKSolverInfo(numJoints);
        if (jointPositions.length > 0) {
            info.setJointPositions(jointPositions);
        }
        info.setTargetPosition(targetPosition);
        if (targetOrientation != null) {
            info.setTargetOrientation(targetOrientation);
        }
        info.setPositionTolerance(tolerance);

        // Add global constraints
        for (btIKConstraint c : globalConstraints) {
            info.addConstraint(c);
        }

        // Execute each step
        for (Step step : steps) {
            if (stopOnFailure && !converged) break;

            // Apply global constraints before step
            info.applyConstraints();

            // Execute step
            boolean stepResult = step.execute(info);

            if (!stepResult) {
                converged = false;
            }

            // Update joint positions from info
            btVector3[] positions = info.getJointPositions();
            for (int i = 0; i < Math.min(positions.length, jointPositions.length); i++) {
                jointPositions[i].setValue(positions[i]);
            }

            totalIterations += info.getIterations();
        }

        error = info.getPositionError();
        iterations = totalIterations;

        // Final constraint application
        info.applyConstraints();
        btVector3[] positions = info.getJointPositions();
        for (int i = 0; i < Math.min(positions.length, jointPositions.length); i++) {
            jointPositions[i].setValue(positions[i]);
        }

        return converged;
    }

    @Override
    public boolean solve(int maxIterations, double tolerance) {
        return solve(maxIterations, tolerance, false);
    }

    @Override
    public btVector3[] getJointPositions() {
        btVector3[] copy = new btVector3[numJoints];
        for (int i = 0; i < numJoints; i++) {
            copy[i] = new btVector3(jointPositions[i]);
        }
        return copy;
    }

    @Override
    public double getError() {
        return error;
    }

    @Override
    public int getIterations() {
        return iterations;
    }

    @Override
    public boolean hasConverged() {
        return converged;
    }

    @Override
    public void reset() {
        for (btVector3 p : jointPositions) {
            p.setValue(0, 0, 0);
        }
        iterations = 0;
        totalIterations = 0;
        converged = false;
        error = Double.MAX_VALUE;
        stepLog.clear();
    }

    @Override
    public int getJointCount() {
        return numJoints;
    }

    // ===================================================================
    // Global constraint management
    // ===================================================================

    /**
     * Adds a constraint that is applied before every step.
     */
    public btIKSequence addGlobalConstraint(btIKConstraint constraint) {
        globalConstraints.add(constraint);
        return this;
    }

    /**
     * Removes a global constraint.
     */
    public boolean removeGlobalConstraint(btIKConstraint constraint) {
        return globalConstraints.remove(constraint);
    }

    /**
     * Clears all global constraints.
     */
    public void clearGlobalConstraints() {
        globalConstraints.clear();
    }

    // ===================================================================
    // State management
    // ===================================================================

    /**
     * Sets the joint positions for the sequence.
     *
     * @param positions array of joint positions
     */
    public void setJointPositions(btVector3[] positions) {
        this.numJoints = positions.length;
        this.jointPositions = new btVector3[numJoints];
        for (int i = 0; i < numJoints; i++) {
            this.jointPositions[i] = new btVector3(positions[i]);
        }
    }

    /**
     * Returns the execution log from the last solve.
     */
    public List<String> getStepLog() {
        return new ArrayList<>(stepLog);
    }

    /**
     * Returns the number of steps in the sequence.
     */
    public int getStepCount() {
        return steps.size();
    }

    /**
     * Returns the step at the given index.
     */
    public Step getStep(int index) {
        return steps.get(index);
    }

    @Override
    public String toString() {
        return "btIKSequence(steps=" + steps.size()
            + ", joints=" + numJoints
            + ", totalIter=" + totalIterations
            + ", converged=" + converged + ")";
    }
}
