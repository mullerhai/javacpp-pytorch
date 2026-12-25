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
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

/**
 * Functional interface for learning rate and other parameter schedules.
 *
 * <p>
 * Schedules can be used to adjust learning rates and other hyperparameters
 * during training based on the current progress remaining (from 1.0 to 0.0).
 *
 * <p>
 * Example usage:
 * <pre>{@code
 * // Linear decay schedule
 * Schedule schedule = (progress) -> initialValue * progress;
 *
 * // Constant schedule
 * Schedule schedule = Schedule.constant(initialValue);
 *
 * // Use with optimizer
 * float currentLr = schedule.getValue(currentProgress);
 * }</pre>
 */
@FunctionalInterface
public interface Schedule {

    /**
     * Calculate the parameter value for the given progress.
     *
     * @param progressRemaining Progress remaining in training (1.0 to 0.0)
     *                         where 1.0 is the start and 0.0 is the end
     * @return The parameter value at this progress point
     */
    float getValue(float progressRemaining);

    /**
     * Create a constant schedule.
     *
     * @param value The constant value
     * @return A schedule that always returns the same value
     */
    static Schedule constant(float value) {
        return progress -> value;
    }

    /**
     * Create a linear decay schedule.
     *
     * @param initialValue The starting value
     * @param finalValue   The ending value
     * @return A schedule that linearly decays from initial to final
     */
    static Schedule linear(float initialValue, float finalValue) {
        return progress -> initialValue * progress + finalValue * (1 - progress);
    }

    /**
     * Create a polynomial decay schedule.
     *
     * @param initialValue The starting value
     * @param finalValue   The ending value
     * @param power        The polynomial power (e.g., 1.0 for linear, 2.0 for quadratic)
     * @return A schedule that polynomially decays from initial to final
     */
    static Schedule polynomial(float initialValue, float finalValue, float power) {
        return progress -> {
            float t = 1.0f - progress;
            return (finalValue - initialValue) * (float) Math.pow(t, power) + initialValue;
        };
    }

    /**
     * Create an exponential decay schedule.
     *
     * @param initialValue The starting value
     * @param decayRate    The decay rate per step
     * @return A schedule that exponentially decays
     */
    static Schedule exponential(float initialValue, float decayRate) {
        return progress -> initialValue * (float) Math.pow(decayRate, 1 - progress);
    }
}
