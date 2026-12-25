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
package org.bytedeco.pytorch.rl.gymnasium.vector;

/**
 * The autoreset modes of a vector environment, deciding when a
 * sub-environment is reset after its episode ends.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/vector/vector_env.py} {@code class AutoresetMode}.</p>
 *
 * <p>The mode of a vector environment is given by
 * {@code metadata["autoreset_mode"]} and, for {@link SyncVectorEnv} and
 * {@link AsyncVectorEnv}, is set with the {@code autoreset_mode} argument.
 * See <a href="https://gymnasium.farama.org/main/api/vector/autoreset/">
 * the autoreset documentation</a> for details and example training loops for
 * each mode.</p>
 *
 * <p>★ Example ★ — the first sub-environment's episode is truncated on the
 * first step, the second sub-environment's continues:</p>
 *
 * <pre>{@code
 * // Next-step (default), the sub-environment is reset on the following step,
 * // ignoring its action, with zero reward.
 * SyncVectorEnv envs = new SyncVectorEnv(List.of(
 *         () -> Gymnasium.make("CartPole-v1", 1),
 *         () -> Gymnasium.make("CartPole-v1")));
 * envs.getMetadata().get("autoreset_mode"); // "NEXT_STEP"
 * }</pre>
 */
public enum AutoresetMode {

    /**
     * Disable automatic reset.
     *
     * <p>When an episode terminates/truncates, the environment continues with
     * its final state and the observation is kept as-is.  The agent must
     * manually call {@code reset()} or handle the termination.</p>
     *
     * <p>★ Python parity ★ — {@code AutoresetMode.DISABLED}.</p>
     */
    DISABLED("DISABLED"),

    /**
     * Next-step autoreset (the default).
     *
     * <p>On the step <i>after</i> an episode terminates or truncates, the
     * environment is reset.  The step on which the reset happens returns a
     * zero reward and {@code terminated = false}, {@code truncated = false},
     * and the action passed on that step is ignored.</p>
     *
     * <p>★ Python parity ★ — {@code AutoresetMode.NEXT_STEP}.</p>
     */
    NEXT_STEP("NEXT_STEP"),

    /**
     * Same-step autoreset.
     *
     * <p>On the step <i>that</i> an episode terminates or truncates, the
     * environment is immediately reset.  The step returns the
     * <b>reset</b> observation and info, while the episode's final
     * observation and info are stored in {@code info["final_obs"]} and
     * {@code info["final_info"]}.</p>
     *
     * <p>★ Python parity ★ — {@code AutoresetMode.SAME_STEP}.</p>
     */
    SAME_STEP("SAME_STEP");

    /** The string value used in the environment metadata and in JSON specs. */
    private final String value;

    /**
     * Create an autoreset mode.
     *
     * @param value the string representation
     */
    AutoresetMode(String value) {
        this.value = value;
    }

    /**
     * The string value of this mode.
     *
     * <p>★ Python parity ★ — {@code AutoresetMode.value}.</p>
     *
     * @return the string value, e.g. {@code "NEXT_STEP"}
     */
    public String getValue() {
        return value;
    }

    /**
     * Convert a string into an autoreset mode.
     *
     * <p>★ Python parity ★ — direct port of {@code AutoresetMode(value)},
     * which raises a {@code ValueError} for an unknown value.</p>
     *
     * @param value the string value
     * @return the matching mode
     * @throws IllegalArgumentException if the value does not name a mode
     */
    public static AutoresetMode fromValue(String value) {
        for (AutoresetMode mode : values()) {
            if (mode.value.equalsIgnoreCase(value)) {
                return mode;
            }
        }
        throw new IllegalArgumentException(
                "'" + value + "' is not a valid AutoresetMode (expected one of NEXT_STEP, SAME_STEP, DISABLED)");
    }

    @Override
    public String toString() {
        return value;
    }
}
