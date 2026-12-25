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
package org.bytedeco.pytorch.rl.gymnasium.tools;

import java.util.Map;
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.error.ResetNeeded;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.utils.SpaceUtils;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.SyncVectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;

/**
 * A smoke test for the newly ported Gymnasium infrastructure.
 *
 * <p>Verifies the {@code make()} wrapper pipeline, the wrapper-attribute
 * protocol, the space flattening utilities and the vectorised
 * environment's batched step result.</p>
 */
public final class GymnasiumInfrastructureSmokeTest {

    private GymnasiumInfrastructureSmokeTest() {
    }

    /**
     * Run the smoke test.
     *
     * @param args ignored
     */
    public static void main(String[] args) {
        int failures = 0;
        failures += testMakePipeline();
        failures += testOrderEnforcing();
        failures += testWrapperAttrs();
        failures += testSpaceUtils();
        failures += testVectorEnv();
        System.out.println();
        if (failures == 0) {
            System.out.println("ALL SMOKE TESTS PASSED");
        } else {
            System.out.println(failures + " SMOKE TEST(S) FAILED");
            System.exit(1);
        }
    }

    /**
     * The {@code make()} pipeline must install PassiveEnvChecker,
     * OrderEnforcing and TimeLimit, in that order.
     */
    private static int testMakePipeline() {
        System.out.println("=== make() pipeline ===");
        Env<float[], Integer> env = Gymnasium.make("CartPole-v1");
        System.out.println("  wrapper chain: " + describe(env));
        int failures = 0;
        if (!(env instanceof org.bytedeco.pytorch.rl.gymnasium.wrappers.TimeLimitWrapper)) {
            System.out.println("  FAIL: TimeLimit is not the outermost wrapper");
            failures++;
        }
        Env<?, ?> inner = ((org.bytedeco.pytorch.rl.gymnasium.core.Wrapper<?, ?>) env).getEnv();
        if (!(inner instanceof org.bytedeco.pytorch.rl.gymnasium.wrappers.OrderEnforcingWrapper)) {
            System.out.println("  FAIL: OrderEnforcing is not below TimeLimit");
            failures++;
        }
        if (!(((org.bytedeco.pytorch.rl.gymnasium.core.Wrapper<?, ?>) inner).getEnv()
                instanceof org.bytedeco.pytorch.rl.gymnasium.wrappers.PassiveEnvCheckerWrapper)) {
            System.out.println("  FAIL: PassiveEnvChecker is not below OrderEnforcing");
            failures++;
        }
        // The raw environment must be reachable through unwrapped().
        if (!(env.unwrapped() instanceof org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv)) {
            System.out.println("  FAIL: unwrapped() did not reach the raw CartPoleEnv");
            failures++;
        }
        // The environment must still work.
        ObsResult<float[]> reset = env.reset(42, null);
        StepResult<float[]> step = env.step(0);
        System.out.println("  obs=" + reset.observation().length + " reward=" + step.reward());
        if (step.reward() != 1.0) {
            System.out.println("  FAIL: expected a reward of 1.0");
            failures++;
        }
        env.close();
        return failures;
    }

    /**
     * Stepping before reset must throw {@link ResetNeeded}.
     */
    private static int testOrderEnforcing() {
        System.out.println("=== OrderEnforcing ===");
        Env<float[], Integer> env = Gymnasium.make("CartPole-v1");
        int failures = 0;
        try {
            env.step(0);
            System.out.println("  FAIL: step() before reset() did not throw");
            failures++;
        } catch (ResetNeeded e) {
            System.out.println("  OK: ResetNeeded thrown — " + e.getMessage());
        }
        env.close();
        return failures;
    }

    /**
     * The wrapper-attribute protocol must work through the wrapper chain.
     */
    private static int testWrapperAttrs() {
        System.out.println("=== wrapper attributes ===");
        Env<float[], Integer> env = Gymnasium.make("CartPole-v1");
        int failures = 0;
        if (!env.hasWrapperAttr("has_reset")) {
            System.out.println("  FAIL: has_reset is not visible through the chain");
            failures++;
        }
        Object hasReset = env.getWrapperAttr("has_reset");
        System.out.println("  has_reset = " + hasReset);
        if (!Boolean.FALSE.equals(hasReset)) {
            System.out.println("  FAIL: has_reset should be false before reset()");
            failures++;
        }
        env.reset(0, null);
        if (!Boolean.TRUE.equals(env.getWrapperAttr("has_reset"))) {
            System.out.println("  FAIL: has_reset should be true after reset()");
            failures++;
        }
        if (!env.setWrapperAttr("custom_attr", 42)) {
            System.out.println("  FAIL: setWrapperAttr did not set the attribute");
            failures++;
        }
        System.out.println("  custom_attr = " + env.getWrapperAttr("custom_attr"));
        env.close();
        return failures;
    }

    /**
     * The space flattening utilities must match upstream's semantics.
     */
    private static int testSpaceUtils() {
        System.out.println("=== space utils ===");
        int failures = 0;

        Space<?> dict = new Dict<>(java.util.Map.of(
                "position", new Discrete(2),
                "velocity", new Box(0f, 1f, new long[]{2, 2})));

        int dim = SpaceUtils.flatdim(dict);
        System.out.println("  flatdim(Dict{position: Discrete(2), velocity: Box(2,2)}) = " + dim);
        if (dim != 6) {
            System.out.println("  FAIL: expected 6, got " + dim);
            failures++;
        }

        Space<?> flatSpace = SpaceUtils.flattenSpace(dict);
        System.out.println("  flatten_space -> " + flatSpace);
        if (flatSpace.getDim() != 6) {
            System.out.println("  FAIL: flattened space dim should be 6");
            failures++;
        }

        Object sample = dict.sample();
        Object flat = SpaceUtils.flatten(dict, sample);
        System.out.println("  flatten -> " + flat.getClass().getSimpleName()
                + " length " + ((float[]) flat).length);
        if (((float[]) flat).length != 6) {
            System.out.println("  FAIL: flattened sample should have 6 elements");
            failures++;
        }

        Object restored = SpaceUtils.unflatten(dict, flat);
        if (!(restored instanceof Map)) {
            System.out.println("  FAIL: unflatten should return a Map");
            failures++;
        } else {
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) restored;
            if (!m.containsKey("position") || !m.containsKey("velocity")) {
                System.out.println("  FAIL: unflatten lost keys: " + m.keySet());
                failures++;
            }
        }

        if (SpaceUtils.flatdim(new Discrete(5)) != 5) {
            System.out.println("  FAIL: flatdim(Discrete(5)) should be 5");
            failures++;
        }
        if (SpaceUtils.flatdim(new Box(0f, 1f, new long[]{3, 4, 5})) != 60) {
            System.out.println("  FAIL: flatdim(Box(3,4,5)) should be 60");
            failures++;
        }
        return failures;
    }

    /**
     * The vectorised environment must return batched rewards and flags.
     */
    private static int testVectorEnv() {
        System.out.println("=== vector env ===");
        @SuppressWarnings("unchecked")
        Supplier<Env<float[], Integer>>[] factories = new Supplier[3];
        for (int i = 0; i < factories.length; i++) {
            factories[i] = () -> Gymnasium.make("CartPole-v1");
        }
        int failures = 0;
        try (SyncVectorEnv<float[], Integer> envs =
                new SyncVectorEnv<>(factories, AutoresetMode.NEXT_STEP)) {
            System.out.println("  num_envs = " + envs.getNumEnvs());
            System.out.println("  autoreset_mode = " + envs.getMetadata().get("autoreset_mode"));
            System.out.println("  batched obs space = " + envs.getObservationSpace());

            float[][] obs = envs.reset(42, null);
            if (obs.length != 3) {
                System.out.println("  FAIL: expected 3 observations");
                failures++;
            }
            VectorStepResult<float[]> result = envs.step(new Integer[]{0, 1, 0});
            System.out.println("  rewards = " + java.util.Arrays.toString(result.rewards()));
            System.out.println("  terminations = " + java.util.Arrays.toString(result.terminations()));
            System.out.println("  truncations = " + java.util.Arrays.toString(result.truncations()));
            if (result.rewards().length != 3) {
                System.out.println("  FAIL: expected 3 rewards");
                failures++;
            }
            for (double r : result.rewards()) {
                if (r != 1.0) {
                    System.out.println("  FAIL: expected a reward of 1.0 per sub-environment");
                    failures++;
                    break;
                }
            }
        }
        return failures;
    }

    /**
     * Describe the wrapper chain of an environment.
     *
     * @param env the environment
     * @return the chain description
     */
    private static String describe(Env<?, ?> env) {
        StringBuilder sb = new StringBuilder();
        Env<?, ?> current = env;
        while (current instanceof org.bytedeco.pytorch.rl.gymnasium.core.Wrapper) {
            if (sb.length() > 0) {
                sb.append(" -> ");
            }
            sb.append(current.getClass().getSimpleName());
            current = ((org.bytedeco.pytorch.rl.gymnasium.core.Wrapper<?, ?>) current).getEnv();
        }
        sb.append(" -> ").append(current.getClass().getSimpleName());
        return sb.toString();
    }
}
