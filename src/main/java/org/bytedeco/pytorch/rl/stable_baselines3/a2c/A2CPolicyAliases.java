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
package org.bytedeco.pytorch.rl.stable_baselines3.a2c;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticCnnPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.MultiInputActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;

/**
 * Policy aliases for A2C, mirroring the Python sb3 module.
 */
public final class A2CPolicyAliases {

    private A2CPolicyAliases() {}

    /** MLP policy (vector obs). */
    public static class MlpPolicy extends ActorCriticPolicy {
        public MlpPolicy(Space<?> obsSpace, Space<?> actSpace, Schedule lr) {
            super(obsSpace, actSpace, lr, null, null, 0.0f, true);
        }
    }

    /** CNN policy (image obs). */
    public static class CnnPolicy extends ActorCriticCnnPolicy {
        public CnnPolicy(Space<?> obsSpace, Space<?> actSpace, Schedule lr) {
            super(obsSpace, actSpace, lr, null, null, 0.0f, true);
        }
    }

    /** Multi-input policy (dict obs). */
    public static class MultiInputPolicy extends MultiInputActorCriticPolicy {
        public MultiInputPolicy(Space<?> obsSpace, Space<?> actSpace, Schedule lr) {
            super(obsSpace, actSpace, lr, null, null, 0.0f, true);
        }
    }
}
