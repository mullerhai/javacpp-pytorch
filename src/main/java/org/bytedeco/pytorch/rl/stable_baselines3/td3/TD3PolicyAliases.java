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
package org.bytedeco.pytorch.rl.stable_baselines3.td3;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;

/**
 * TD3 policy aliases.
 */
public final class TD3PolicyAliases {

    private TD3PolicyAliases() {}

    public static class MlpPolicy extends TD3Policy {
        public MlpPolicy(Space<?> obsSpace, Space<?> actSpace, Schedule lr) {
            super(obsSpace, actSpace, lr, null, null);
        }
    }

    public static class CnnPolicy extends TD3Policy {
        public CnnPolicy(Space<?> obsSpace, Space<?> actSpace, Schedule lr) {
            super(obsSpace, actSpace, lr, null, null);
        }
    }

    public static class MultiInputPolicy extends TD3Policy {
        public MultiInputPolicy(Space<?> obsSpace, Space<?> actSpace, Schedule lr) {
            super(obsSpace, actSpace, lr, null, null);
        }
    }
}
