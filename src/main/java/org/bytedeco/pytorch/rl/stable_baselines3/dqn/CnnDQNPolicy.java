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
package org.bytedeco.pytorch.rl.stable_baselines3.dqn;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.NatureCNN;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;

/**
 * DQN CNN policy for image observations. Uses {@link NatureCNN}
 * as the features extractor.
 */
public class CnnDQNPolicy extends DQNPolicy {
    public CnnDQNPolicy(Space<?> observationSpace, Space<?> actionSpace, Schedule lrSchedule,
                        long[] netArch, ActivationFn activationFn) {
        super(observationSpace, actionSpace, lrSchedule, netArch, activationFn);
    }
}
