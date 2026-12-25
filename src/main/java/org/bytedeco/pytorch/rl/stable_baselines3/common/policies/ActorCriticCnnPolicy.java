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
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;

/**
 * Actor-Critic policy for image observations.
 *
 * <p>
 * Wraps a {@link NatureCNN} features extractor and feeds the resulting embedding into the actor
 * and value heads. For continuous action spaces the policy produces a diagonal Gaussian
 * distribution; for discrete action spaces a categorical one.
 * </p>
 */
public class ActorCriticCnnPolicy extends ActorCriticPolicy {

    /** Override the features extractor to be a {@link NatureCNN}. */
    public ActorCriticCnnPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            Schedule lrSchedule,
            long[] netArch,
            ActivationFn activationFn,
            float logStdInit,
            boolean orthoInit
    ) {
        super(observationSpace, actionSpace, lrSchedule, netArch, activationFn, logStdInit, orthoInit);
        try {
            long[] shape = ((Box) observationSpace).getShape();
            NatureCNN cnn = new NatureCNN(shape);
            featuresExtractor = new CnnFeaturesWrapper(observationSpace, cnn, 512);
            featuresDim = 512;
            // Re-build the MLP extractor now that featuresDim is known
            mlpExtractor = new MlpExtractor(featuresDim, netArch != null ? netArch : new long[]{256, 256});
        } catch (Throwable t) {
            // Fall back to FlattenExtractor
            featuresExtractor = new FlattenExtractor(observationSpace);
            featuresDim = ((Box) observationSpace).getShape()[0] == 0 ? 1 : (int) (((Box) observationSpace).getShape()[0]);
        }
    }

    /** Internal helper that adapts {@link NatureCNN} (a {@link Module}) to {@link BaseFeaturesExtractor}. */
    public static class CnnFeaturesWrapper extends BaseFeaturesExtractor {
        private final Module cnn;
        private final int featuresDimLocal;
        public CnnFeaturesWrapper(Space<?> obsSpace, Module cnn, int featuresDimLocal) {
            super(obsSpace);
            this.cnn = cnn;
            this.featuresDimLocal = featuresDimLocal;
            this.featuresDim = featuresDimLocal;
        }
        public Tensor forward(Tensor x) { return cnn.forward(x); }
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        // CNN preprocessing: scale by 1/255 if images
        try {
            Tensor obs = preprocessObs(observation);
            if (obs.dim() == 3) obs = obs.unsqueeze(0);
            return super.predict(obs, deterministic);
        } catch (Throwable t) {
            return super.predict(observation, deterministic);
        }
    }

    @Override
    public Tensor predictValues(Tensor observations) {
        try {
            Tensor obs = preprocessObs(observations);
            if (obs.dim() == 3) obs = obs.unsqueeze(0);
            return super.predictValues(obs);
        } catch (Throwable t) {
            return super.predictValues(observations);
        }
    }

    @Override
    protected Tensor preprocessObs(Tensor observation) {
        if (observation == null) return null;
        if (normalizeImages && observationSpace instanceof Box) {
            try { return observation.div(new org.bytedeco.pytorch.Scalar(255.0f)); }
            catch (Throwable t) { return observation; }
        }
        return observation;
    }
}
