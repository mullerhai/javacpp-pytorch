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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;

/**
 * Actor-Critic policy for dictionary (multi-input) observation spaces.
 *
 * <p>
 * Each key of the observation space is encoded independently (CNN for images, flatten for
 * vectors). The encoded features are then concatenated and fed into a shared MLP trunk and
 * separate actor and value heads.
 * </p>
 */
public class MultiInputActorCriticPolicy extends ActorCriticPolicy {

    /** Per-key sub-features-extractor dimensions (mirrors CombinedExtractor in Python). */
    protected Map<String, Integer> subFeaturesDim = new HashMap<>();

    public MultiInputActorCriticPolicy(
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
            Dict dictSpace = (Dict) observationSpace;
            int total = 0;
            List<BaseFeaturesExtractor> subs = new ArrayList<>();
            for (Object o : dictSpace.getSpaces().entrySet()) {
                @SuppressWarnings("unchecked")
                Map.Entry<String, Space<?>> e = (Map.Entry<String, Space<?>>) o;
                String key = e.getKey();
                Space<?> sub = e.getValue();
                if (sub instanceof Box) {
                    long[] shape = ((Box) sub).getShape();
                    int dim;
                    if (shape.length == 3) {
                        // Image → 256-dim feature (matches CombinedExtractor default)
                        NatureCNN cnn = new NatureCNN(shape);
                        subs.add(new ImageFeatureWrapper(sub, cnn));
                        dim = 256;
                    } else {
                        int d = 1;
                        for (long s : shape) d *= s;
                        subs.add(new FlattenExtractor(sub));
                        dim = Math.max(1, d);
                    }
                    subFeaturesDim.put(key, dim);
                    total += dim;
                } else {
                    subs.add(new FlattenExtractor(sub));
                    int dim = 64;
                    subFeaturesDim.put(key, dim);
                    total += dim;
                }
            }
            featuresDim = total;
            featuresExtractor = new CombinedFeaturesExtractor(dictSpace, subs, subFeaturesDim, total);
            mlpExtractor = new MlpExtractor(featuresDim, netArch != null ? netArch : new long[]{256, 256});
        } catch (Throwable t) {
            // Fall back to flatten
            featuresExtractor = new FlattenExtractor(observationSpace);
        }
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        try {
            // Expecting observation to be a Map<String, Tensor>
            if (observation instanceof Map) {
                @SuppressWarnings("unchecked")
                Map<String, Tensor> obsMap = (Map<String, Tensor>) observation;
                // Stack per-key encoded features then run through MlpExtractor
                List<Tensor> perKey = new ArrayList<>();
                for (Object o : ((Dict) observationSpace).getSpaces().entrySet()) {
                    @SuppressWarnings("unchecked")
                    Map.Entry<String, Space<?>> e = (Map.Entry<String, Space<?>>) o;
                    Tensor t = obsMap.get(e.getKey());
                    if (t == null) continue;
                    try {
                        if (t.dim() == 0) t = t.unsqueeze(0);
                    } catch (Throwable ignore) {}
                    Tensor features = featuresExtractor != null
                        ? ((CombinedFeaturesExtractor) featuresExtractor).encodeKey(e.getKey(), t)
                        : t.reshape(-1);
                    perKey.add(features);
                }
                Tensor combined;
                if (perKey.isEmpty()) {
                    combined = torch.zeros(new long[]{1, featuresDim});
                } else {
                    combined = torch.cat(new org.bytedeco.pytorch.TensorVector(perKey.toArray(new Tensor[0])), 1);
                }
                return super.predict(combined, deterministic);
            }
            return super.predict(observation, deterministic);
        } catch (Throwable t) {
            return super.predict(observation, deterministic);
        }
    }

    @Override
    public Tensor predictValues(Tensor observations) {
        try {
            if (observations instanceof Map) {
                @SuppressWarnings("unchecked")
                Map<String, Tensor> obsMap = (Map<String, Tensor>) observations;
                List<Tensor> perKey = new ArrayList<>();
                for (Object o : ((Dict) observationSpace).getSpaces().entrySet()) {
                    @SuppressWarnings("unchecked")
                    Map.Entry<String, Space<?>> e = (Map.Entry<String, Space<?>>) o;
                    Tensor t = obsMap.get(e.getKey());
                    if (t == null) continue;
                    Tensor features = featuresExtractor != null
                        ? ((CombinedFeaturesExtractor) featuresExtractor).encodeKey(e.getKey(), t)
                        : t.reshape(-1);
                    perKey.add(features);
                }
                Tensor combined;
                if (perKey.isEmpty()) {
                    combined = torch.zeros(new long[]{1, featuresDim});
                } else {
                    combined = torch.cat(new org.bytedeco.pytorch.TensorVector(perKey.toArray(new Tensor[0])), 1);
                }
                return super.predictValues(combined);
            }
            return super.predictValues(observations);
        } catch (Throwable t) {
            return super.predictValues(observations);
        }
    }

    /** Encode a single key with its sub-extractor. */
    public Tensor encodeKey(String key, Tensor x) {
        if (featuresExtractor instanceof CombinedFeaturesExtractor) {
            return ((CombinedFeaturesExtractor) featuresExtractor).encodeKey(key, x);
        }
        try { return x.reshape(-1); } catch (Throwable t) { return x; }
    }

    /** Adapter for image sub-keys wrapping a NatureCNN. */
    public static class ImageFeatureWrapper extends BaseFeaturesExtractor {
        private final org.bytedeco.pytorch.nn.Module cnn;
        public ImageFeatureWrapper(Space<?> obsSpace, org.bytedeco.pytorch.nn.Module cnn) {
            super(obsSpace);
            this.cnn = cnn;
            this.featuresDim = 256;
        }
        public Tensor forward(Tensor x) {
            try {
                if (x.dim() == 3) x = x.unsqueeze(0);
            } catch (Throwable t) {}
            return cnn.forward(x);
        }
    }

    /**
     * Combined multi-input extractor: each key has its own sub-extractor; the overall features
     * dim is the sum of all sub-extractor dims.
     */
    public static class CombinedFeaturesExtractor extends BaseFeaturesExtractor {
        private final List<BaseFeaturesExtractor> extractors;
        private final Map<String, Integer> dims;
        private final List<String> orderedKeys = new ArrayList<>();

        public CombinedFeaturesExtractor(Space<?> obsSpace, List<BaseFeaturesExtractor> extractors,
                                         Map<String, Integer> dims, int totalDim) {
            super(obsSpace);
            this.extractors = extractors;
            this.dims = dims;
            this.featuresDim = totalDim;
            Dict d = (Dict) obsSpace;
            for (Object o : d.getSpaces().entrySet()) {
                @SuppressWarnings("unchecked")
                Map.Entry<String, Space<?>> e = (Map.Entry<String, Space<?>>) o;
                orderedKeys.add(e.getKey());
            }
        }

        public Tensor encodeKey(String key, Tensor x) {
            int idx = orderedKeys.indexOf(key);
            if (idx < 0 || idx >= extractors.size()) {
                try { return x.reshape(-1); } catch (Throwable t) { return x; }
            }
            return extractors.get(idx).forward(x);
        }

        @Override
        public Tensor forward(Tensor x) {
            // If x is a Map<String, Tensor>, concat encoded features. Otherwise fall back to flatten.
            if (x instanceof Map) {
                @SuppressWarnings("unchecked")
                Map<String, Tensor> obs = (Map<String, Tensor>) x;
                List<Tensor> encs = new ArrayList<>();
                for (String key : orderedKeys) {
                    Tensor t = obs.get(key);
                    if (t != null) encs.add(encodeKey(key, t));
                }
                if (encs.isEmpty()) return torch.zeros(new long[]{1, featuresDim});
                return torch.cat(new org.bytedeco.pytorch.TensorVector(encs.toArray(new Tensor[0])), 1);
            }
            try { return x.reshape(-1); } catch (Throwable t) { return x; }
        }
    }
}
