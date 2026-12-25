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
package org.bytedeco.pytorch.rl.stable_baselines3.common.torch_layers;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.TanhImpl;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.FlattenExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.NatureCNN;
import org.bytedeco.pytorch.rl.stable_baselines3.common.preprocessing.Preprocessing;

/**
 * Utility builders for common neural network architectures.
 *
 * <p>Mirrors sb3's {@code common.torch_layers}: helpers to construct MLPs, the Nature CNN,
 * the combined (multi-input) extractor, and the actor/critic MlpExtractor with separate
 * actor/critic trunk sizes.</p>
 */
public final class TorchLayers {

    private TorchLayers() {}

    /**
     * Build a sequential MLP: Linear → Activation → Linear → Activation → ... → Linear(out).
     *
     * @param inputDim     input dimension.
     * @param outputDim    output dimension (last layer).
     * @param netArch      hidden layer sizes (empty list ⇒ single linear layer).
     * @param activationFn activation class (e.g. ReLUImpl).
     * @param squashOutput if true, append a Tanh activation to the final layer (deterministic actor).
     */
    public static List<Module> createMlp(int inputDim, int outputDim, int[] netArch,
                                         Class<? extends Module> activationFn,
                                         boolean squashOutput) {
        List<Module> layers = new ArrayList<>();
        if (activationFn == null) activationFn = ReLUImpl.class;
        try {
            if (netArch == null || netArch.length == 0) {
                layers.add(new LinearImpl(inputDim, outputDim));
            } else {
                layers.add(new LinearImpl(inputDim, netArch[0]));
                layers.add(activationFn.getDeclaredConstructor().newInstance());
                for (int i = 0; i < netArch.length - 1; i++) {
                    layers.add(new LinearImpl(netArch[i], netArch[i + 1]));
                    layers.add(activationFn.getDeclaredConstructor().newInstance());
                }
                int last = netArch[netArch.length - 1];
                layers.add(new LinearImpl(last, outputDim));
            }
            if (squashOutput) {
                layers.add(new TanhImpl());
            }
        } catch (Throwable t) {
            // If reflection fails, fall back to a single linear layer
            layers.clear();
            layers.add(new LinearImpl(inputDim, outputDim));
        }
        return layers;
    }

    public static List<Module> createMlp(int inputDim, int outputDim, int[] netArch) {
        return createMlp(inputDim, outputDim, netArch, ReLUImpl.class, false);
    }

    /**
     * Multi-Input extractor: each Dict key has its own sub-extractor (CNN for images, flatten
     * otherwise), then the encoded features are concatenated. Mirrors sb3's
     * {@code CombinedExtractor}.
     */
    public static class CombinedExtractor extends BaseFeaturesExtractor {
        protected Map<String, Module> extractors = new HashMap<>();
        protected int totalConcatSize = 0;

        public CombinedExtractor(Space<?> observationSpace, int cnnOutputDim) {
            super(observationSpace);
            if (!(observationSpace instanceof Dict)) {
                throw new IllegalArgumentException("CombinedExtractor requires a Dict observation space");
            }
            Dict dict = (Dict) observationSpace;
            for (Object entry : dict.getSpaces().entrySet()) {
                if (entry instanceof java.util.Map.Entry) {
                    java.util.Map.Entry<?, ?> e = (java.util.Map.Entry<?, ?>) entry;
                    String key = String.valueOf(e.getKey());
                    Space<?> sub = e.getValue() instanceof Space ? (Space<?>) e.getValue() : null;
                    if (sub == null) continue;
                    if (Preprocessing.isImageSpace(sub, false, false)) {
                        long[] shape = ((Box) sub).getShape();
                        Module cnn = new NatureCNN(shape);
                        extractors.put(key, cnn);
                        totalConcatSize += cnnOutputDim;
                    } else {
                        Module flat = new FlattenExtractor(sub);
                        extractors.put(key, flat);
                        totalConcatSize += Preprocessing.getFlattenedObsDim(sub);
                    }
                }
            }
            this.featuresDim = totalConcatSize;
        }

        public Tensor forward(Map<String, Tensor> observations) {
            List<Tensor> encs = new ArrayList<>();
            for (Map.Entry<String, Module> e : extractors.entrySet()) {
                Tensor t = observations.get(e.getKey());
                if (t == null) continue;
                encs.add(e.getValue().forward(t));
            }
            if (encs.isEmpty()) return org.bytedeco.pytorch.global.torch.zeros(new long[]{1, totalConcatSize});
            return org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(encs.toArray(new Tensor[0])), 1);
        }

        public int getFeaturesDim() { return totalConcatSize; }
    }

    /**
     * Returns separate (actor_arch, critic_arch) for off-policy actor-critic algorithms.
     * Supports either {@code net_arch = [list]} (shared) or {@code {pi, qf}} dict.
     */
    public static int[][] getActorCriticArch(Object netArch) {
        if (netArch instanceof int[]) {
            int[] arr = (int[]) netArch;
            return new int[][]{arr, arr.clone()};
        }
        if (netArch instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, int[]> map = (Map<String, int[]>) netArch;
            int[] actor = map.getOrDefault("pi", new int[0]);
            int[] critic = map.getOrDefault("qf", new int[0]);
            return new int[][]{actor, critic};
        }
        if (netArch instanceof long[]) {
            long[] arr = (long[]) netArch;
            int[] iarr = new int[arr.length];
            for (int i = 0; i < arr.length; i++) iarr[i] = (int) arr[i];
            return new int[][]{iarr, iarr.clone()};
        }
        return new int[][]{new int[]{256, 256}, new int[]{256, 256}};
    }
}
