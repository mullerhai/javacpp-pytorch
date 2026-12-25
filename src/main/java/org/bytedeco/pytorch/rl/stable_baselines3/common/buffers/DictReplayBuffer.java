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
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.her.HerReplayBuffer;

/**
 * DictReplayBuffer - replay buffer for dictionary (multi-input) observation spaces.
 *
 * <p>
 * Stores observations and next_observations as a map keyed by the observation space's keys.
 * Each key has its own pre-allocated tensor of shape {@code [bufferSize, nEnvs, *keyShape]}.
 * </p>
 *
 * <p>
 * Used by HER and by algorithms supporting dictionary observations (e.g. {@code MultiInputPolicy}).
 * </p>
 */
public class DictReplayBuffer extends ReplayBuffer {

    /** Per-key observations: shape [bufferSize, nEnvs, *keyShape] */
    protected Map<String, Tensor> observations = new HashMap<>();
    /** Per-key next observations */
    protected Map<String, Tensor> nextObservations = new HashMap<>();
    /** Stored info dictionaries (per env, per step) */
    protected Map<Integer, List<Map<String, Object>>> infos;
    /** Per-key episode-timeout bookkeeping (default: zeros) */
    protected Tensor timeouts;

    public DictReplayBuffer(
            int bufferSize,
            Space<?> observationSpace,
            Space<?> actionSpace,
            Device device,
            int nEnvs
    ) {
        super(bufferSize, observationSpace, actionSpace, device, nEnvs);
        allocateTensorsDict();
        try {
            timeouts = torch.zeros(new long[]{bufferSize, nEnvs},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        } catch (Throwable t) {
            timeouts = torch.zeros(new long[]{bufferSize, nEnvs});
        }
    }

    public DictReplayBuffer(
            int bufferSize,
            Space<?> observationSpace,
            Space<?> actionSpace,
            Device device,
            int nEnvs,
            boolean optimizeMemoryUsage
    ) {
        super(bufferSize, observationSpace, actionSpace, device, nEnvs, optimizeMemoryUsage);
        allocateTensorsDict();
        try {
            timeouts = torch.zeros(new long[]{bufferSize, nEnvs},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        } catch (Throwable t) {
            timeouts = torch.zeros(new long[]{bufferSize, nEnvs});
        }
    }

    /**
     * Allocate per-key tensors based on the Dict observation space.
     */
    protected void allocateTensorsDict() {
        if (!(observationSpace instanceof Dict)) {
            return;
        }
        Dict dictSpace = (Dict) observationSpace;
        Map<String, Space<?>> subspaces = dictSpace.getSpaces();
        TensorOptions opts = new TensorOptions();
        try { opts = opts.dtype(new ScalarTypeOptional(ScalarType.Float)); } catch (Throwable t) {}

        for (Map.Entry<String, Space<?>> entry : subspaces.entrySet()) {
            String key = entry.getKey();
            Space<?> sub = entry.getValue();
            long[] shape = computeKeyShape(sub);
            // Insert a leading 1 dimension for the env axis, since per-key shape doesn't include nEnvs
            long[] fullShape = new long[shape.length + 2];
            fullShape[0] = bufferSize;
            fullShape[1] = nEnvs;
            for (int i = 0; i < shape.length; i++) {
                fullShape[i + 2] = shape[i];
            }
            try {
                Tensor obs = torch.zeros(fullShape, opts);
                observations.put(key, obs);
                if (!optimizeMemoryUsage) {
                    Tensor nextObs = torch.zeros(fullShape, opts);
                    nextObservations.put(key, nextObs);
                }
            } catch (Throwable t) {
                // Fallback: at least allocate a 2D tensor
                try {
                    Tensor obs = torch.zeros(new long[]{bufferSize, nEnvs});
                    observations.put(key, obs);
                    if (!optimizeMemoryUsage) {
                        Tensor nextObs = torch.zeros(new long[]{bufferSize, nEnvs});
                        nextObservations.put(key, nextObs);
                    }
                } catch (Throwable t2) {}
            }
        }
    }

    private static long[] computeKeyShape(Space<?> space) {
        if (space instanceof Box) {
            return ((Box) space).getShape();
        } else if (space instanceof Discrete) {
            return new long[]{1};
        } else if (space instanceof MultiDiscrete) {
            return new long[]{((MultiDiscrete) space).getNvec().length};
        } else if (space instanceof MultiBinary) {
            return new long[]{((MultiBinary) space).getN()};
        } else if (space instanceof Dict) {
            Map<String, Space<?>> subs = ((Dict) space).getSpaces();
            long total = 0;
            for (Space<?> s : subs.values()) {
                long[] sh = computeKeyShape(s);
                for (long d : sh) total = Math.max(total, d);
            }
            return new long[]{total};
        }
        return new long[]{1};
    }

    @Override
    public void add(Object... args) {
        // For DictReplayBuffer we expect (obs, next_obs, action, reward, done, infos)
        if (args.length < 5) return;
        try {
            @SuppressWarnings("unchecked")
            Map<String, Tensor> obs = (Map<String, Tensor>) args[0];
            @SuppressWarnings("unchecked")
            Map<String, Tensor> nextObs = (Map<String, Tensor>) args[1];
            Tensor action = (Tensor) args[2];
            float reward = ((Number) args[3]).floatValue();
            boolean done = (Boolean) args[4];

            int p = pos;
            for (Map.Entry<String, Tensor> e : observations.entrySet()) {
                String key = e.getKey();
                Tensor buf = e.getValue();
                if (buf == null || obs == null) continue;
                Tensor src = obs.get(key);
                if (src == null) continue;
                try {
                    // Match the trailing dims of buf[p] (which has shape [nEnvs, *keyShape])
                    // by reshaping src to [1, *srcShape] when nEnvs == 1.
                    Tensor toStore = src;
                    if (nEnvs == 1 && src.dim() + 1 == buf.dim()) {
                        toStore = src.unsqueeze(0);
                    } else if (src.dim() == buf.dim()) {
                        // src is already shaped like the full buffer; only allowed when nEnvs == 1.
                        toStore = src.unsqueeze(0);
                    }
                    buf.select(0, p).copy_(toStore);
                } catch (Throwable t) {}
            }
            if (!optimizeMemoryUsage) {
                for (Map.Entry<String, Tensor> e : nextObservations.entrySet()) {
                    String key = e.getKey();
                    Tensor buf = e.getValue();
                    if (buf == null || nextObs == null) continue;
                    Tensor src = nextObs.get(key);
                    if (src == null) continue;
                    try {
                        Tensor toStore = src;
                        if (src.dim() + 1 == buf.dim()) {
                            toStore = src.unsqueeze(0);
                        } else if (src.dim() == buf.dim()) {
                            toStore = src.unsqueeze(0);
                        }
                        buf.select(0, p).copy_(toStore);
                    } catch (Throwable t) {}
                }
            }
            if (actions != null && action != null) {
                try {
                    Tensor toStore = action;
                    if (action.dim() + 1 == actions.dim()) {
                        toStore = action.unsqueeze(0);
                    }
                    actions.select(0, p).copy_(toStore);
                } catch (Throwable t) {}
            }
            if (rewards != null) {
                try { rewards.narrow(0, p, 1).fill_(new org.bytedeco.pytorch.Scalar(reward)); } catch (Throwable t) {}
            }
            if (dones != null) {
                try { dones.narrow(0, p, 1).fill_(new org.bytedeco.pytorch.Scalar(done ? 1.0f : 0.0f)); } catch (Throwable t) {}
            }

            pos++;
            if (pos >= bufferSize) {
                full = true;
                pos = 0;
            }
        } catch (Throwable t) {}
    }

    @Override
    public void extend(List<?>... lists) {
        try {
            for (int i = 0; i < lists[0].size(); i++) {
                Object[] args = new Object[lists.length];
                for (int j = 0; j < lists.length; j++) {
                    args[j] = lists[j].get(i);
                }
                add(args);
            }
        } catch (Throwable t) {}
    }

    /**
     * Sample a batch of transitions. Returns {@link DictReplayBufferSamples}.
     *
     * <p>Note: declared with the {@link BufferSamples} return type (covariant override of
     * {@link BaseBuffer#sample(int)}) so that existing off-policy algorithm code keeps
     * working; callers expecting a {@code DictReplayBufferSamples} can downcast.</p>
     */
    @Override
    public DictReplayBufferSamples sample(int batchSize) {
        try {
            int upperBound = full ? bufferSize : pos;
            if (upperBound <= 0) upperBound = 1;
            int[] batchIndices = new int[batchSize];
            int[] envIndices = new int[batchSize];
            java.util.Random rand = new java.util.Random();
            for (int i = 0; i < batchSize; i++) {
                batchIndices[i] = rand.nextInt(upperBound);
                envIndices[i] = rand.nextInt(Math.max(1, nEnvs));
            }
            return gatherSamples(batchIndices, envIndices);
        } catch (Throwable t) {
            return DictReplayBufferSamples.empty(batchSize);
        }
    }

    /**
     * Gather the (batch_indices, env_indices) subset of every stored tensor.
     *
     * <p>Used by {@link #sample(int)} and by {@link HerReplayBuffer}
     * to materialise real and virtual transitions.</p>
     */
    public DictReplayBufferSamples gatherSamples(int[] batchIndices, int[] envIndices) {
        int n = batchIndices.length;
        Map<String, Tensor> obsOut = new HashMap<>();
        Map<String, Tensor> nextObsOut = new HashMap<>();
        for (String key : observations.keySet()) {
            try {
                obsOut.put(key, selectMulti(observations.get(key), batchIndices, envIndices, 0));
            } catch (Throwable t) {
                obsOut.put(key, torch.zeros(new long[]{n}));
            }
            if (!optimizeMemoryUsage && nextObservations.containsKey(key)) {
                try {
                    nextObsOut.put(key, selectMulti(nextObservations.get(key), batchIndices, envIndices, 0));
                } catch (Throwable t) {
                    nextObsOut.put(key, torch.zeros(new long[]{n}));
                }
            }
        }
        Tensor act = actions != null ? selectMulti(actions, batchIndices, envIndices, 0) : torch.zeros(new long[]{n});
        Tensor rew = rewards != null ? selectMulti(rewards, batchIndices, envIndices, 0) : torch.zeros(new long[]{n});
        Tensor dn = dones != null ? selectMulti(dones, batchIndices, envIndices, 0) : torch.zeros(new long[]{n});
        // zero out dones that are due to timeouts so they are not used for bootstrap
        if (timeouts != null) {
            try {
                Tensor toSel = selectMulti(timeouts, batchIndices, envIndices, 0);
                Tensor dnClamped = torch.clamp_max(dn, new org.bytedeco.pytorch.Scalar(1.0f));
                Tensor timeoutClamped = torch.clamp_max(toSel, new org.bytedeco.pytorch.Scalar(1.0f));
                // mask = 1 - clamp_max(timeouts, 1): negate and add 1
                Tensor mask = torch.add(timeoutClamped.mul(new org.bytedeco.pytorch.Scalar(-1.0f)),
                    new org.bytedeco.pytorch.Scalar(1.0f));
                dn = torch.mul(dnClamped, mask);
            } catch (Throwable ignored) {}
        }
        return new DictReplayBufferSamples(obsOut, act, nextObsOut, dn, rew);
    }

    /**
     * Gather {@code src[batch_indices[i], env_indices[i], :trailing]} into a single tensor.
     */
    protected static Tensor selectMulti(Tensor src, int[] batchIndices, int[] envIndices, int trailingDim) {
        int n = batchIndices.length;
        long[] srcShape;
        try {
            srcShape = src.sizes().vec().get();
        } catch (Throwable t) {
            return torch.zeros(new long[]{n});
        }
        // Build a long index tensor of shape [n, 2]
        long[] idxData = new long[n * 2];
        for (int i = 0; i < n; i++) {
            idxData[i * 2] = batchIndices[i];
            idxData[i * 2 + 1] = envIndices[i];
        }
        Tensor idx = Utils.fromLongArray(idxData)
            .reshape(new long[]{n, 2});
        try {
            org.bytedeco.pytorch.TensorIndexVector idxs = new org.bytedeco.pytorch.TensorIndexVector(idx);
            return src.index(idxs);
        } catch (Throwable t) {
            // Fallback to a simple gather: select first dim one by one and concat
            org.bytedeco.pytorch.TensorVector vec = new TensorVector();
            for (int i = 0; i < n; i++) {
                try {
                    vec.push_back(src.select(0, batchIndices[i]).select(1, envIndices[i]));
                } catch (Throwable ignored) {}
            }
            try {
                return torch.cat(vec, 0);
            } catch (Throwable ignored2) {
                return torch.zeros(new long[]{n});
            }
        }
    }

    public Map<String, Tensor> getObservationsDict() { return observations; }

    /**
     * Set the timeout flag at the given position.
     */
    public void setTimeout(int pos, int envIdx, float value) {
        if (timeouts == null) return;
        try {
            timeouts.narrow(0, pos, 1).narrow(1, envIdx, 1).fill_(new org.bytedeco.pytorch.Scalar(value));
        } catch (Throwable t) {}
    }

    @Override
    public Tensor getObservations() {
        // Not meaningful for DictReplayBuffer. Returns null to avoid misuse.
        return null;
    }

    public static class Builder {
        public static DictReplayBufferSamples combine(DictReplayBufferSamples a, DictReplayBufferSamples b) {
            // Concat observations & next_observations dicts
            Map<String, Tensor> obs = new HashMap<>();
            Map<String, Tensor> nextObs = new HashMap<>();
            for (String key : a.getObservations().keySet()) {
                try {
                    obs.put(key, torch.cat(new org.bytedeco.pytorch.TensorVector(
                        a.getObservations().get(key), b.getObservations().get(key))));
                } catch (Throwable t) {
                    obs.put(key, a.getObservations().get(key));
                }
                try {
                    nextObs.put(key, torch.cat(new org.bytedeco.pytorch.TensorVector(
                        a.getNextObservations().get(key), b.getNextObservations().get(key))));
                } catch (Throwable t) {
                    nextObs.put(key, a.getNextObservations().get(key));
                }
            }
            Tensor act = torch.cat(new org.bytedeco.pytorch.TensorVector(a.actions(), b.actions()));
            Tensor rew = torch.cat(new org.bytedeco.pytorch.TensorVector(a.rewards(), b.rewards()));
            Tensor dn = torch.cat(new org.bytedeco.pytorch.TensorVector(a.dones(), b.dones()));
            return new DictReplayBufferSamples(obs, act, nextObs, dn, rew);
        }
    }
}
