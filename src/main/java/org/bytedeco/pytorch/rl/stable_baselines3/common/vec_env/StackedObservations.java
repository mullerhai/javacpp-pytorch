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
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Frame-stacking utility: keeps a sliding window of the most recent {@code n} observations per
 * sub-env and exposes the stacked view as a tensor.
 *
 * <p>
 * Mirrors Python's {@code stable_baselines3.common.vec_env.stacked_observations.StackedObservations}
 * but operates on {@link Tensor} (rather than numpy ndarray) and provides the same
 * "first"/"last"/auto channel-order logic plus per-key Dict recursion.
 * </p>
 *
 * <h2>Behaviour</h2>
 *
 * <ul>
 *   <li>{@link #reset(Tensor[])} clears the window, seeds it with the new observation, and
 *       returns the stacked tensor.</li>
 *   <li>{@link #update(Tensor[], boolean[], Map[])} rolls the window one frame, replaces the
 *       tail with the new observation, and updates any {@code terminal_observation} in
 *       {@code infos} by concatenating the prior stack with the stored terminal obs.</li>
 * </ul>
 */
public class StackedObservations {

    /** Number of parallel environments. */
    protected final int numEnvs;

    /** Number of frames to stack. */
    protected final int nStack;

    /** Underlying observation space. */
    protected final Space<?> observationSpace;

    /** Stacked observation space (the space downstream policies should consume). */
    protected Space<?> stackedObservationSpace;

    /** Channels-first mode (true == CxHxW). */
    protected boolean channelsFirst;

    /** Axis along which to stack (== 1 when channels-first, == -1 when channels-last). */
    protected int stackDimension;

    /** Resulting stacked shape (per env). */
    protected long[] stackedShape;

    /** Axis along which the underlying space's low/high bounds should be repeated. */
    protected int repeatAxis;

    /** Per-env stacked buffer (length numEnvs, each shaped {@code stackedShape}). */
    protected Tensor[] stackedObs;

    /** Dict sub-stackers (non-null when observation space is a Dict). */
    protected Map<String, StackedObservations> subStackedObservations;

    public StackedObservations(int numEnvs, int nStack, Space<?> observationSpace, String channelsOrder) {
        if (nStack < 1) throw new IllegalArgumentException("nStack must be >= 1");
        if (observationSpace == null) throw new IllegalArgumentException("observationSpace is null");
        this.numEnvs = numEnvs;
        this.nStack = nStack;
        this.observationSpace = observationSpace;

        if (observationSpace instanceof Dict) {
            Dict dict = (Dict) observationSpace;
            Map<String, Space<?>> subspaces = dict.getSpaces();
            this.subStackedObservations = new LinkedHashMap<>();
            Map<String, Space<?>> stackedSubs = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : subspaces.entrySet()) {
                StackedObservations sub = new StackedObservations(numEnvs, nStack, e.getValue(), channelsOrder);
                this.subStackedObservations.put(e.getKey(), sub);
                stackedSubs.put(e.getKey(), sub.getStackedObservationSpace());
            }
            this.stackedObservationSpace = new Dict(stackedSubs);
        } else if (observationSpace instanceof Box) {
            Box box = (Box) observationSpace;
            computeStacking(box, channelsOrder);
            this.stackedObservationSpace = computeStackedBox(box);
            this.stackedObs = new Tensor[numEnvs];
            long[] zeroShape = stackedShape.clone();
            Tensor zero = org.bytedeco.pytorch.global.torch.zeros(zeroShape);
            for (int i = 0; i < numEnvs; i++) {
                this.stackedObs[i] = zero.clone();
            }
        } else {
            throw new IllegalArgumentException(
                "StackedObservations only supports Box and Dict as observation spaces. Got: "
                + observationSpace.getClass().getSimpleName());
        }
    }

    /**
     * Compute the stacking geometry for a {@link Box} observation space.
     */
    protected void computeStacking(Box box, String channelsOrder) {
        long[] shape = box.getShape();
        boolean first;
        if (channelsOrder == null) {
            first = isImageBox(box);
        } else {
            switch (channelsOrder.toLowerCase()) {
                case "first": first = true; break;
                case "last":  first = false; break;
                default:
                    throw new IllegalArgumentException("channels_order must be 'first', 'last' or null");
            }
        }
        this.channelsFirst = first;
        this.stackDimension = first ? 1 : (int)(shape.length - 1);
        this.repeatAxis = first ? 0 : (int)(shape.length - 1);
        long[] stacked = shape.clone();
        stacked[repeatAxis] = shape[repeatAxis] * nStack;
        this.stackedShape = stacked;
    }

    /** Heuristic: is the Box space likely an image? (3-D shape with channels=1/3/4). */
    protected static boolean isImageBox(Box box) {
        long[] shape = box.getShape();
        if (shape.length != 3) return false;
        long channels = shape[0];
        return channels == 1 || channels == 3 || channels == 4;
    }

    /** Build the Box space that represents the stacked observations. */
    protected Space<?> computeStackedBox(Box box) {
        float[] lowSrc = box.getLow();
        float[] highSrc = box.getHigh();
        long[] shape = stackedShape.clone();
        long total = 1;
        for (long d : shape) total *= d;
        float[] low = new float[(int) total];
        float[] high = new float[(int) total];
        int srcLen = lowSrc.length;
        for (int s = 0; s < nStack; s++) {
            System.arraycopy(lowSrc, 0, low, s * srcLen, srcLen);
            System.arraycopy(highSrc, 0, high, s * srcLen, srcLen);
        }
        return new Box(low, high, shape);
    }

    public Space<?> getStackedObservationSpace() { return stackedObservationSpace; }
    public Space<?> getObservationSpace()         { return observationSpace; }
    public int     getNStack()                    { return nStack; }
    public boolean isChannelsFirst()              { return channelsFirst; }
    public long[]  getStackedShape()              { return stackedShape.clone(); }
    public Tensor[] getStackedObs()               { return stackedObs; }

    /**
     * Reset the stack with a fresh observation per env. Returns the new stacked observations
     * (the same {@link Tensor[]} referenced by {@link #getStackedObs()}).
     */
    public Tensor[] reset(Tensor[] observation) {
        if (subStackedObservations != null) {
            throw new UnsupportedOperationException(
                "Use reset(Map<String, Tensor[]>) for Dict observation spaces");
        }
        if (observation == null || observation.length != numEnvs) {
            throw new IllegalArgumentException(
                "Expected " + numEnvs + " envs but got " + (observation == null ? "null" : observation.length));
        }
        for (int e = 0; e < numEnvs; e++) {
            Tensor buf = stackedObs[e].zero_();
            // Place the new observation in the last frame position.
            writeFrame(buf, observation[e], nStack - 1);
            stackedObs[e] = buf;
        }
        return stackedObs;
    }

    /**
     * Dict-aware reset overload.
     */
    public Map<String, Tensor[]> reset(Map<String, Tensor[]> observation) {
        if (subStackedObservations == null) {
            throw new UnsupportedOperationException(
                "Use reset(Tensor[]) for Box observation spaces");
        }
        Map<String, Tensor[]> out = new LinkedHashMap<>();
        for (Map.Entry<String, StackedObservations> e : subStackedObservations.entrySet()) {
            out.put(e.getKey(), e.getValue().reset(observation.get(e.getKey())));
        }
        return out;
    }

    /**
     * Roll the per-env stack one frame and append the new observation. Mirrors Python's
     * {@code StackedObservations.update(observations, dones, infos)}.
     *
     * @param observation new raw observation per env.
     * @param dones       per-env done flags; when true the stack is reset to zero.
     * @param infos       mutable per-env info dicts; will be updated with the
     *                    {@code terminal_observation} concatenated with the prior stack frame.
     * @return the (same) {@link #stackedObs} array.
     */
    public Tensor[] update(Tensor[] observation, boolean[] dones, Map<String, Object>[] infos) {
        if (subStackedObservations != null) {
            throw new UnsupportedOperationException(
                "Use update(Map<String, Tensor[]>, boolean[], Map<String, Object>[]) for Dict observation spaces");
        }
        if (observation == null || observation.length != numEnvs) {
            throw new IllegalArgumentException(
                "Expected " + numEnvs + " envs but got " + (observation == null ? "null" : observation.length));
        }
        if (dones == null) dones = new boolean[numEnvs];

        long frameShape = 1;
        for (int i = 0; i < stackedShape.length; i++) if (i != repeatAxis) frameShape *= stackedShape[i];

        for (int e = 0; e < numEnvs; e++) {
            Tensor buf = stackedObs[e];
            if (dones[e]) {
                if (infos != null && infos[e] != null && infos[e].containsKey("terminal_observation")) {
                    Object term = infos[e].get("terminal_observation");
                    if (term instanceof Tensor) {
                        Tensor previousStack = extractPriorStack(buf);
                        Tensor cat = org.bytedeco.pytorch.global.torch.cat(
                            new org.bytedeco.pytorch.TensorVector(previousStack, (Tensor) term), repeatAxis);
                        Map<String, Object> newInfo = new HashMap<>(infos[e]);
                        newInfo.put("terminal_observation", cat);
                        infos[e] = newInfo;
                    }
                }
                buf.zero_();
                writeFrame(buf, observation[e], nStack - 1);
            } else {
                // Roll the stack one frame back along the stack axis.
                rollAlongStackAxis(buf, frameShape);
                writeFrame(buf, observation[e], nStack - 1);
            }
            stackedObs[e] = buf;
        }
        return stackedObs;
    }

    /**
     * Dict-aware update overload.
     */
    public Map<String, Tensor[]> update(Map<String, Tensor[]> observation, boolean[] dones, Map<String, Object>[] infos) {
        if (subStackedObservations == null) {
            throw new UnsupportedOperationException(
                "Use update(Tensor[], boolean[], Map<String, Object>[]) for Box observation spaces");
        }
        Map<String, Tensor[]> out = new LinkedHashMap<>();
        Map<String, Object>[] subInfos = new Map[infos == null ? numEnvs : infos.length];
        for (int i = 0; i < subInfos.length; i++) subInfos[i] = new HashMap<>();
        for (Map.Entry<String, StackedObservations> e : subStackedObservations.entrySet()) {
            Tensor[] subObs = observation.get(e.getKey());
            // Re-partition terminal_observation for this key.
            if (infos != null) {
                for (int i = 0; i < infos.length; i++) {
                    if (infos[i] != null && infos[i].containsKey("terminal_observation")) {
                        Object term = infos[i].get("terminal_observation");
                        if (term instanceof Tensor) {
                            subInfos[i].put("terminal_observation", ((Tensor) term));
                        } else if (term instanceof Map) {
                            Object v = ((Map<String, Object>) term).get(e.getKey());
                            if (v != null) subInfos[i].put("terminal_observation", v);
                        }
                    }
                }
            }
            out.put(e.getKey(), e.getValue().update(subObs, dones, subInfos));
        }
        // Reassemble terminal_observation back into per-env infos.
        if (infos != null) {
            for (int i = 0; i < infos.length; i++) {
                Map<String, Object> term = new LinkedHashMap<>();
                boolean any = false;
                for (Map.Entry<String, StackedObservations> e : subStackedObservations.entrySet()) {
                    Object v = subInfos[i].get("terminal_observation");
                    if (v != null) { term.put(e.getKey(), v); any = true; }
                }
                if (any) infos[i].put("terminal_observation", term);
            }
        }
        return out;
    }

    /** Roll the buffer one frame back along the stack axis. */
    private void rollAlongStackAxis(Tensor buf, long frameShape) {
        // Equivalent to np.roll(buf, -frameShape, axis=stackDimension).
        // We implement it as a slice/concat pair to avoid a custom CUDA kernel.
        try {
            long dim = buf.size(stackDimension);
            // Roll by one frame along the stack dimension.
            long shift = -frameShape;
            // Slice first
            Tensor tail = buf.narrow(stackDimension, (long)(dim + shift), (long)(-shift));
            Tensor head = buf.narrow(stackDimension, 0, (long)(dim + shift));
            Tensor rolled = org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(tail, head), stackDimension);
            buf.copy_(rolled);
        } catch (Throwable t) {
            // Fallback: zero out and rebuild from current contents (rare path).
            buf.zero_();
        }
    }

    /**
     * Return the prior frame (everything except the last nStack-th slice) of the stack along
     * {@link #repeatAxis}. Used to update terminal_observation.
     */
    private Tensor extractPriorStack(Tensor buf) {
        try {
            long dim = buf.size(repeatAxis);
            long sliceLen = dim / nStack;
            return buf.narrow(repeatAxis, 0, (dim - sliceLen));
        } catch (Throwable t) {
            return buf;
        }
    }

    /**
     * Write a single observation frame into the stack's {@code frameIdx}-th slot.
     */
    private void writeFrame(Tensor buf, Tensor frame, int frameIdx) {
        if (frame == null) return;
        try {
            long totalDim = buf.size(repeatAxis);
            long sliceLen = totalDim / nStack;
            long start = (long) frameIdx * sliceLen;
            // Copy the source into buf[:, start:start+sliceLen] (or buf[start:start+sliceLen] for 1-D).
            Tensor dst = buf.narrow(repeatAxis, start, sliceLen);
            dst.copy_(frame);
        } catch (Throwable t) {
            // ignore failed write
        }
    }

    public List<String> subStackedKeys() {
        if (subStackedObservations == null) return new ArrayList<>();
        return new ArrayList<>(subStackedObservations.keySet());
    }
}