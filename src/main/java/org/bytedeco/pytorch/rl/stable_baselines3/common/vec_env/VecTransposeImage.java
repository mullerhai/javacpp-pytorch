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
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Re-orders image observations from channels-last (HxWxC) to channels-first (CxHxW) so they
 * can be fed directly into a PyTorch {@code Conv2d}.
 *
 * <p>Mirrors Python's {@code stable_baselines3.common.vec_env.vec_transpose.VecTransposeImage}.
 * Supports both {@code Box} and {@code Dict} observation spaces; for Dict spaces, only the
 * image-like entries are transposed.</p>
 */
public class VecTransposeImage extends VecEnvWrapper {

    /** When {@code true}, this wrapper is a no-op (still passes through). */
    private final boolean skip;

    /** Keys of Dict observation space that hold image subspaces. */
    private List<String> imageSpaceKeys = new ArrayList<>();

    /** The (possibly transposed) observation space used by downstream policies. */
    private final Space<?> transposedObsSpace;

    public VecTransposeImage(VecEnv env) {
        this(env, false);
    }

    public VecTransposeImage(VecEnv env, boolean skip) {
        super(env);
        this.skip = skip;
        if (!skip) {
            Space<?> obsSpace = env.getObservationSpace();
            if (obsSpace instanceof Dict) {
                Dict dict = (Dict) obsSpace;
                Map<String, Space<?>> newSpaces = new HashMap<>();
                for (String key : dict.getKeys()) {
                    Space<?> sub = dict.getSpace(key);
                    if (isImageSpace(sub)) {
                        imageSpaceKeys.add(key);
                        newSpaces.put(key, transposeSpace((Box) sub, key));
                    } else {
                        newSpaces.put(key, sub);
                    }
                }
                this.transposedObsSpace = new Dict(newSpaces);
            } else if (isImageSpace(obsSpace)) {
                this.transposedObsSpace = transposeSpace((Box) obsSpace, "");
            } else {
                this.transposedObsSpace = obsSpace;
            }
        } else {
            this.transposedObsSpace = env.getObservationSpace();
        }
    }

    @Override
    public Space<?> getObservationSpace() {
        return transposedObsSpace != null ? transposedObsSpace : venv.getObservationSpace();
    }

    /**
     * Transpose a single Box space from HWC to CHW. Mirrors Python's
     * {@code VecTransposeImage.transpose_space}.
     */
    public static Box transposeSpace(Box space, String key) {
        long[] shape = space.getShape();
        if (shape.length != 3) {
            throw new IllegalArgumentException(
                "The observation space must be an image (got " + shape.length + " dims)");
        }
        long height = shape[0];
        long width = shape[1];
        long channels = shape[2];
        long[] newShape = new long[]{channels, height, width};
        return new Box(new float[]{0f}, new float[]{255f}, newShape);
    }

    /**
     * Static helper for transposing a single image tensor.
     * Shape 3 -> HWC to CHW; shape 4 -> NHWC to NCHW.
     */
    public static Tensor transposeImage(Tensor image) {
        if (image == null) return null;
        try {
            long ndim = image.ndimension();
            if (ndim == 3) return image.permute(new long[]{2, 0, 1});
            if (ndim == 4) return image.permute(new long[]{0, 3, 1, 2});
        } catch (Throwable t) {
            // ignore
        }
        return image;
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        return transposeObservations(obs);
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] raw = (StepResult<Tensor>[]) venv.step(actions);

        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] out = new StepResult[raw.length];

        for (int i = 0; i < raw.length; i++) {
            StepResult<Tensor> r = raw[i];
            Map<String, Object> info = r.info();
            if (info != null && info.containsKey("terminal_observation")) {
                Object term = info.get("terminal_observation");
                if (term instanceof Tensor) {
                    Tensor t = (Tensor) term;
                    Map<String, Object> newInfo = new HashMap<>(info);
                    newInfo.put("terminal_observation", transposeSingle(t));
                    out[i] = new StepResult<>(transposeSingle(r.observation()),
                        r.reward(), r.terminated(), r.truncated(), newInfo);
                } else {
                    out[i] = new StepResult<>(transposeSingle(r.observation()),
                        r.reward(), r.terminated(), r.truncated(), info);
                }
            } else {
                out[i] = new StepResult<>(transposeSingle(r.observation()),
                    r.reward(), r.terminated(), r.truncated(), info);
            }
        }
        return out;
    }

    /**
     * Transpose a per-env observation according to the wrapper's {@link #skip} /
     * {@link #imageSpaceKeys} configuration.
     */
    public Tensor[] transposeObservations(Tensor[] observations) {
        if (observations == null) return null;
        Tensor[] out = new Tensor[observations.length];
        for (int i = 0; i < observations.length; i++) {
            out[i] = transposeSingle(observations[i]);
        }
        return out;
    }

    /**
     * Transpose one observation (Box) tensor. When {@link #skip} is true, returns the input
     * unchanged.
     */
    public Tensor transposeSingle(Tensor obs) {
        if (skip || obs == null) return obs;
        return transposeImage(obs);
    }

    /**
     * Heuristic check for image-shaped Box space (3 dims, channels = 1/3/4).
     */
    private static boolean isImageSpace(Space<?> space) {
        if (!(space instanceof Box)) return false;
        long[] shape = ((Box) space).getShape();
        if (shape.length != 3) return false;
        long channels = shape[2];
        return channels == 1 || channels == 3 || channels == 4;
    }

    public boolean isSkip() { return skip; }
    public List<String> getImageSpaceKeys() { return new ArrayList<>(imageSpaceKeys); }
}