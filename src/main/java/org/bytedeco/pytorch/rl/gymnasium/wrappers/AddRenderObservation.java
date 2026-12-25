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
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Includes the rendered observations in the environment's observations.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class AddRenderObservation} (previously called
 * {@code PixelObservationWrapper}):</p>
 *
 * <pre>{@code
 * class AddRenderObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, render_only=True, render_key="pixels", obs_key="state"):
 *         if env.render_mode is None or env.render_mode == "human":
 *             raise ValueError(...)
 *         env.reset()
 *         pixels = env.render()
 *         pixel_space = spaces.Box(low=0, high=255, shape=pixels.shape, dtype=np.uint8)
 *         if render_only:
 *             obs_space = pixel_space
 *             TransformObservation.__init__(self, env=env, func=lambda _: self.render(), observation_space=obs_space)
 *         elif isinstance(env.observation_space, spaces.Dict):
 *             if render_key in env.observation_space.spaces.keys():
 *                 raise ValueError(...)
 *             obs_space = spaces.Dict({render_key: pixel_space, **env.observation_space.spaces})
 *             TransformObservation.__init__(self, env=env,
 *                                          func=lambda obs: {render_key: self.render(), **obs},
 *                                          observation_space=obs_space)
 *         else:
 *             if render_key == obs_key:
 *                 raise ValueError(...)
 *             obs_space = spaces.Dict({obs_key: env.observation_space, render_key: pixel_space})
 *             TransformObservation.__init__(self, env=env,
 *                                          func=lambda obs: {obs_key: obs, render_key: self.render()},
 *                                          observation_space=obs_space)
 * }</pre>
 *
 * @param <ActType> the action type
 */
public class AddRenderObservation<ActType> extends TransformObservation<Object, ActType, Object> {

    /** Whether the original observation is discarded. */
    private final boolean renderOnly;

    /** The key under which the rendered pixels are stored. */
    private final String renderKey;

    /** The key under which the original observation is stored. */
    private final String obsKey;

    /** The pixel space, derived from the first rendered frame. */
    private final Box pixelSpace;

    /**
     * Create an add render observation wrapper.
     *
     * @param env the environment to wrap; its render mode must not be
     *            {@code null} or {@code "human"}
     * @param renderOnly if {@code true}, the original observation is discarded
     * @param renderKey the key under which the rendered pixels are stored
     * @param obsKey the key under which the original observation is stored
     * @throws IllegalArgumentException if the render mode is unsupported or the
     *                                  keys conflict
     */
    @SuppressWarnings("unchecked")
    public AddRenderObservation(Env<?, ActType> env, boolean renderOnly, String renderKey, String obsKey) {
        super((Env<Object, ActType>) env, o -> null, (Space<Object>) null);
        String renderMode = env.getRenderMode();
        if (renderMode == null || "human".equals(renderMode)) {
            throw new IllegalArgumentException(
                    "AddRenderObservation requires render_mode to be not None and not 'human', got " + renderMode);
        }
        this.renderOnly = renderOnly;
        this.renderKey = renderKey;
        this.obsKey = obsKey;

        // Upstream resets the environment once to obtain the frame shape.
        env.reset(-1, null);
        float[] pixels = toFloatArray(env.render());
        if (pixels == null) {
            throw new IllegalArgumentException(
                    "AddRenderObservation expects env.render() to return an array, got null");
        }
        long[] shape = inferShape(pixels, renderMode, env);
        this.pixelSpace = new Box(0f, 255f, shape, "uint8");

        Space<?> obsSpace = env.getObservationSpace();
        Space<?> newSpace;
        if (renderOnly) {
            newSpace = pixelSpace;
        } else if (obsSpace instanceof Dict) {
            Map<String, Space<?>> spaces = ((Dict<?>) obsSpace).getSpaces();
            if (spaces.containsKey(renderKey)) {
                throw new IllegalArgumentException("AddRenderObservation render_key '" + renderKey
                        + "' already exists in the observation space");
            }
            Map<String, Space<?>> merged = new LinkedHashMap<>();
            merged.put(renderKey, pixelSpace);
            merged.putAll(spaces);
            newSpace = new Dict<Object>(merged);
        } else {
            if (renderKey.equals(obsKey)) {
                throw new IllegalArgumentException("AddRenderObservation render_key and obs_key must be different, got "
                        + renderKey + " for both");
            }
            Map<String, Space<?>> merged = new LinkedHashMap<>();
            merged.put(obsKey, obsSpace);
            merged.put(renderKey, pixelSpace);
            newSpace = new Dict<Object>(merged);
        }
        setObservationSpace((Space<Object>) newSpace);
    }

    /**
     * Create an add render observation wrapper with the default keys.
     *
     * @param env the environment to wrap
     */
    public AddRenderObservation(Env<?, ActType> env) {
        this(env, true, "pixels", "state");
    }

    @Override
    public Object observation(Object observation) {
        float[] pixels = toFloatArray(env.render());
        if (renderOnly) {
            return pixels;
        }
        Map<String, Object> out = new LinkedHashMap<>();
        if (env.getObservationSpace() instanceof Dict) {
            out.put(renderKey, pixels);
            if (observation instanceof Map) {
                @SuppressWarnings("unchecked")
                Map<String, Object> map = (Map<String, Object>) observation;
                out.putAll(map);
            }
        } else {
            out.put(obsKey, observation);
            out.put(renderKey, pixels);
        }
        return out;
    }

    /**
     * Whether the original observation is discarded.
     *
     * @return {@code true} in render-only mode
     */
    public boolean isRenderOnly() {
        return renderOnly;
    }

    /**
     * The key under which the rendered pixels are stored.
     *
     * @return the render key
     */
    public String getRenderKey() {
        return renderKey;
    }

    /**
     * The key under which the original observation is stored.
     *
     * @return the observation key
     */
    public String getObsKey() {
        return obsKey;
    }

    /**
     * Coerce a rendered frame into a float array.
     *
     * @param frame the rendered frame
     * @return the pixel array, or {@code null}
     */
    private static float[] toFloatArray(Object frame) {
        if (frame instanceof float[]) {
            return (float[]) frame;
        }
        if (frame instanceof int[]) {
            int[] i = (int[]) frame;
            float[] out = new float[i.length];
            for (int k = 0; k < i.length; k++) {
                out[k] = i[k];
            }
            return out;
        }
        if (frame instanceof byte[]) {
            byte[] b = (byte[]) frame;
            float[] out = new float[b.length];
            for (int k = 0; k < b.length; k++) {
                out[k] = b[k] & 0xFF;
            }
            return out;
        }
        return null;
    }

    /**
     * Infer the shape of a rendered frame.
     *
     * <p>★ Python parity ★ — upstream reads the shape off the rendered
     * array, i.e. {@code (height, width, 3)}.  The Java port flattens the
     * frame, so the authoritative size comes from
     * {@link Env#getRenderFrameSize()}.</p>
     *
     * @param pixels the pixel array
     * @param renderMode the render mode
     * @param env the environment that produced the frame (may be null)
     * @return the inferred shape
     */
    private static long[] inferShape(float[] pixels, String renderMode, Env<?, ?> env) {
        int size = pixels.length;
        if (size % 3 != 0) {
            return new long[]{size};
        }
        int[] dims = org.bytedeco.pytorch.rl.gymnasium.render.FrameShape.resolve(
                env, env == null ? null : env.getMetadata(), new byte[size]);
        return new long[]{dims[0], dims[1], 3};
    }
}
