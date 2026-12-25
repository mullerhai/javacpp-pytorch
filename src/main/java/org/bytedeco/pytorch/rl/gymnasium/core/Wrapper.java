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
package org.bytedeco.pytorch.rl.gymnasium.core;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.utils.RecordConstructorArgs;

/**
 * Base class for environment wrappers.
 *
 * <p>
 * Wrappers allow you to modify the behavior of an environment without changing
 * its underlying implementation. They are a composable way to add functionality
 * like observation normalization, action clipping, reward shaping, etc.
 *
 * <h2>Wrapper Types</h2>
 *
 * There are four main types of wrappers, each modifying a different aspect:
 *
 * <ul>
 *   <li>{@link ObservationWrapper} - Transform observations</li>
 *   <li>{@link ActionWrapper} - Transform actions before sending to env</li>
 *   <li>{@link RewardWrapper} - Transform rewards</li>
 *   <li>{@link Wrapper} - General purpose wrapper</li>
 * </ul>
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/core.py} {@code class Wrapper}.  Two
 * behaviours of the upstream class were missing in the previous Java port
 * and are restored here:</p>
 *
 * <ul>
 *   <li><b>Overridable spaces.</b>  Python's {@code action_space} and
 *       {@code observation_space} are <i>properties</i> backed by
 *       {@code _action_space} / {@code _observation_space}: a wrapper that
 *       overrides the space (e.g. {@code RescaleAction}, {@code FrameStack})
 *       changes the space seen from the outside.  The previous Java port
 *       delegated unconditionally to the inner environment, so such wrappers
 *       silently had no effect on the advertised spaces.</li>
 *   <li><b>Wrapper attributes.</b>  Python implements
 *       {@code has_wrapper_attr} / {@code get_wrapper_attr} /
 *       {@code set_wrapper_attr} so that an attribute can be located on the
 *       first wrapper in the chain that defines it.  The Java port now
 *       provides the same protocol, including the {@code force} semantics of
 *       {@code set_wrapper_attr}.</li>
 * </ul>
 *
 * <h2>Usage Example</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * env = new ClipActionWrapper(env);
 * env = new TimeLimitWrapper(env, 100);
 * env = new RecordEpisodeStatisticsWrapper(env);
 *
 * try {
 *     ObsResult<float[]> result = env.reset(42, null);
 *     // ...
 * } finally {
 *     env.close();
 * }
 * }</pre>
 *
 * @param <ObsType> The observation type
 * @param <ActType> The action type
 */
public class Wrapper<ObsType, ActType> extends RecordConstructorArgs implements Env<ObsType, ActType> {

    /** The wrapped environment. */
    protected final Env<ObsType, ActType> env;

    /** The overridden observation space, or {@code null} to use the inner one. */
    protected Space<ObsType> observationSpaceOverride;

    /** The overridden action space, or {@code null} to use the inner one. */
    protected Space<ActType> actionSpaceOverride;

    /** The overridden metadata, or {@code null} to use the inner one. */
    protected Map<String, Object> metadataOverride;

    /**
     * Arbitrary wrapper-local attributes created by
     * {@code setWrapperAttr(name, value, force = true)}.
     *
     * <p>★ Python parity ★ — Python's
     * {@code Wrapper.set_wrapper_attr} creates the attribute on the wrapper
     * when it does not exist anywhere in the chain, so the Java port needs a
     * place to store it.</p>
     */
    protected final Map<String, Object> localAttributes = new LinkedHashMap<>();

    /**
     * Create a new wrapper.
     *
     * @param env The environment to wrap
     */
    public Wrapper(Env<ObsType, ActType> env) {
        this.env = Objects.requireNonNull(env, "env cannot be null");
    }

    /**
     * Get the wrapped environment.
     *
     * @return The inner environment
     */
    public Env<ObsType, ActType> getEnv() {
        return env;
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        return env.step(action);
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        return env.reset(seed, options);
    }

    @Override
    public Object render() {
        return env.render();
    }

    @Override
    public int[] getRenderFrameSize() {
        return env.getRenderFrameSize();
    }

    @Override
    public void close() {
        env.close();
    }

    /**
     * Get the observation space.
     *
     * <p>★ Python parity ★ — returns the wrapper's own space when it has
     * been overridden, otherwise the inner environment's space.</p>
     *
     * @return the effective observation space
     */
    @Override
    public Space<ObsType> getObservationSpace() {
        return observationSpaceOverride != null ? observationSpaceOverride : env.getObservationSpace();
    }

    /**
     * Override the observation space.
     *
     * <p>★ Python parity ★ — Python's {@code observation_space} setter.  A
     * wrapper that transforms observations (for example
     * {@code RescaleObservation}) must call this so that the advertised
     * space matches the values it actually returns.</p>
     *
     * @param space the new observation space (may be {@code null} to fall
     *              back to the inner environment's space)
     */
    public void setObservationSpace(Space<ObsType> space) {
        this.observationSpaceOverride = space;
    }

    /**
     * Get the action space.
     *
     * <p>★ Python parity ★ — returns the wrapper's own space when it has
     * been overridden, otherwise the inner environment's space.</p>
     *
     * @return the effective action space
     */
    @Override
    public Space<ActType> getActionSpace() {
        return actionSpaceOverride != null ? actionSpaceOverride : env.getActionSpace();
    }

    /**
     * Override the action space.
     *
     * <p>★ Python parity ★ — Python's {@code action_space} setter.</p>
     *
     * @param space the new action space (may be {@code null} to fall back
     *              to the inner environment's space)
     */
    public void setActionSpace(Space<ActType> space) {
        this.actionSpaceOverride = space;
    }

    /**
     * Get the metadata.
     *
     * <p>★ Python parity ★ — returns the wrapper's own metadata when it has
     * been overridden, otherwise the inner environment's metadata.</p>
     *
     * @return the effective metadata
     */
    @Override
    public Map<String, Object> getMetadata() {
        return metadataOverride != null ? metadataOverride : env.getMetadata();
    }

    /**
     * Override the metadata.
     *
     * @param metadata the new metadata (may be {@code null} to fall back to
     *                 the inner environment's metadata)
     */
    public void setMetadata(Map<String, Object> metadata) {
        this.metadataOverride = metadata;
    }

    @Override
    public String getRenderMode() {
        return env.getRenderMode();
    }

    @Override
    public EnvSpec<?, ?> getSpec() {
        return env.getSpec();
    }

    @Override
    public Env<?, ?> unwrapped() {
        return env.unwrapped();
    }

    @Override
    public int getNumEnvs() {
        return env.getNumEnvs();
    }

    @Override
    public long getElapsedSteps() {
        return env.getElapsedSteps();
    }

    /**
     * Get the environment's random number generator.
     *
     * <p>★ Python parity ★ — Python's {@code Wrapper.np_random} property
     * delegates to the inner environment, so that the whole wrapper chain
     * shares one stream.</p>
     *
     * @return the inner environment's generator
     */
    @Override
    public NPRandomGen.Generator getNpRandom() {
        return env.getNpRandom();
    }

    /**
     * Get the seed of the environment's random number generator.
     *
     * @return the inner environment's seed, or -1 if unknown
     */
    @Override
    public long getNpRandomSeed() {
        return env.getNpRandomSeed();
    }

    /**
     * Set the environment's random number generator.
     *
     * @param generator the new generator
     */
    @Override
    public void setNpRandom(NPRandomGen.Generator generator) {
        env.setNpRandom(generator);
    }

    /**
     * Whether the given attribute exists on this wrapper or the environment
     * below it.
     *
     * <p>★ Python parity ★ — direct port of {@code Wrapper.has_wrapper_attr}.</p>
     *
     * @param name the attribute name
     * @return {@code true} if the attribute exists
     */
    @Override
    public boolean hasWrapperAttr(String name) {
        if (getWrapperAttr(name) != null) {
            return true;
        }
        return env.hasWrapperAttr(name);
    }

    /**
     * Get an attribute from this wrapper, falling back to the environments
     * below it.
     *
     * <p>★ Python parity ★ — direct port of {@code Wrapper.get_wrapper_attr}.</p>
     *
     * @param name the attribute name
     * @return the attribute value, or {@code null} if it is not present
     */
    @Override
    public Object getWrapperAttr(String name) {
        Object value = localWrapperAttr(name);
        if (value != null) {
            return value;
        }
        return env.getWrapperAttr(name);
    }

    /**
     * Set an attribute on this wrapper or on the environment below it.
     *
     * <p>★ Python parity ★ — direct port of {@code Wrapper.set_wrapper_attr}.
     * The attribute is set on the first wrapper in the chain that already
     * defines it; if none does and {@code force} is {@code true}, it is
     * created on this wrapper.</p>
     *
     * @param name the attribute name
     * @param value the new value
     * @param force whether to create the attribute on this wrapper when no
     *              wrapper below defines it
     * @return {@code true} if the attribute was set
     */
    public boolean setWrapperAttr(String name, Object value, boolean force) {
        if (localWrapperAttr(name) != null) {
            setLocalWrapperAttr(name, value);
            return true;
        }
        if (env.setWrapperAttr(name, value, false)) {
            return true;
        }
        if (force) {
            setLocalWrapperAttr(name, value);
            return true;
        }
        return false;
    }

    /**
     * Set an attribute on this wrapper or on the environment below it.
     *
     * @param name the attribute name
     * @param value the new value
     * @return {@code true} if the attribute was set
     */
    @Override
    public boolean setWrapperAttr(String name, Object value) {
        return setWrapperAttr(name, value, true);
    }

    /**
     * The wrapper-local attributes maintained by this class.
     *
     * <p>Subclasses that expose additional state override this method to
     * make it visible through the wrapper-attribute protocol.</p>
     *
     * @param name the attribute name
     * @return the value, or {@code null} if not present
     */
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "observation_space":
                return observationSpaceOverride;
            case "action_space":
                return actionSpaceOverride;
            case "metadata":
                return metadataOverride;
            default:
                return localAttributes.get(name);
        }
    }

    /**
     * Set a wrapper-local attribute.
     *
     * @param name the attribute name
     * @param value the new value
     */
    protected void setLocalWrapperAttr(String name, Object value) {
        switch (name) {
            case "observation_space":
                observationSpaceOverride = castSpace(value);
                break;
            case "action_space":
                actionSpaceOverride = castSpace(value);
                break;
            case "metadata":
                if (value instanceof Map) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> m = (Map<String, Object>) value;
                    metadataOverride = m;
                }
                break;
            default:
                // ★ Python parity — Python's `set_wrapper_attr` creates the
                // attribute on the wrapper when it does not exist yet, so an
                // arbitrary name must be stored rather than dropped.
                localAttributes.put(name, value);
                break;
        }
    }

    @SuppressWarnings("unchecked")
    private static <T> Space<T> castSpace(Object value) {
        return value instanceof Space ? (Space<T>) value : null;
    }

    @Override
    public String toString() {
        return "<" + this.getClass().getSimpleName() + env + ">";
    }

    /**
     * Get the class name of this wrapper.
     *
     * <p>★ Python parity ★ — direct port of {@code Wrapper.class_name}:</p>
     *
     * <pre>{@code
     * @classmethod
     * def class_name(cls) -> str:
     *     """Returns the class name of the wrapper."""
     *     return cls.__name__
     * }</pre>
     *
     * @return the simple class name of this wrapper
     */
    public String className() {
        return getClass().getSimpleName();
    }

    /**
     * Generate a {@link WrapperSpec} for this wrapper.
     *
     * <p>★ Python parity ★ — direct port of {@code Wrapper.wrapper_spec}:</p>
     *
     * <pre>{@code
     * @classmethod
     * def wrapper_spec(cls, **kwargs: Any) -> WrapperSpec:
     *     return WrapperSpec(
     *         name=cls.class_name(),
     *         entry_point=f"{cls.__module__}:{cls.__name__}",
     *         kwargs=kwargs,
     *     )
     * }</pre>
     *
     * @param kwargs the keyword arguments to record in the spec
     * @return the wrapper specification
     */
    public WrapperSpec wrapperSpec(Map<String, Object> kwargs) {
        return new WrapperSpec(className(), getClass().getName(), kwargs);
    }

    /**
     * Generate a {@link WrapperSpec} for this wrapper with the constructor
     * arguments recorded by {@link RecordConstructorArgs}.
     *
     * <p>★ Python parity ★ — upstream's {@code wrapper_spec(**kwargs)} is
     * normally called with the recorded constructor arguments so that
     * {@code gym.make(spec)} can rebuild the wrapper.</p>
     *
     * @return the wrapper specification
     */
    public WrapperSpec wrapperSpec() {
        return wrapperSpec(getSavedKwargs());
    }
}
