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
package org.bytedeco.pytorch.rl.gymnasium.vector;

/**
 * Wraps a vectorized environment to allow a modular transformation of the
 * actions.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/vector_env.py}
 * {@code class VectorActionWrapper}:</p>
 *
 * <pre>{@code
 * class VectorActionWrapper(
 *     VectorWrapper[ObsType, WrapperActType, ObsType, ActType, ArrayType]
 * ):
 *     def __init__(self, env):
 *         super().__init__(env)
 *
 *     def step(self, actions):
 *         return self.env.step(self.actions(actions))
 *
 *     def actions(self, actions):
 *         raise NotImplementedError
 * }</pre>
 *
 * <p>★ Note ★ — this is the vector-environment counterpart of
 * {@code gymnasium.ActionWrapper}.  The action transformation is applied to
 * the <b>whole batch</b> at once, not per sub-environment.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type of the wrapped environment
 * @param <WrapperActType> the action type exposed by this wrapper
 */
public class VectorActionWrapper<ObsType, ActType, WrapperActType>
        extends VectorWrapper<ObsType, ActType, ObsType, WrapperActType> {

    /**
     * Create a vector action wrapper.
     *
     * @param env the vector environment to wrap
     */
    public VectorActionWrapper(VectorEnv<ObsType, ActType> env) {
        super(env);
    }

    @Override
    @SuppressWarnings("unchecked")
    public VectorStepResult<ObsType> step(WrapperActType[] actions) {
        VectorStepResult<ObsType> result = env.step((ActType[]) actions(actions));
        return result;
    }

    /**
     * Transform the actions before sending them to the environment.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code VectorActionWrapper.actions}.</p>
     *
     * @param actions the batched actions to transform
     * @return the transformed actions
     */
    public Object actions(Object actions) {
        throw new UnsupportedOperationException(
                getClass().getSimpleName() + " must override actions(...)");
    }
}
