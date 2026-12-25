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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Collects rendered frames of an environment such that {@code render} returns a
 * {@code List} of rendered frames.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/rendering.py}
 * {@code class RenderCollection}:</p>
 *
 * <pre>{@code
 * class RenderCollection(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, pop_frames: bool = True, reset_clean: bool = True):
 *         gym.utils.RecordConstructorArgs.__init__(self, pop_frames=pop_frames, reset_clean=reset_clean)
 *         gym.Wrapper.__init__(self, env)
 *
 *         if env.render_mode is None:
 *             raise ValueError("Expected env.render_mode to be not None")
 *         if env.render_mode.endswith("_list"):
 *             raise ValueError(f"Expected env.render_mode to not end with '_list', got '{env.render_mode}'")
 *
 *         self.frame_list: list[RenderFrame] = []
 *         self.pop_frames = pop_frames
 *         self.reset_clean = reset_clean
 *
 *         self.metadata = deepcopy(self.env.metadata)
 *         if f"{self.env.render_mode}_list" not in self.metadata["render_modes"]:
 *             self.metadata["render_modes"].append(f"{self.env.render_mode}_list")
 *
 *     @property
 *     def render_mode(self):
 *         return f"{self.env.render_mode}_list"
 *
 *     def step(self, action):
 *         output = super().step(action)
 *         self.frame_list.append(super().render())
 *         return output
 *
 *     def reset(self, *, seed=None, options=None):
 *         output = super().reset(seed=seed, options=options)
 *         if self.reset_clean:
 *             self.frame_list = []
 *         self.frame_list.append(super().render())
 *         return output
 *
 *     def render(self) -> list[RenderFrame]:
 *         frames = self.frame_list
 *         if self.pop_frames:
 *             self.frame_list = []
 *         return frames
 * }</pre>
 *
 * <p>★ Note ★ — the wrapper's own render mode is
 * {@code "<inner>_list"}, and the metadata gains that mode so that
 * downstream wrappers (and users) can discover it.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class RenderCollection<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The collected frames. */
    private List<Object> frameList = new ArrayList<>();

    /** Whether the collected frames are cleared when {@code render} is called. */
    private final boolean popFrames;

    /** Whether the collected frames are cleared when {@code reset} is called. */
    private final boolean resetClean;

    /**
     * Create a render collection wrapper.
     *
     * @param env the environment to wrap
     * @param popFrames whether to clear the frames after {@code render}
     * @param resetClean whether to clear the frames on {@code reset}
     * @throws IllegalArgumentException if the inner environment has no render
     *                                  mode, or a {@code "_list"} render mode
     */
    public RenderCollection(Env<ObsType, ActType> env, boolean popFrames, boolean resetClean) {
        super(env);
        if (env.getRenderMode() == null) {
            throw new IllegalArgumentException("Expected env.render_mode to be not None");
        }
        if (env.getRenderMode().endsWith("_list")) {
            throw new IllegalArgumentException(
                    "Expected env.render_mode to not end with '_list', got '" + env.getRenderMode() + "'");
        }
        this.popFrames = popFrames;
        this.resetClean = resetClean;

        recordConstructorArgs("pop_frames", popFrames, "reset_clean", resetClean);

        // ★ Python parity — the metadata gains the "<mode>_list" render mode.
        Map<String, Object> metadata = new LinkedHashMap<>(env.getMetadata());
        Object renderModes = metadata.get("render_modes");
        if (renderModes instanceof List) {
            @SuppressWarnings("unchecked")
            List<Object> modes = (List<Object>) renderModes;
            if (!modes.contains(env.getRenderMode() + "_list")) {
                modes.add(env.getRenderMode() + "_list");
            }
        }
        setMetadata(metadata);
    }

    /**
     * Create a render collection wrapper with the upstream defaults.
     *
     * @param env the environment to wrap
     */
    public RenderCollection(Env<ObsType, ActType> env) {
        this(env, true, true);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        frameList.add(env.render());
        return result;
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        if (resetClean) {
            frameList = new ArrayList<>();
        }
        frameList.add(env.render());
        return result;
    }

    @Override
    public Object render() {
        List<Object> frames = frameList;
        if (popFrames) {
            frameList = new ArrayList<>();
        }
        return frames;
    }

    @Override
    public String getRenderMode() {
        return env.getRenderMode() + "_list";
    }

    /**
     * The currently collected frames.
     *
     * @return the frame list
     */
    public List<Object> getFrameList() {
        return frameList;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "frame_list":
                return frameList;
            case "pop_frames":
                return popFrames;
            case "reset_clean":
                return resetClean;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
