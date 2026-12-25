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
package org.bytedeco.pytorch.rl.gymnasium.render;

/**
 * Pygame renderer for {@code MountainCarContinuous-v0}.
 *
 * <h2>★ Why this is a thin subclass of {@link MountainCarRenderer} ★</h2>
 *
 * <p>Python's two mountain-car renderers draw <b>exactly the same picture</b>:
 * the {@code continuous_mountain_car.py} {@code render()} body is a verbatim
 * copy of the discrete one, down to the {@code cos(3 * pos)} rotation, the
 * goal flag and the final vertical flip.  The only difference between the two
 * environments is the action space, which does not appear in the image.</p>
 *
 * <p>★ The one real difference ★ — the goal flag sits at
 * {@code goal_position = 0.45} in {@code continuous_mountain_car.py},
 * whereas the discrete environment uses {@code 0.5}.  The flag is therefore
 * drawn a few pixels further to the left here.</p>
 *
 * <p>Therefore this class reuses the discrete renderer verbatim instead of
 * duplicating ~100 lines of drawing code, and overrides only the goal
 * position.</p>
 *
 * <p>Both this renderer and {@link MountainCarRenderer} must be kept in sync
 * with Python's {@code mountain_car.py} / {@code continuous_mountain_car.py};
 * a change to one has to be mirrored in the other.</p>
 */
public class ContinuousMountainCarRenderer extends MountainCarRenderer {

    /**
     * Python's {@code continuous_mountain_car.py}:
     * {@code self.goal_position = 0.45}.
     */
    private static final double CONTINUOUS_GOAL_POSITION = 0.45;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public ContinuousMountainCarRenderer(String renderMode) {
        super(renderMode);
    }

    @Override
    protected double getGoalPosition() {
        return CONTINUOUS_GOAL_POSITION;
    }
}
