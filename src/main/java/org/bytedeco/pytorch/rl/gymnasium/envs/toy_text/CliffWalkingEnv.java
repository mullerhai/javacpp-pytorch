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
package org.bytedeco.pytorch.rl.gymnasium.envs.toy_text;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvContext;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Cliff Walking environment — cross a grid world from start to goal while avoiding a cliff.
 *
 * <p>
 * ★ V5 (Python parity): a 1:1 port of
 * {@code gymnasium/envs/toy_text/cliffwalking.py} (Gymnasium 1.4.0).
 * </p>
 *
 * <p>The previous Java port differed from Python in two decisive ways:</p>
 * <ol>
 *   <li>the slippery branch was selected with {@code java.util.Random} instead
 *       of NumPy's PCG64;</li>
 *   <li>Python selects the branch with
 *       {@code categorical_sample([t[0] for t in transitions], np_random)} —
 *       a single <b>double</b> draw compared against the cumulative
 *       probabilities — whereas the Java port drew an <b>int</b>.  The two
 *       consume the RNG stream differently, so every step after the first
 *       diverged.</li>
 * </ol>
 *
 * <h2>Observation Space</h2>
 * Type: Discrete(48) — the flattened {@code row * 12 + col} index.
 *
 * <h2>Action Space</h2>
 * Type: Discrete(4) — 0 up, 1 right, 2 down, 3 left.
 *
 * <h2>Rewards</h2>
 * <ul>
 *   <li>Normal step: −1</li>
 *   <li>Cliff step: −100 (the player is returned to the start)</li>
 *   <li>Goal reached: −1 (and the episode terminates)</li>
 * </ul>
 *
 * @see <a href="https://gymnasium.farama.org/environments/toy_text/cliff_walking/">Gymnasium CliffWalking</a>
 */
public class CliffWalkingEnv implements Env<Integer, Integer> {
    /**
     * Get the string representation of this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__str__}:</p>
     *
     * <pre>{@code
     * def __str__(self) -> str:
     *     if self.spec is None:
     *         return f"<{type(self).__name__} instance>"
     *     else:
     *         return f"<{type(self).__name__}<{self.spec.id}>>"
     * }</pre>
     *
     * <p>★ Java note ★ — Java forbids an interface from providing a default
     * {@code toString()}, so the shared implementation lives in
     * {@link Env#envToString()} and this method delegates to it.</p>
     *
     * @return a string identifying the environment
     */
    @Override
    public String toString() {
        return envToString();
    }


    /** Move up. */
    public static final int UP = 0;
    /** Move right. */
    public static final int RIGHT = 1;
    /** Move down. */
    public static final int DOWN = 2;
    /** Move left. */
    public static final int LEFT = 3;

    /**
     * Python's {@code POSITION_MAPPING}: {@code {UP: [-1,0], RIGHT: [0,1],
     * DOWN: [1,0], LEFT: [0,-1]}}.
     */
    private static final int[] ROW_DELTAS = {-1, 0, 1, 0};
    private static final int[] COL_DELTAS = {0, 1, 0, -1};

    /** Number of rows. */
    public final int numRows;
    /** Number of columns. */
    public final int numCols;
    /** Number of states. */
    public final int numStates;
    /** Number of actions. */
    public final int numActions;
    /** The start state index (3, 0). */
    public final int startState;
    /** The goal state index (3, 11). */
    public final int goalState;

    /** Cliff positions (row 3, columns 1–10). */
    private final boolean[][] cliff;

    /** Whether the environment is slippery. */
    private final boolean isSlippery;

    private final Discrete observationSpace;
    private final Discrete actionSpace;
    private final String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.CliffWalkingRenderer renderer;
    private final EnvContext ctx;

    /** One transition: {@code {probability, nextState, reward, terminated}}. */
    private static final class Transition {
        final double probability;
        final int nextState;
        final int reward;
        final boolean terminated;

        Transition(double probability, int nextState, int reward, boolean terminated) {
            this.probability = probability;
            this.nextState = nextState;
            this.reward = reward;
            this.terminated = terminated;
        }
    }

    private final Transition[][][] transitions;

    /** The initial-state distribution (one-hot on the start state). */
    private final double[] initialStateDistrib;

    private int currentState;
    private int lastAction;

    /**
     * Create a CliffWalking environment.
     *
     * @param renderMode render mode ({@code "human"}, {@code "rgb_array"},
     *                   {@code "ansi"} or null)
     * @param isSlippery whether the environment is slippery
     */
    public CliffWalkingEnv(String renderMode, boolean isSlippery) {
        this.numRows = 4;
        this.numCols = 12;
        this.numStates = numRows * numCols;
        this.numActions = 4;
        this.isSlippery = isSlippery;
        this.renderMode = renderMode;

        this.startState = 3 * numCols;
        this.goalState = 3 * numCols + 11;

        // Python: `self._cliff[3, 1:-1] = True`
        this.cliff = new boolean[numRows][numCols];
        for (int col = 1; col < numCols - 1; col++) {
            cliff[3][col] = true;
        }

        this.observationSpace = new Discrete(numStates);
        this.actionSpace = new Discrete(numActions);
        this.ctx = new EnvContext();

        // Python: `self.initial_state_distrib = np.zeros(self.nS)`
        //          `self.initial_state_distrib[self.start_state_index] = 1.0`
        this.initialStateDistrib = new double[numStates];
        initialStateDistrib[startState] = 1.0;

        // ── transition table ─────────────────────────────────────────────
        this.transitions = new Transition[numStates][numActions][];
        for (int s = 0; s < numStates; s++) {
            int row = s / numCols;
            int col = s % numCols;
            for (int move = 0; move < numActions; move++) {
                List<Transition> outcomes = new ArrayList<>();
                int[] deltas;
                if (!isSlippery) {
                    deltas = new int[]{move};
                } else {
                    // Python: `[(move - 1) % 4, move, (move + 1) % 4]`
                    deltas = new int[]{(move + 3) % 4, move, (move + 1) % 4};
                }
                double p = 1.0 / deltas.length;
                for (int d : deltas) {
                    int newRow = row + ROW_DELTAS[d];
                    int newCol = col + COL_DELTAS[d];
                    // Python: `_limit_coordinates` clamps both axes.
                    newRow = Math.max(0, Math.min(newRow, numRows - 1));
                    newCol = Math.max(0, Math.min(newCol, numCols - 1));
                    if (cliff[newRow][newCol]) {
                        // Python: `(1 / len(deltas), self.start_state_index, -100, False)`
                        outcomes.add(new Transition(p, startState, -100, false));
                    } else {
                        int newState = newRow * numCols + newCol;
                        boolean terminated = (newRow == numRows - 1 && newCol == numCols - 1);
                        outcomes.add(new Transition(p, newState, -1, terminated));
                    }
                }
                transitions[s][move] = outcomes.toArray(new Transition[0]);
            }
        }

        this.currentState = startState;
        this.lastAction = -1;
    }

    /** Create a CliffWalking environment with default settings. */
    public CliffWalkingEnv() {
        this(null, false);
    }

    @Override
    public StepResult<Integer> step(Integer action) {
        if (action == null) {
            throw new IllegalArgumentException("Action cannot be null");
        }
        if (action < 0 || action >= numActions) {
            throw new IllegalArgumentException("Invalid action: " + action);
        }

        Transition[] options = transitions[currentState][action];

        // Python: `i = categorical_sample([t[0] for t in transitions], self.np_random)`
        double[] probs = new double[options.length];
        for (int i = 0; i < options.length; i++) probs[i] = options[i].probability;
        int idx = ctx.categoricalSample(probs);

        Transition t = options[idx];
        currentState = t.nextState;
        lastAction = action;

        return new StepResult<>(currentState, t.reward, t.terminated, false,
                Map.of("prob", t.probability));
    }

    @Override
    public ObsResult<Integer> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // Python: `self.s = categorical_sample(self.initial_state_distrib, self.np_random)`
        currentState = ctx.categoricalSample(initialStateDistrib);
        lastAction = -1;
        ctx.resetSteps();

        return new ObsResult<>(currentState, Map.of("prob", 1.0));
    }

    @Override
    public Object render() {
        if (renderMode == null || renderMode.equals("ansi")) {
            return renderText();
        }

        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            return renderGui(renderMode);
        }

        StringBuilder sb = new StringBuilder();
        int row = currentState / numCols;
        int col = currentState % numCols;

        for (int r = 0; r < numRows; r++) {
            for (int c = 0; c < numCols; c++) {
                if (r == row && c == col) {
                    sb.append(" x ");
                } else if (r == 3 && c == 11) {
                    sb.append(" T ");
                } else if (cliff[r][c]) {
                    sb.append(" C ");
                } else {
                    sb.append(" o ");
                }
            }
            sb.append("\n");
        }
        return sb.toString();
    }

    /**
     * Python's {@code _render_gui(mode)} — render the environment with pygame.
     *
     * <pre>{@code
     * def _render_gui(self, mode):
     *     try:
     *         import pygame
     *     except ImportError as e:
     *         raise DependencyNotInstalled(
     *             'pygame is not installed, run `pip install "gymnasium[toy-text]"`'
     *         ) from e
     *     ...
     * }</pre>
     *
     * @param mode {@code "human"} or {@code "rgb_array"}
     * @return the RGB array for {@code "rgb_array"}, otherwise {@code null}
     */
    public Object renderGui(String mode) {
        if (renderer == null) {
            renderer = new org.bytedeco.pytorch.rl.gymnasium.render.CliffWalkingRenderer(
                    mode, cliff);
        }
        renderer.setState(currentState);
        org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
        if ("rgb_array".equals(mode)) {
            return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
        }
        return null;
    }

    /**
     * Python's {@code _render_text()} — the ANSI text rendering of the grid.
     *
     * @return the text representation of the grid
     */
    public String renderText() {
        StringBuilder sb = new StringBuilder();
        int row = currentState / numCols;
        int col = currentState % numCols;

        for (int r = 0; r < numRows; r++) {
            for (int c = 0; c < numCols; c++) {
                String output;
                if (r == row && c == col) {
                    output = " x ";
                } else if (r == 3 && c == 11) {
                    output = " T ";
                } else if (cliff[r][c]) {
                    output = " C ";
                } else {
                    output = " o ";
                }
                if (c == 0) output = output.stripLeading();
                if (c == numCols - 1) output = output.stripTrailing() + "\n";
                sb.append(output);
            }
        }
        sb.append("\n");
        return sb.toString();
    }

    /**
     * Python's {@code _limit_coordinates(coord)} — clamp a position to the grid.
     *
     * <pre>{@code
     * def _limit_coordinates(self, coord: np.ndarray) -> np.ndarray:
     *     """Prevent the agent from falling out of the grid world."""
     *     coord[0] = min(coord[0], self.shape[0] - 1)
     *     coord[0] = max(coord[0], 0)
     *     coord[1] = min(coord[1], self.shape[1] - 1)
     *     coord[1] = max(coord[1], 0)
     *     return coord
     * }</pre>
     *
     * @param coord the {@code (row, col)} position
     * @return a new clamped {@code (row, col)} position
     */
    public int[] limitCoordinates(int[] coord) {
        int[] out = new int[]{coord[0], coord[1]};
        out[0] = Math.min(out[0], numRows - 1);
        out[0] = Math.max(out[0], 0);
        out[1] = Math.min(out[1], numCols - 1);
        out[1] = Math.max(out[1], 0);
        return out;
    }

    /**
     * Python's {@code _calculate_transition_prob(current, move)} — determine the
     * outcome(s) of an action. The transition probability is always 1.0 when
     * the environment is not slippery, otherwise 1/3 for {@code move} and the
     * two perpendicular moves.
     *
     * @param current the current position as {@code (row, col)}
     * @param move    the action index
     * @return a list of {@code (probability, nextState, reward, terminated)}
     */
    public List<Object[]> calculateTransitionProb(int[] current, int move) {
        int[] deltas;
        if (!isSlippery) {
            deltas = new int[]{move};
        } else {
            // Python: `[(move - 1) % 4, move, (move + 1) % 4]`
            deltas = new int[]{(move + 3) % 4, move, (move + 1) % 4};
        }
        List<Object[]> outcomes = new ArrayList<>();
        double p = 1.0 / deltas.length;
        for (int d : deltas) {
            int[] newPosition = limitCoordinates(new int[]{
                    current[0] + ROW_DELTAS[d],
                    current[1] + COL_DELTAS[d]});
            if (cliff[newPosition[0]][newPosition[1]]) {
                outcomes.add(new Object[]{p, startState, -100, false});
            } else {
                int newState = newPosition[0] * numCols + newPosition[1];
                boolean terminated = (newPosition[0] == numRows - 1 && newPosition[1] == numCols - 1);
                outcomes.add(new Object[]{p, newState, -1, terminated});
            }
        }
        return outcomes;
    }

    @Override
    public void close() {
        // Nothing to clean up
    }

    @Override
    public Space<Integer> getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Space<Integer> getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of(
                "render_modes", List.of("human", "rgb_array", "ansi"),
                "render_fps", 4
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.CliffWalkingRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.CliffWalkingRenderer(
                    renderMode, cliff);
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }

    /** @return the current state as {@code {row, col}} */
    public int[] getCurrentPosition() {
        return new int[]{currentState / numCols, currentState % numCols};
    }

    /** @return the start position */
    public int[] getStartPosition() {
        return new int[]{3, 0};
    }

    /** @return the goal position */
    public int[] getGoalPosition() {
        return new int[]{3, 11};
    }

    /** @return whether slippery mode is enabled */
    public boolean isSlippery() {
        return isSlippery;
    }
}
