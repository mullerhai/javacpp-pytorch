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
 * Frozen Lake environment — cross a frozen lake from start to goal without falling into holes.
 *
 * <p>
 * ★ V5 (Python parity): this is a 1:1 port of
 * {@code gymnasium/envs/toy_text/frozen_lake.py} (Gymnasium 1.4.0).  The
 * previous Java implementation differed from Python in three decisive ways:
 * </p>
 *
 * <ol>
 *   <li>the slippery transition used {@code java.util.Random} instead of
 *       NumPy's PCG64, so the sampled direction never matched;</li>
 *   <li>it <i>clamped</i> the position to the grid, whereas Python's
 *       {@code inc()} clamps only the axis being moved (so a left move at
 *       column 0 stays put, but a left move at row 3 wraps to row 3, not
 *       row 2 — the clamping rules differ per axis);</li>
 *   <li>it picked the slippery branch with a uniform integer draw, whereas
 *       Python uses {@code categorical_sample}, which draws a single
 *       <b>double</b> and compares it against the cumulative probabilities.
 *       The two consume different amounts of the RNG stream, so everything
 *       after the first step diverged.</li>
 * </ol>
 *
 * <h2>Observation Space</h2>
 * Type: Discrete(nS) — the flattened {@code row * ncol + col} index.
 *
 * <h2>Action Space</h2>
 * Type: Discrete(4) — 0 left, 1 down, 2 right, 3 up.
 *
 * <h2>Rewards</h2>
 * The reward schedule is indexed by tile type: goal, hole, frozen.
 * By default {@code (1, 0, 0)}.
 *
 * @see <a href="https://gymnasium.farama.org/environments/toy_text/frozen_lake/">Gymnasium FrozenLake</a>
 */
public class FrozenLakeEnv implements Env<Integer, Integer> {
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


    /** Move left. */
    public static final int LEFT = 0;
    /** Move down. */
    public static final int DOWN = 1;
    /** Move right. */
    public static final int RIGHT = 2;
    /** Move up. */
    public static final int UP = 3;

    /** Tile types. */
    public static final char TILE_START = 'S';
    public static final char TILE_GOAL = 'G';
    public static final char TILE_FROZEN = 'F';
    public static final char TILE_HOLE = 'H';

    /** The predefined 4x4 map. */
    public static final String[] MAP_4X4 = {"SFFF", "FHFH", "FFFH", "HFFG"};
    /** The predefined 8x8 map. */
    public static final String[] MAP_8X8 = {
        "SFFFFFFF",
        "FFFFFFFF",
        "FFFHFFFF",
        "FFFFFHFF",
        "FFFHFFFF",
        "FHHFFFHF",
        "FHFFHFHF",
        "FFFHFFFG"
    };

    // ── grid ───────────────────────────────────────────────────────────────
    private final int numRows;
    private final int numCols;
    private final char[][] desc;
    private final int numStates;
    private final int numActions = 4;

    /** Whether the environment is slippery. */
    private final boolean isSlippery;

    /** The probability of moving in the intended direction (slippery only). */
    private final double successRate;

    /** Reward schedule indexed by [goal, hole, frozen]. */
    private final int[] rewardSchedule;

    // ── transition table ───────────────────────────────────────────────────
    /**
     * One transition: {@code {probability, nextState, reward, terminated}}.
     *
     * <p>Mirrors Python's {@code self.P[state][action]} list of tuples.</p>
     */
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

    /** The initial-state distribution (one-hot on the start tile). */
    private final double[] initialStateDistrib;

    // ── spaces / bookkeeping ──────────────────────────────────────────────
    private final Discrete observationSpace;
    private final Discrete actionSpace;
    private final String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.FrozenLakeRenderer renderer;
    private final EnvContext ctx;

    private int currentState;
    private int lastAction;

    /**
     * Create a FrozenLake environment with a predefined map.
     *
     * @param renderMode render mode
     * @param mapName {@code "4x4"} or {@code "8x8"}
     * @param isSlippery whether the environment is slippery
     */
    public FrozenLakeEnv(String renderMode, String mapName, boolean isSlippery) {
        this(renderMode, mapNameToDesc(mapName), isSlippery, 1.0 / 3.0, new int[]{1, 0, 0});
    }

    /**
     * Create a FrozenLake environment with the slippery flag and an optional
     * map description.
     *
     * <p>★ Python parity ★ — {@code gym.make("FrozenLake-v1",
     * is_slippery=False, desc=[...])} passes both as keyword arguments.  The
     * {@code desc} argument may be a map name ({@code "4x4"} /
     * {@code "8x8"}) or a custom map.</p>
     *
     * @param renderMode render mode
     * @param isSlippery whether the environment is slippery
     * @param desc the map name, a custom map, or {@code null} for the default
     */
    public FrozenLakeEnv(String renderMode, boolean isSlippery, String desc) {
        this(renderMode, resolveDesc(desc, "4x4"), isSlippery, 1.0 / 3.0, new int[]{1, 0, 0});
    }

    /**
     * Create a FrozenLake environment with the slippery flag and a custom map.
     *
     * <p>★ The map may also be given as one of the built-in names
     * ({@code "4x4"} / {@code "8x8"}), which is resolved to its built-in
     * description.</p>
     *
     * @param renderMode render mode
     * @param isSlippery whether the environment is slippery
     * @param desc the custom map, or a built-in map name
     */
    public FrozenLakeEnv(String renderMode, boolean isSlippery, String[] desc) {
        this(renderMode, resolveDescArray(desc), isSlippery, 1.0 / 3.0, new int[]{1, 0, 0});
    }

    /**
     * Create a FrozenLake environment with a custom map.
     *
     * @param renderMode render mode
     * @param desc custom map as an array of strings
     * @param isSlippery whether the environment is slippery
     */
    public FrozenLakeEnv(String renderMode, String[] desc, boolean isSlippery) {
        this(renderMode, desc, isSlippery, 1.0 / 3.0, new int[]{1, 0, 0});
    }

    /**
     * Create a FrozenLake environment with full configuration.
     *
     * @param renderMode render mode
     * @param desc custom map as an array of strings
     * @param isSlippery whether the environment is slippery
     * @param successRate the probability of moving in the intended direction
     * @param rewardSchedule reward for {@code [goal, hole, frozen]}
     */
    public FrozenLakeEnv(String renderMode, String[] desc, boolean isSlippery,
                         double successRate, int[] rewardSchedule) {
        this.renderMode = renderMode;
        this.isSlippery = isSlippery;
        this.successRate = successRate;
        this.rewardSchedule = rewardSchedule.clone();

        this.desc = parseDesc(desc);
        this.numRows = this.desc.length;
        this.numCols = this.desc[0].length;
        this.numStates = numRows * numCols;

        this.observationSpace = new Discrete(numStates);
        this.actionSpace = new Discrete(numActions);
        this.ctx = new EnvContext();

        // ── initial state distribution ───────────────────────────────────
        // Python: `self.initial_state_distrib = np.array(desc == b"S").astype("float64").ravel()`
        //          `self.initial_state_distrib /= self.initial_state_distrib.sum()`
        this.initialStateDistrib = new double[numStates];
        for (int r = 0; r < numRows; r++) {
            for (int c = 0; c < numCols; c++) {
                if (this.desc[r][c] == TILE_START) {
                    initialStateDistrib[r * numCols + c] = 1.0;
                }
            }
        }
        double sum = 0.0;
        for (double v : initialStateDistrib) sum += v;
        if (sum > 0) {
            for (int i = 0; i < numStates; i++) initialStateDistrib[i] /= sum;
        }

        // ── transition table ─────────────────────────────────────────────
        double failRate = (1.0 - successRate) / 2.0;
        this.transitions = new Transition[numStates][numActions][];
        for (int row = 0; row < numRows; row++) {
            for (int col = 0; col < numCols; col++) {
                int s = row * numCols + col;
                char letter = this.desc[row][col];
                for (int a = 0; a < numActions; a++) {
                    List<Transition> li = new ArrayList<>();
                    if (letter == TILE_GOAL || letter == TILE_HOLE) {
                        // Python: `if letter in b"GH": li.append((1.0, s, 0, True))`
                        li.add(new Transition(1.0, s, 0, true));
                    } else if (isSlippery) {
                        // Python: `for b in [(a - 1) % 4, a, (a + 1) % 4]`
                        int[] branches = {(a + 3) % 4, a, (a + 1) % 4};
                        for (int b : branches) {
                            double p = (b == a) ? successRate : failRate;
                            li.add(buildTransition(row, col, b, p));
                        }
                    } else {
                        li.add(buildTransition(row, col, a, 1.0));
                    }
                    transitions[s][a] = li.toArray(new Transition[0]);
                }
            }
        }

        this.currentState = 0;
        this.lastAction = -1;
    }

    /**
     * Python's {@code update_probability_matrix}.
     *
     * @param row the current row
     * @param col the current column
     * @param action the *actual* direction taken
     * @param probability the transition probability
     * @return the transition
     */
    private Transition buildTransition(int row, int col, int action, double probability) {
        int[] next = inc(row, col, action);
        int newState = next[0] * numCols + next[1];
        char newLetter = desc[next[0]][next[1]];
        boolean terminated = newLetter == TILE_GOAL || newLetter == TILE_HOLE;
        int reward;
        if (newLetter == TILE_GOAL) reward = rewardSchedule[0];
        else if (newLetter == TILE_HOLE) reward = rewardSchedule[1];
        else reward = rewardSchedule[2];
        return new Transition(probability, newState, reward, terminated);
    }

    /**
     * Python's {@code inc()} — the move, clamped **per axis**.
     *
     * <p>★ Only the axis that is actually moved is clamped; the other axis is
     * left untouched.  This differs from a naive 2-D clamp.</p>
     *
     * @param row the current row
     * @param col the current column
     * @param a the action
     * @return {@code {newRow, newCol}}
     */
    private int[] inc(int row, int col, int a) {
        switch (a) {
            case LEFT:  col = Math.max(col - 1, 0); break;
            case DOWN:  row = Math.min(row + 1, numRows - 1); break;
            case RIGHT: col = Math.min(col + 1, numCols - 1); break;
            case UP:    row = Math.max(row - 1, 0); break;
            default: break;
        }
        return new int[]{row, col};
    }

    /** Convert a map name to its description. */
    private static String[] mapNameToDesc(String mapName) {
        switch (mapName) {
            case "4x4": return MAP_4X4;
            case "8x8": return MAP_8X8;
            default: throw new IllegalArgumentException("Unknown map name: " + mapName);
        }
    }

    /**
     * Resolve a map description that may be a map name or {@code null}.
     *
     * @param desc the map name, a custom map or {@code null}
     * @param fallback the map name to use when {@code desc} is {@code null}
     * @return the resolved description
     */
    private static String[] resolveDesc(String desc, String fallback) {
        if (desc == null) return mapNameToDesc(fallback);
        if (desc.equals("4x4") || desc.equals("8x8")) return mapNameToDesc(desc);
        // A custom map given as a single string is treated as one row.
        return new String[]{desc};
    }

    /**
     * Resolve a map description array whose single element may be a map name.
     *
     * @param desc the description array
     * @return the resolved description
     */
    private static String[] resolveDescArray(String[] desc) {
        if (desc == null || desc.length == 0) return MAP_4X4;
        if (desc.length == 1) {
            String s = desc[0];
            if (s.equals("4x4") || s.equals("8x8")) return mapNameToDesc(s);
        }
        return desc;
    }

    /** Parse the description strings into a character grid. */
    private char[][] parseDesc(String[] desc) {
        char[][] result = new char[desc.length][];
        for (int i = 0; i < desc.length; i++) {
            result[i] = desc[i].toCharArray();
        }
        return result;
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
        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            return renderGui(renderMode);
        }

        StringBuilder sb = new StringBuilder();
        int row = currentState / numCols;
        int col = currentState % numCols;

        for (int r = 0; r < numRows; r++) {
            for (int c = 0; c < numCols; c++) {
                if (r == row && c == col) {
                    sb.append(getPlayerChar());
                } else {
                    sb.append(desc[r][c]);
                }
            }
            sb.append("\n");
        }
        return sb.toString();
    }

    /**
     * Python's {@code _render_gui(mode)} — render the lake with pygame.
     *
     * @param mode {@code "human"} or {@code "rgb_array"}
     * @return the RGB array for {@code "rgb_array"}, otherwise {@code null}
     */
    public Object renderGui(String mode) {
        if (renderer == null) {
            renderer = new org.bytedeco.pytorch.rl.gymnasium.render.FrozenLakeRenderer(
                    mode, descStrings());
        }
        renderer.setState(currentState);
        org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
        if ("rgb_array".equals(mode)) {
            return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
        }
        return null;
    }

    /**
     * Python's {@code _render_text()} — the textual rendering of the lake.
     *
     * @return the text representation of the map
     */
    public String renderText() {
        StringBuilder sb = new StringBuilder();
        int row = currentState / numCols;
        int col = currentState % numCols;

        for (int r = 0; r < numRows; r++) {
            for (int c = 0; c < numCols; c++) {
                if (r == row && c == col) {
                    sb.append(getPlayerChar());
                } else {
                    sb.append(desc[r][c]);
                }
            }
            sb.append("\n");
        }
        return sb.toString();
    }

    /**
     * Python's {@code _center_small_rect(big_rect, small_dims)} — a *static*
     * helper that centres a small rectangle inside a big one.
     *
     * <pre>{@code
     * def _center_small_rect(big_rect, small_dims):
     *     offset_w = (big_rect[2] - small_dims[0]) / 2
     *     offset_h = (big_rect[3] - small_dims[1]) / 2
     *     return (
     *         big_rect[0] + offset_w,
     *         big_rect[1] + offset_h,
     *     )
     * }</pre>
     *
     * @param bigRect   {@code (x, y, width, height)} of the outer rectangle
     * @param smallDims {@code (width, height)} of the inner rectangle
     * @return {@code (x, y)} of the centred inner rectangle
     */
    public static double[] centerSmallRect(double[] bigRect, double[] smallDims) {
        double offsetW = (bigRect[2] - smallDims[0]) / 2;
        double offsetH = (bigRect[3] - smallDims[1]) / 2;
        return new double[]{bigRect[0] + offsetW, bigRect[1] + offsetH};
    }

    /**
     * Convert the {@code char[][]} description into the {@code String[]}
     * form that the renderer needs.
     *
     * @return one string per row
     */
    private String[] descStrings() {
        String[] out = new String[numRows];
        for (int r = 0; r < numRows; r++) {
            out[r] = new String(desc[r]);
        }
        return out;
    }

    /** The player glyph, chosen according to the last action. */
    private char getPlayerChar() {
        switch (lastAction) {
            case LEFT: return '<';
            case RIGHT: return '>';
            case UP: return '^';
            case DOWN: return 'v';
            default: return 'P';
        }
    }

    /** Render as ANSI text. */
    public String renderAnsi() {
        return (String) render();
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
        org.bytedeco.pytorch.rl.gymnasium.render.FrozenLakeRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.FrozenLakeRenderer(
                    renderMode, descStrings());
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }

    /** @return the number of rows in the grid */
    public int getNumRows() {
        return numRows;
    }

    /** @return the number of columns in the grid */
    public int getNumCols() {
        return numCols;
    }

    /** @return the map description */
    public String[] getDesc() {
        String[] result = new String[numRows];
        for (int i = 0; i < numRows; i++) result[i] = new String(desc[i]);
        return result;
    }

    /** @return the current position as {@code {row, col}} */
    public int[] getCurrentPosition() {
        return new int[]{currentState / numCols, currentState % numCols};
    }

    /** @return whether slippery mode is enabled */
    public boolean isSlippery() {
        return isSlippery;
    }
}
