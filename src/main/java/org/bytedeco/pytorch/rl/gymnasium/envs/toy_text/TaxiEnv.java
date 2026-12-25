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
 * Taxi environment — pick up a passenger and drop them off at their destination.
 *
 * <p>
 * ★ V5 (Python parity): a 1:1 port of
 * {@code gymnasium/envs/toy_text/taxi.py} (Gymnasium 1.4.0).
 * </p>
 *
 * <p>The previous Java port diverged from Python in several ways:</p>
 * <ul>
 *   <li>the wall layout was hard-coded with a hand-written table instead of
 *       being derived from Python's {@code MAP} string;</li>
 *   <li>the rainy-mode drift was resolved with a different RNG call
 *       sequence, so the two sides never produced the same trajectory;</li>
 *   <li>the drop-off reward was granted whenever the passenger was in the
 *       taxi, whereas Python only grants it at the <i>destination</i>;</li>
 *   <li>Python's {@code fickle_passenger} semantics (the passenger may
 *       change destination only on the step <i>after</i> the taxi has moved
 *       away) were not reproduced.</li>
 * </ul>
 *
 * <h2>Observation Space</h2>
 * Type: Discrete(500) — {@code ((taxi_row * 5 + taxi_col) * 5 + passenger_loc) * 4 + dest}.
 *
 * <h2>Action Space</h2>
 * Type: Discrete(6) — 0 south, 1 north, 2 east, 3 west, 4 pickup, 5 drop-off.
 *
 * @see <a href="https://gymnasium.farama.org/environments/toy_text/taxi/">Gymnasium Taxi</a>
 */
public class TaxiEnv implements Env<Integer, Integer> {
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


    /** Move south. */
    public static final int SOUTH = 0;
    /** Move north. */
    public static final int NORTH = 1;
    /** Move east. */
    public static final int EAST = 2;
    /** Move west. */
    public static final int WEST = 3;
    /** Pick up the passenger. */
    public static final int PICKUP = 4;
    /** Drop off the passenger. */
    public static final int DROPOFF = 5;

    /** Number of rows in the play field. */
    public static final int ROWS = 5;
    /** Number of columns in the play field. */
    public static final int COLS = 5;
    /** Number of special locations. */
    public static final int NUM_LOCATIONS = 4;
    /** The passenger-location code for "inside the taxi". */
    public static final int IN_TAXI = 4;

    /** Number of states. */
    public static final int NUM_STATES = 500;
    /** Number of actions. */
    public static final int NUM_ACTIONS = 6;

    /** Python's {@code GRID_ORIGIN} — the pixel origin of the grid on the surface. */
    public static final int[] GRID_ORIGIN = {48, 128};
    /** Python's {@code CELL_SIZE} — the pixel size of one grid cell. */
    public static final int[] CELL_SIZE = {88, 56};
    /** Python's {@code WINDOW_SIZE} — the pixel size of the pygame window. */
    public static final int[] WINDOW_SIZE = {536, 456};

    /**
     * Python's {@code MAP}.  The walls are the {@code ':'} characters on the
     * interior rows; the frame is the outer {@code '+---+'} border.
     */
    private static final String[] MAP = {
        "+---------+",
        "|R: | : :G|",
        "| : | : : |",
        "| : : : : |",
        "| | : | : |",
        "|Y| : |B: |",
        "+---------+"
    };

    /**
     * The four special locations: {@code [(0,0), (0,4), (4,0), (4,3)]}.
     */
    private static final int[][] LOCATIONS = {
        {0, 0},   // R — red
        {0, 4},   // G — green
        {4, 0},   // Y — yellow
        {4, 3}    // B — blue
    };

    private static final double REWARD_DELIVERY = 20.0;
    private static final double REWARD_ILLEGAL = -10.0;
    private static final double REWARD_STEP = -1.0;

    private final boolean isRainy;
    private final double rainyProbability;
    private final double rainyLateralProbability;
    private final boolean ficklePassenger;
    private final double fickleProbability;

    private final Discrete observationSpace;
    private final Discrete actionSpace;
    private final String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.TaxiRenderer renderer;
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
    private final double[] initialStateDistrib;

    /** The current state index. */
    private int currentState;

    /** The last action taken — drives the taxi sprite's orientation. */
    private int lastAction = -1;

    /** Whether the passenger may change destination (fickle mode). */
    private boolean fickleStep;

    /**
     * Create a Taxi environment with the default (dry, non-fickle) settings.
     *
     * @param renderMode render mode
     */
    public TaxiEnv(String renderMode) {
        this(renderMode, false, false, 0.8, 0.3);
    }

    /**
     * Create a Taxi environment with the rainy and fickle-passenger flags.
     *
     * <p>★ Python parity ★ — {@code gym.make("Taxi-v4", is_rainy=True,
     * fickle_passenger=True)} forwards both flags to the constructor.</p>
     *
     * @param renderMode render mode
     * @param isRainy whether the taxi may drift sideways
     * @param ficklePassenger whether the passenger may change destination
     */
    public TaxiEnv(String renderMode, boolean isRainy, boolean ficklePassenger) {
        this(renderMode, isRainy, ficklePassenger, 0.8, 0.3);
    }

    /**
     * Create a Taxi environment.
     *
     * @param renderMode render mode
     * @param isRainy whether the taxi may drift sideways
     * @param ficklePassenger whether the passenger may change destination
     * @param rainyProbability the probability of moving as intended when rainy
     * @param fickleProbability the probability that a fickle passenger changes
     *                         destination
     */
    public TaxiEnv(String renderMode, boolean isRainy, boolean ficklePassenger,
                   double rainyProbability, double fickleProbability) {
        this.renderMode = renderMode;
        this.isRainy = isRainy;
        this.rainyProbability = rainyProbability;
        this.rainyLateralProbability = (1.0 - rainyProbability) / 2.0;
        this.ficklePassenger = ficklePassenger;
        this.fickleProbability = fickleProbability;

        this.observationSpace = new Discrete(NUM_STATES);
        this.actionSpace = new Discrete(NUM_ACTIONS);
        this.ctx = new EnvContext();

        this.transitions = new Transition[NUM_STATES][NUM_ACTIONS][];

        // ── initial state distribution ───────────────────────────────────
        this.initialStateDistrib = new double[NUM_STATES];
        for (int row = 0; row < ROWS; row++) {
            for (int col = 0; col < COLS; col++) {
                // ★ Python parity ★ — upstream iterates
                // `for pass_idx in range(len(locs) + 1)`, i.e. over the
                // four passenger locations <i>plus</i> the "inside the
                // taxi" state (code 4).  The previous Java port stopped at
                // {@code NUM_LOCATIONS}, so every transition table entry
                // for {@code pass_idx == IN_TAXI} stayed {@code null} and
                // the very first pickup threw a {@link NullPointerException}.
                for (int passIdx = 0; passIdx <= NUM_LOCATIONS; passIdx++) {
                    for (int destIdx = 0; destIdx < NUM_LOCATIONS; destIdx++) {
                        int state = encode(row, col, passIdx, destIdx);
                        // Python: `if pass_idx < 4 and pass_idx != dest_idx:`
                        if (passIdx < NUM_LOCATIONS && passIdx != destIdx) {
                            initialStateDistrib[state] += 1;
                        }
                        for (int action = 0; action < NUM_ACTIONS; action++) {
                            if (isRainy) {
                                buildRainyTransitions(row, col, passIdx, destIdx, action);
                            } else {
                                buildDryTransitions(row, col, passIdx, destIdx, action);
                            }
                        }
                    }
                }
            }
        }
        double sum = 0.0;
        for (double v : initialStateDistrib) sum += v;
        if (sum > 0) {
            for (int i = 0; i < NUM_STATES; i++) initialStateDistrib[i] /= sum;
        }

        this.currentState = 0;
        this.fickleStep = false;
    }

    /** Create a Taxi environment with default settings. */
    public TaxiEnv() {
        this(null);
    }

    // ── state encoding ────────────────────────────────────────────────────

    /** Python's {@code encode()}. */
    private static int encode(int taxiRow, int taxiCol, int passLoc, int destIdx) {
        int i = taxiRow;
        i *= 5;
        i += taxiCol;
        i *= 5;
        i += passLoc;
        i *= 4;
        i += destIdx;
        return i;
    }

    /** Python's {@code decode()}. */
    private static int[] decode(int i) {
        int destIdx = i % 4;
        i /= 4;
        int passLoc = i % 5;
        i /= 5;
        int taxiCol = i % 5;
        i /= 5;
        int taxiRow = i;
        return new int[]{taxiRow, taxiCol, passLoc, destIdx};
    }

    /**
     * Whether the taxi may move <b>east</b> out of the cell {@code (row, col)}.
     *
     * <p>★ Python tests two <i>different</i> character positions:</p>
     * <ul>
     *   <li>east: {@code self.desc[1 + row, 2 * col + 2] == b":"}</li>
     *   <li>west: {@code self.desc[1 + row, 2 * col] == b":"}</li>
     * </ul>
     *
     * <p>The west test uses index {@code 2 * col}, which is the separator
     * <i>between</i> cell {@code col - 1} and cell {@code col}.  Conflating
     * the two indices makes the taxi walk through walls.</p>
     */
    private static boolean canGoEast(int row, int col) {
        return MAP[row + 1].charAt(2 * col + 2) == ':';
    }

    /** Whether the taxi may move <b>west</b> out of the cell {@code (row, col)}. */
    private static boolean canGoWest(int row, int col) {
        return MAP[row + 1].charAt(2 * col) == ':';
    }

    /** Python's {@code _pickup()}. */
    private int[] pickup(int taxiRow, int taxiCol, int passIdx, int reward) {
        if (passIdx < NUM_LOCATIONS
                && taxiRow == LOCATIONS[passIdx][0] && taxiCol == LOCATIONS[passIdx][1]) {
            return new int[]{IN_TAXI, reward};
        }
        return new int[]{passIdx, (int) REWARD_ILLEGAL};
    }

    /** Python's {@code _dropoff()}. */
    private int[] dropoff(int taxiRow, int taxiCol, int passIdx, int destIdx, int defaultReward) {
        if (taxiRow == LOCATIONS[destIdx][0] && taxiCol == LOCATIONS[destIdx][1] && passIdx == IN_TAXI) {
            return new int[]{destIdx, (int) REWARD_DELIVERY, 1};
        }
        boolean atAnyLocation = false;
        int locIndex = -1;
        for (int i = 0; i < NUM_LOCATIONS; i++) {
            if (taxiRow == LOCATIONS[i][0] && taxiCol == LOCATIONS[i][1]) {
                atAnyLocation = true;
                locIndex = i;
                break;
            }
        }
        if (atAnyLocation && passIdx == IN_TAXI) {
            return new int[]{locIndex, defaultReward, 0};
        }
        return new int[]{passIdx, (int) REWARD_ILLEGAL, 0};
    }

    /** Python's {@code _build_dry_transitions()}. */
    private void buildDryTransitions(int row, int col, int passIdx, int destIdx, int action) {
        int state = encode(row, col, passIdx, destIdx);

        int newRow = row;
        int newCol = col;
        int newPassIdx = passIdx;
        int reward = (int) REWARD_STEP;
        boolean terminated = false;

        if (action == 0) {
            newRow = Math.min(row + 1, ROWS - 1);
        } else if (action == 1) {
            newRow = Math.max(row - 1, 0);
        }
        if (action == 2 && canGoEast(row, col)) {
            newCol = Math.min(col + 1, COLS - 1);
        } else if (action == 3 && canGoWest(row, col)) {
            newCol = Math.max(col - 1, 0);
        } else if (action == PICKUP) {
            int[] r = pickup(row, col, newPassIdx, reward);
            newPassIdx = r[0];
            reward = r[1];
        } else if (action == DROPOFF) {
            int[] r = dropoff(row, col, newPassIdx, destIdx, reward);
            newPassIdx = r[0];
            reward = r[1];
            terminated = r[2] != 0;
        }

        int newState = encode(newRow, newCol, newPassIdx, destIdx);
        transitions[state][action] = new Transition[]{
                new Transition(1.0, newState, reward, terminated)};
    }

    /**
     * Python's {@code _calc_new_position()}.
     *
     * <p>Python checks the wall at the <i>target</i> column:</p>
     * <ul>
     *   <li>east ({@code dc == 1}): {@code self.desc[1 + new_row, 2 * new_col] != b":"}</li>
     *   <li>west ({@code dc == -1}): {@code self.desc[1 + new_row, 2 * new_col + 2] != b":"}</li>
     * </ul>
     *
     * <p>Because {@code new_col} has already been moved, these indices point
     * at the separator between the origin and the target cell.</p>
     */
    private int[] calcNewPosition(int row, int col, int dr, int dc) {
        int newRow = Math.max(0, Math.min(row + dr, ROWS - 1));
        int newCol = Math.max(0, Math.min(col + dc, COLS - 1));
        if (dc == 1 && MAP[newRow + 1].charAt(2 * newCol) != ':') return new int[]{row, col};
        if (dc == -1 && MAP[newRow + 1].charAt(2 * newCol + 2) != ':') return new int[]{row, col};
        return new int[]{newRow, newCol};
    }

    /** Python's {@code _build_rainy_transitions()}. */
    private void buildRainyTransitions(int row, int col, int passIdx, int destIdx, int action) {
        int state = encode(row, col, passIdx, destIdx);

        int newRow = row;
        int newCol = col;
        int newPassIdx = passIdx;
        int reward = (int) REWARD_STEP;
        boolean terminated = false;

        // (forward, left, right) relative to each heading.
        int[][] moves = {
            {1, 0, 0, 1, 0, -1},   // south: forward=(1,0),  left=(0,1),  right=(0,-1)
            {-1, 0, 0, -1, 0, 1},   // north: forward=(-1,0), left=(0,-1), right=(0,1)
            {0, 1, -1, 0, 1, 0},    // east:  forward=(0,1),  left=(-1,0), right=(1,0)
            {0, -1, 1, 0, -1, 0}    // west:  forward=(0,-1), left=(1,0),  right=(-1,0)
        };

        if (action <= 3) {
            int[] mv = moves[action];
            int fDr = mv[0], fDc = mv[1];
            int lDr = mv[2], lDc = mv[3];
            int rDr = mv[4], rDc = mv[5];

            boolean canGoForward = (action == 0 && row < ROWS - 1)
                    || (action == 1 && row > 0)
                    || (action == 2 && canGoEast(row, col))
                    || (action == 3 && canGoWest(row, col));

            if (canGoForward) {
                newRow = Math.max(0, Math.min(row + fDr, ROWS - 1));
                newCol = Math.max(0, Math.min(col + fDc, COLS - 1));
            }

            int[] leftPos = calcNewPosition(row, col, lDr, lDc);
            int[] rightPos = calcNewPosition(row, col, rDr, rDc);

            int intendedState = encode(newRow, newCol, newPassIdx, destIdx);
            int leftState = encode(leftPos[0], leftPos[1], newPassIdx, destIdx);
            int rightState = encode(rightPos[0], rightPos[1], newPassIdx, destIdx);

            transitions[state][action] = new Transition[]{
                    new Transition(rainyProbability, intendedState, (int) REWARD_STEP, terminated),
                    new Transition(rainyLateralProbability, leftState, (int) REWARD_STEP, terminated),
                    new Transition(rainyLateralProbability, rightState, (int) REWARD_STEP, terminated)
            };
        } else if (action == PICKUP) {
            int[] r = pickup(row, col, newPassIdx, reward);
            newPassIdx = r[0];
            reward = r[1];
            int newState = encode(newRow, newCol, newPassIdx, destIdx);
            transitions[state][action] = new Transition[]{
                    new Transition(1.0, newState, reward, terminated)};
        } else { // DROPOFF
            int[] r = dropoff(row, col, newPassIdx, destIdx, reward);
            newPassIdx = r[0];
            reward = r[1];
            terminated = r[2] != 0;
            int newState = encode(newRow, newCol, newPassIdx, destIdx);
            transitions[state][action] = new Transition[]{
                    new Transition(1.0, newState, reward, terminated)};
        }
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<Integer> step(Integer action) {
        if (action == null) {
            throw new IllegalArgumentException("Action cannot be null");
        }
        if (action < 0 || action >= NUM_ACTIONS) {
            throw new IllegalArgumentException("Invalid action: " + action);
        }

        Transition[] options = transitions[currentState][action];

        // Python: `i = categorical_sample([t[0] for t in transitions], self.np_random)`
        double[] probs = new double[options.length];
        for (int i = 0; i < options.length; i++) probs[i] = options[i].probability;
        int idx = ctx.categoricalSample(probs);

        Transition t = options[idx];
        int s = t.nextState;

        int[] shadow = decode(currentState);
        int[] now = decode(s);
        int shadowRow = shadow[0], shadowCol = shadow[1], shadowPassLoc = shadow[2], shadowDestIdx = shadow[3];
        int taxiRow = now[0], taxiCol = now[1], passLoc = now[2];

        // Python's fickle-passenger handling: the passenger may change
        // destination only on the step *after* the taxi has moved.
        if (ficklePassenger && fickleStep && shadowPassLoc == IN_TAXI
                && (taxiRow != shadowRow || taxiCol != shadowCol)) {
            fickleStep = false;
            List<Integer> possibleDestinations = new ArrayList<>();
            for (int i = 0; i < NUM_LOCATIONS; i++) {
                if (i != shadowDestIdx) possibleDestinations.add(i);
            }
            // Python: `dest_idx = self.np_random.choice(possible_destinations)`
            int destIdx = possibleDestinations.get(ctx.choice(possibleDestinations.size()));
            s = encode(taxiRow, taxiCol, passLoc, destIdx);
        }

        currentState = s;
        this.lastAction = action;

        Map<String, Object> info = new java.util.HashMap<>();
        info.put("prob", t.probability);
        info.put("action_mask", getActionMask(s));

        return new StepResult<>(s, t.reward, t.terminated, false, info);
    }

    @Override
    public ObsResult<Integer> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // Python: `self.s = categorical_sample(self.initial_state_distrib, self.np_random)`
        currentState = ctx.categoricalSample(initialStateDistrib);

        // Python: `self.fickle_step = self.fickle_passenger and self.np_random.random() < self.fickle_probability`
        fickleStep = ficklePassenger && ctx.random() < fickleProbability;

        ctx.resetSteps();

        Map<String, Object> info = new java.util.HashMap<>();
        info.put("prob", 1.0);
        info.put("action_mask", getActionMask(currentState));
        return new ObsResult<>(currentState, info);
    }

    /**
     * Python's {@code action_mask()}.
     *
     * @param state the state index
     * @return a 6-element mask of 0/1
     */
    public int[] getActionMask(int state) {
        int[] mask = new int[NUM_ACTIONS];
        int[] d = decode(state);
        int taxiRow = d[0], taxiCol = d[1], passLoc = d[2], destIdx = d[3];

        if (taxiRow < ROWS - 1) mask[0] = 1;
        if (taxiRow > 0) mask[1] = 1;
        if (taxiCol < COLS - 1 && canGoEast(taxiRow, taxiCol)) mask[2] = 1;
        if (taxiCol > 0 && canGoWest(taxiRow, taxiCol)) mask[3] = 1;
        if (passLoc < NUM_LOCATIONS
                && taxiRow == LOCATIONS[passLoc][0] && taxiCol == LOCATIONS[passLoc][1]) {
            mask[4] = 1;
        }
        if (passLoc == IN_TAXI) {
            boolean atDest = taxiRow == LOCATIONS[destIdx][0] && taxiCol == LOCATIONS[destIdx][1];
            boolean atAny = false;
            for (int[] loc : LOCATIONS) {
                if (taxiRow == loc[0] && taxiCol == loc[1]) { atAny = true; break; }
            }
            if (atDest || atAny) mask[5] = 1;
        }
        return mask;
    }

    @Override
    public Object render() {
        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            return renderGui(renderMode);
        }

        return renderText();
    }

    /**
     * Python's {@code _render_gui(mode)} — render the taxi world with pygame.
     *
     * @param mode {@code "human"} or {@code "rgb_array"}
     * @return the RGB array for {@code "rgb_array"}, otherwise {@code null}
     */
    public Object renderGui(String mode) {
        if (renderer == null) {
            renderer = new org.bytedeco.pytorch.rl.gymnasium.render.TaxiRenderer(mode);
        }
        renderer.setState(currentState);
        renderer.setLastAction(lastAction);
        org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
        if ("rgb_array".equals(mode)) {
            return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
        }
        return null;
    }

    /**
     * Python's {@code _render_text()} — the textual rendering of the taxi world.
     *
     * @return the text representation of the map
     */
    public String renderText() {
        StringBuilder sb = new StringBuilder();
        int[] d = decode(currentState);
        int taxiRow = d[0], taxiCol = d[1], passLoc = d[2], destIdx = d[3];

        char[][] grid = new char[ROWS][COLS];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                grid[r][c] = canGoEast(r, c) || canGoWest(r, c) ? '.' : ' ';
            }
        }
        // The destination pad.
        grid[LOCATIONS[destIdx][0]][LOCATIONS[destIdx][1]] = '+';
        // The passenger pad.
        if (passLoc < NUM_LOCATIONS) {
            grid[LOCATIONS[passLoc][0]][LOCATIONS[passLoc][1]] = '*';
        }
        // The taxi.
        grid[taxiRow][taxiCol] = passLoc == IN_TAXI ? '#' : 'T';

        for (char[] row : grid) {
            sb.append('|');
            for (char ch : row) sb.append(ch);
            sb.append("|\n");
        }
        sb.append(String.format("taxi=(%d,%d) passenger=%d destination=%d%n",
                taxiRow, taxiCol, passLoc, destIdx));
        return sb.toString();
    }

    /**
     * Python's {@code get_surf_loc(map_loc)} — map a grid location onto the
     * pixel coordinate of the pygame surface.
     *
     * <pre>{@code
     * def get_surf_loc(self, map_loc):
     *     return (
     *         GRID_ORIGIN[0] + map_loc[1] * self.cell_size[0],
     *         GRID_ORIGIN[1] + map_loc[0] * self.cell_size[1],
     *     )
     * }</pre>
     *
     * @param mapLoc the {@code (row, col)} grid location
     * @return the {@code (x, y)} pixel coordinate
     */
    public int[] getSurfLoc(int[] mapLoc) {
        return new int[]{
                GRID_ORIGIN[0] + mapLoc[1] * CELL_SIZE[0],
                GRID_ORIGIN[1] + mapLoc[0] * CELL_SIZE[1]
        };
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
                "render_modes", List.of("human", "ansi", "rgb_array"),
                "render_fps", 4
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.TaxiRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.TaxiRenderer(renderMode);
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }

    /** @return the current state index */
    public int getCurrentState() {
        return currentState;
    }
}
