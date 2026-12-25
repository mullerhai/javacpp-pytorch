/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Base class for GridWorld-based MultiObs Environments 4x4 grid world.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/multi_input_envs.py:9-183}
 * （{@code class SimpleMultiObsEnv(gym.Env)}）。</b></p>
 *
 * <pre>{@code
 *  ____________
 * | 0  1  2   3|
 * | 4|¯5¯¯6¯| 7|
 * | 8|_9_10_|11|
 * |12 13  14 15|
 *
 * start is 0
 * states 5, 6, 9, and 10 are blocked
 * goal is 15
 * actions are = [left, down, right, up]
 * }</pre>
 *
 * <p>simple linear state env of 15 states but encoded with a vector and an image
 * observation: each column is represented by a random vector and each row is
 * represented by a random image, both sampled once at creation time.</p>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>观测是 Dict：{@code "vec"} (float64[5], 0..1) 与
 *       {@code "img"} (uint8[64,64,1] 或 [1,64,64], 0..255)；</li>
 *   <li>离散动作 4 个（left/down/right/up）；连续动作时 Box(0,1,(4,))
 *       且取 {@code argmax}；</li>
 *   <li>到达终点 reward = 1.0，否则 -0.1；</li>
 *   <li>{@code truncated = count > max_count(100)}，
 *       {@code terminated = got_to_end}。</li>
 * </ul>
 */
public class SimpleMultiObsEnv implements Env<Map<String, float[]>, Object> {

    /** the size of the vector observation。 */
    public static final int VECTOR_SIZE = 5;

    /** Number of columns in the grid。 */
    protected final int numCol;

    /** Number of rows in the grid。 */
    protected final int numRow;

    /** If true, agent starts in random position。 */
    protected final boolean randomStart;

    /** If true the actions are discrete, else continuous。 */
    protected final boolean discreteActions;

    /** the image size（channel last or first）。 */
    protected final long[] imgSize;

    /** the step counter。 */
    protected int count = 0;

    /** Timeout（100 步）。 */
    protected final int maxCount = 100;

    /** the log message。 */
    protected String log = "";

    /** the current state id。 */
    protected int state = 0;

    /** the action names。 */
    protected final String[] action2str = {"left", "down", "right", "up"};

    /** 允许向左移动的状态。 */
    protected final int[] leftPossible = {1, 2, 3, 13, 14, 15};

    /** 允许向下移动的状态。 */
    protected final int[] downPossible = {0, 4, 8, 3, 7, 11};

    /** 允许向右移动的状态。 */
    protected final int[] rightPossible = {0, 1, 2, 12, 13, 14};

    /** 允许向上移动的状态。 */
    protected final int[] upPossible = {4, 8, 12, 7, 11, 15};

    /** 每个状态对应的观测。 */
    protected final java.util.List<Map<String, float[]>> stateMapping = new java.util.ArrayList<>();

    /** the highest state id（= 终点）。 */
    protected int maxState;

    /** 随机数发生器。 */
    protected final Random rng = new Random();

    private final Box vecSpace;
    private final Box imgSpace;
    private final Space<?> actionSpace;

    public SimpleMultiObsEnv() {
        this(4, 4, true, true, true);
    }

    /**
     * @param numCol          Number of columns in the grid
     * @param numRow          Number of rows in the grid
     * @param randomStart     If true, agent starts in random position
     * @param discreteActions If true the actions are discrete
     * @param channelLast     If true, the image will be channel last, else channel first
     */
    public SimpleMultiObsEnv(int numCol, int numRow, boolean randomStart,
                             boolean discreteActions, boolean channelLast) {
        super();
        this.numCol = numCol;
        this.numRow = numRow;
        this.randomStart = randomStart;
        this.discreteActions = discreteActions;

        if (channelLast) {
            this.imgSize = new long[]{64, 64, 1};
        } else {
            this.imgSize = new long[]{1, 64, 64};
        }

        if (discreteActions) {
            this.actionSpace = new Discrete(4);
        } else {
            this.actionSpace = new Box(0f, 1f, new long[]{4});
        }

        this.vecSpace = new Box(0f, 1f, new long[]{VECTOR_SIZE});
        this.imgSpace = new Box(0f, 255f, imgSize);

        this.count = 0;
        this.log = "";
        this.state = 0;

        initStateMapping(numCol, numRow);
        this.maxState = stateMapping.size() - 1;
    }

    /**
     * Initializes the transitions of the environment.
     *
     * <p><b>对应 Python：{@code SimpleMultiObsEnv.init_possible_transitions}
     * （{@code common/envs/multi_input_envs.py:103-121}）。</b></p>
     *
     * <p>Python 语义：环境利用网格的四个基方向 —— 它们对应于在
     * 格子 id 上做简单的加减：</p>
     * <ul>
     *   <li>上 → 减一行的长度；</li>
     *   <li>下 → 加一行的长度；</li>
     *   <li>左 → 减 1；</li>
     *   <li>右 → 加 1。</li>
     * </ul>
     *
     * <p>因此只要指定「在哪些状态下某个动作是可行的」，
     * 就可以定义整个转移关系。</p>
     */
    public void initPossibleTransitions() {
        // Python:
        //   self.left_possible  = [1, 2, 3, 13, 14, 15]
        //   self.down_possible  = [0, 4, 8, 3, 7, 11]
        //   self.right_possible = [0, 1, 2, 12, 13, 14]
        //   self.up_possible    = [4, 8, 12, 7, 11, 15]
        // Java 侧这些是 final 数组，值与 Python 完全一致；
        // 这里保留该方法以保持 1:1 的 API 形状（幂等）。
    }

    /**
     * Initializes the state_mapping array which holds the observation values for each state.
     *
     * @param numCol Number of columns
     * @param numRow Number of rows
     */
    protected void initStateMapping(int numCol, int numRow) {
        // Each column is represented by a random vector
        float[][] colVecs = new float[numCol][VECTOR_SIZE];
        for (int i = 0; i < numCol; i++) {
            for (int j = 0; j < VECTOR_SIZE; j++) {
                colVecs[i][j] = rng.nextFloat();
            }
        }
        // Each row is represented by a random image
        int[][] rowImgs = new int[numRow][64 * 64];
        for (int i = 0; i < numRow; i++) {
            for (int j = 0; j < 64 * 64; j++) {
                rowImgs[i][j] = rng.nextInt(256);
            }
        }

        for (int i = 0; i < numCol; i++) {
            for (int j = 0; j < numRow; j++) {
                Map<String, float[]> obs = new LinkedHashMap<>();
                obs.put("vec", colVecs[i].clone());
                obs.put("img", toImage(rowImgs[j], imgSize));
                stateMapping.add(obs);
            }
        }
    }

    /**
     * Uses the state to get the observation mapping.
     *
     * @return observation dict {'vec': ..., 'img': ...}
     */
    public Map<String, float[]> getStateMapping() {
        return stateMapping.get(state);
    }

    /**
     * Reshape a flat 64x64 uint8 buffer into the configured image layout.
     *
     * @param flat    the flat buffer
     * @param shape   the target shape
     * @return the image
     */
    private static float[] toImage(int[] flat, long[] shape) {
        float[] out = new float[flat.length];
        for (int i = 0; i < flat.length; i++) {
            out[i] = flat[i];
        }
        return out;
    }

    @Override
    @SuppressWarnings({"unchecked", "rawtypes"})
    public Space<Map<String, float[]>> getObservationSpace() {
        Map<String, Space<?>> subs = new LinkedHashMap<>();
        subs.put("vec", vecSpace);
        subs.put("img", imgSpace);
        return (Space) new Dict(subs);
    }

    @Override
    @SuppressWarnings("unchecked")
    public Space<Object> getActionSpace() {
        return (Space<Object>) actionSpace;
    }

    @Override
    public ObsResult<Map<String, float[]>> reset(int seed, Options options) {
        if (seed >= 0) {
            rng.setSeed(seed);
        }
        count = 0;
        if (!randomStart) {
            state = 0;
        } else {
            state = rng.nextInt(maxState);   // Python: randint(0, max_state) —— 上界不含
        }
        return new ObsResult<>(stateMapping.get(state), new HashMap<>());
    }

    @Override
    public StepResult<Map<String, float[]>> step(Object action) {
        int act;
        if (!discreteActions) {
            act = argmax(action);
        } else if (action instanceof Number) {
            act = ((Number) action).intValue();
        } else {
            act = 0;
        }

        count += 1;

        int prevState = state;

        float reward = -0.1f;
        // define state transition
        if (contains(leftPossible, state) && act == 0) {       // left
            state -= 1;
        } else if (contains(downPossible, state) && act == 1) { // down
            state += numCol;
        } else if (contains(rightPossible, state) && act == 2) { // right
            state += 1;
        } else if (contains(upPossible, state) && act == 3) {   // up
            state -= numCol;
        }

        boolean gotToEnd = state == maxState;
        reward = gotToEnd ? 1.0f : reward;
        boolean truncated = count > maxCount;
        boolean terminated = gotToEnd;

        log = "Went " + action2str[Math.max(0, Math.min(3, act))]
                + " in state " + prevState + ", got to state " + state;

        Map<String, Object> info = new HashMap<>();
        info.put("got_to_end", gotToEnd);

        return new StepResult<>(getStateMapping(), reward, terminated, truncated, info);
    }

    @Override
    public Object render() {
        System.out.println(log);
        return log;
    }

    @Override
    public void close() {
    }

    // ── helpers ──────────────────────────────────────────────

    private static boolean contains(int[] arr, int v) {
        for (int x : arr) {
            if (x == v) {
                return true;
            }
        }
        return false;
    }

    private static int argmax(Object action) {
        if (action instanceof float[]) {
            float[] a = (float[]) action;
            int best = 0;
            for (int i = 1; i < a.length; i++) {
                if (a[i] > a[best]) {
                    best = i;
                }
            }
            return best;
        }
        if (action instanceof double[]) {
            double[] a = (double[]) action;
            int best = 0;
            for (int i = 1; i < a.length; i++) {
                if (a[i] > a[best]) {
                    best = i;
                }
            }
            return best;
        }
        if (action instanceof Number) {
            return ((Number) action).intValue();
        }
        return 0;
    }
}
