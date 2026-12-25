/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvContext;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;

/**
 * Pusher-v4 / Pusher-v5 — a robot arm that has to push a cylinder to a goal.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/pusher_v4.py} and
 * {@code gymnasium/envs/mujoco/pusher_v5.py} (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (23,), dtype=float64) —
 * {@code [qpos[:7], qvel[:7], tips_arm, object, goal]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-2, +2, (7,), dtype=float32) — the 7 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = reward_dist + reward_ctrl + reward_near
 *   terminated = false
 * </pre>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/pusher/">Gymnasium Pusher</a>
 */
public class PusherEnv implements org.bytedeco.pytorch.rl.gymnasium.core.Env<double[], double[]> {

    /** Classpath prefix under which the MJCF assets live. */
    private static final String ASSET_PATH =
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/";

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** The compiled MJCF model. */
    private final org.bytedeco.mujoco.MuJoCo.Model model;

    /** The mutable simulation state. */
    private final org.bytedeco.mujoco.MuJoCo.Simulation data;

    /** The per-environment PCG64 stream (Python's {@code self.np_random}). */
    private final EnvContext ctx;

    /** The observation space. */
    private final DoubleBox observationSpace;

    /** The action space. */
    private final DoubleBox actionSpace;

    /** The environment specification (may be null). */
    private final EnvSpec<double[], double[]> spec;

    /** The render mode (may be null). */
    private final String renderMode;

    /** The initial generalized-position vector. */
    private final double[] initQpos;

    /** The initial velocity vector. */
    private final double[] initQvel;

    /** The weight of the "near" reward. */
    private final double rewardNearWeight;

    /** The weight of the distance reward. */
    private final double rewardDistWeight;

    /** The weight of the control cost. */
    private final double rewardControlWeight;

    /** Whether the reward uses the pre-step state (the v4 behaviour). */
    private final boolean rewardPreStep;

    /** Whether the v5 semantics are used (the v5 MJCF asset, post-step reward). */
    private final boolean v5;

    /** The cylinder's initial position. */
    private double[] cylinderPos = new double[2];

    /** The goal position. */
    private final double[] goalPos = new double[]{0.0, 0.0};

    /**
     * Create the environment with Python's default parameters (the v5 semantics).
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public PusherEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 0.5, 1.0, 0.1, false, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in:</p>
     * <ul>
     *   <li>the MJCF asset: v4 uses {@code pusher.xml}, v5 uses
     *       {@code pusher_v5.xml} (a denser cylinder);</li>
     *   <li>the reward timing: v4 measures the distances <i>before</i> the
     *       physics step, v5 <i>after</i>.</li>
     * </ul>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public PusherEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec, 0.5, 1.0, 0.1, !v5, v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode           the render mode (may be null)
     * @param spec                 the environment specification (may be null)
     * @param rewardNearWeight     the weight of the "near" reward
     * @param rewardDistWeight     the weight of the distance reward
     * @param rewardControlWeight  the weight of the control cost
     * @param rewardPreStep        whether the reward uses the pre-step state
     *                             (the v4 behaviour)
     */
    public PusherEnv(String renderMode, EnvSpec<double[], double[]> spec,
                     double rewardNearWeight, double rewardDistWeight,
                     double rewardControlWeight, boolean rewardPreStep) {
        this(renderMode, spec, rewardNearWeight, rewardDistWeight,
                rewardControlWeight, rewardPreStep, !rewardPreStep);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode           the render mode (may be null)
     * @param spec                 the environment specification (may be null)
     * @param rewardNearWeight     the weight of the "near" reward
     * @param rewardDistWeight     the weight of the distance reward
     * @param rewardControlWeight  the weight of the control cost
     * @param rewardPreStep        whether the reward uses the pre-step state
     *                             (the v4 behaviour)
     * @param v5                   whether the v5 semantics are used
     */
    public PusherEnv(String renderMode, EnvSpec<double[], double[]> spec,
                     double rewardNearWeight, double rewardDistWeight,
                     double rewardControlWeight, boolean rewardPreStep, boolean v5) {
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new EnvContext();
        this.rewardNearWeight = rewardNearWeight;
        this.rewardDistWeight = rewardDistWeight;
        this.rewardControlWeight = rewardControlWeight;
        this.rewardPreStep = rewardPreStep;
        this.v5 = v5;

        this.observationSpace = new DoubleBox(
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{23});

        // ★ v5 uses "pusher_v5.xml" (a denser cylinder); v4 uses "pusher.xml".
        String path = extractModel(v5 ? "pusher_v5.xml" : "pusher.xml");
        this.model = org.bytedeco.mujoco.MuJoCo.Model.fromXml(path);
        this.data = model.makeSimulation();

        this.initQpos = data.qpos();
        this.initQvel = data.qvel();

        double[] range = model.ctrlRange();
        int nu = model.nu();
        double[] low = new double[nu];
        double[] high = new double[nu];
        for (int i = 0; i < nu; i++) {
            low[i] = (float) range[i * 2];
            high[i] = (float) range[i * 2 + 1];
        }
        this.actionSpace = new DoubleBox(low, high, new long[]{nu});
    }

    /**
     * Copy an MJCF asset out of the classpath into a temporary file.
     *
     * @param modelXmlName the MJCF file name
     * @return the path of the extracted file
     */
    private static String extractModel(String modelXmlName) {
        String resource = ASSET_PATH + modelXmlName;
        try (java.io.InputStream in = PusherEnv.class.getResourceAsStream(resource)) {
            if (in != null) {
                java.nio.file.Path tmp = java.nio.file.Files.createTempFile(
                        "mujoco_", "_" + modelXmlName);
                tmp.toFile().deleteOnExit();
                java.nio.file.Files.copy(in, tmp,
                        java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                return tmp.toAbsolutePath().toString();
            }
        } catch (java.io.IOException e) {
            throw new RuntimeException("Failed to extract MuJoCo model '" + modelXmlName + "'", e);
        }
        java.io.File local = new java.io.File("src/main/resources" + ASSET_PATH + modelXmlName);
        if (local.exists()) {
            return local.getAbsolutePath();
        }
        throw new RuntimeException("MuJoCo model '" + modelXmlName
                + "' not found on the classpath at " + resource);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // ★ Python parity (v4) — the reward uses the state *before* the step;
        //   v5 uses the state *after*.
        double[] preVec1 = null;
        double[] preVec2 = null;
        if (rewardPreStep) {
            preVec1 = bodyCom("object");
            preVec2 = bodyCom("tips_arm");
            preVec1 = new double[]{preVec1[0] - preVec2[0], preVec1[1] - preVec2[1],
                    preVec1[2] - preVec2[2]};
            preVec2 = bodyCom("object");
            double[] goal = bodyCom("goal");
            preVec2 = new double[]{preVec2[0] - goal[0], preVec2[1] - goal[1],
                    preVec2[2] - goal[2]};
        }

        doSimulation(action);

        double[] observation = getObs();
        double[] rewardTerms = getRew(action, preVec1, preVec2);
        double reward = rewardTerms[0];

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_dist", rewardTerms[1]);
        info.put("reward_ctrl", rewardTerms[2]);
        info.put("reward_near", rewardTerms[3]);

        return new StepResult<>(observation, reward, false, false, info);
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code PusherEnv._get_rew}.</p>
     *
     * @param action the action
     * @param preVec1 the pre-step {@code object - tips_arm} vector, or null
     * @param preVec2 the pre-step {@code object - goal} vector, or null
     * @return the array {@code [reward, reward_dist, reward_ctrl, reward_near]}
     */
    public double[] getRew(double[] action, double[] preVec1, double[] preVec2) {
        double[] vec1;
        double[] vec2;
        if (preVec1 != null && preVec2 != null) {
            vec1 = preVec1;
            vec2 = preVec2;
        } else {
            double[] object = bodyCom("object");
            double[] tips = bodyCom("tips_arm");
            double[] goal = bodyCom("goal");
            vec1 = new double[]{object[0] - tips[0], object[1] - tips[1], object[2] - tips[2]};
            vec2 = new double[]{object[0] - goal[0], object[1] - goal[1], object[2] - goal[2]};
        }

        double rewardNear = -MuJoCoMath.norm(vec1) * rewardNearWeight;
        double rewardDist = -MuJoCoMath.norm(vec2) * rewardDistWeight;
        // ★ Python parity ★ — `reward_ctrl = -np.square(action).sum() * weight`
        //   is evaluated in float32 (the action space's dtype).
        double rewardCtrl = MuJoCoMath.ctrlCostF32(action, rewardControlWeight);

        double reward = rewardDist + rewardCtrl + rewardNear;
        return new double[]{reward, rewardDist, rewardCtrl, rewardNear};
    }

    /**
     * The world-space position of a named body.
     *
     * @param bodyName the body name
     * @return the 3-vector {@code [x, y, z]}
     */
    private double[] bodyCom(String bodyName) {
        int id = model.bodyId(bodyName);
        if (id < 0) {
            throw new IllegalArgumentException("No body named '" + bodyName + "' in the model");
        }
        double[] xpos = data.bodyXpos();
        return new double[]{xpos[id * 3], xpos[id * 3 + 1], xpos[id * 3 + 2]};
    }


    /**
     * Restore the simulation data to the model's default state.
     *
     * <p>★ Python parity ★ — direct port of the {@code mujoco.mj_resetData}
     * call that opens {@code MujocoEnv.reset}.  It clears every derived
     * quantity of the previous episode (most importantly
     * {@code qacc_warmstart}, which seeds MuJoCo's constraint solver), so
     * without it the first frames of a new episode drift away from
     * Python's.</p>
     */
    protected void resetSimulationData() {
        data.reset();
    }

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Python parity ★ — `mujoco.mj_resetData(model, data)` clears the
        //   previous episode's derived state (notably `qacc_warmstart`).
        resetSimulationData();

        return ObsResult.of(resetModel(), getResetInfo());
    }

    /**
     * Reset the robot degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of {@code PusherEnv.reset_model}:</p>
     *
     * <pre>{@code
     * qpos = self.init_qpos
     * self.goal_pos = np.asarray([0, 0])
     * while True:
     *     self.cylinder_pos = np.concatenate([
     *         self.np_random.uniform(low=-0.3, high=0, size=1),
     *         self.np_random.uniform(low=-0.2, high=0.2, size=1),
     *     ])
     *     if np.linalg.norm(self.cylinder_pos - self.goal_pos) > 0.17:
     *         break
     * qpos[-4:-2] = self.cylinder_pos
     * qpos[-2:] = self.goal_pos
     * qvel = self.init_qvel + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nv)
     * qvel[-4:] = 0
     * self.set_state(qpos, qvel)
     * return self._get_obs()
     * }</pre>
     *
     * @return the observation after the reset
     */
    public double[] resetModel() {
        double[] qpos = initQpos.clone();

        // Python: the cylinder is drawn until it is more than 0.17 away from
        // the goal.
        while (true) {
            cylinderPos = new double[]{
                    ctx.uniform(-0.3, 0.0),
                    ctx.uniform(-0.2, 0.2)};
            if (MuJoCoMath.norm(new double[]{cylinderPos[0] - goalPos[0],
                    cylinderPos[1] - goalPos[1]}) > 0.17) {
                break;
            }
        }

        qpos[qpos.length - 4] = cylinderPos[0];
        qpos[qpos.length - 3] = cylinderPos[1];
        qpos[qpos.length - 2] = goalPos[0];
        qpos[qpos.length - 1] = goalPos[1];

        double[] qvel = new double[model.nv()];
        double[] dv = ctx.uniform(-0.005, 0.005, model.nv());
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] = initQvel[i] + dv[i];
        }
        for (int i = qvel.length - 4; i < qvel.length; i++) {
            qvel[i] = 0;
        }

        setState(qpos, qvel);

        return getObs();
    }

    /**
     * The {@code info} dictionary returned during {@code reset()}.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code MujocoEnv._get_reset_info}, whose default implementation
     * returns an empty dictionary.</p>
     *
     * @return the info dictionary
     */
    public Map<String, Object> getResetInfo() {
        // ★ Python parity ★ — upstream returns a *fresh* `{}` on every call.
        return new LinkedHashMap<>();
    }

    /**
     * The observation vector.
     *
     * <p>★ Python parity ★ — direct port of {@code PusherEnv._get_obs}.</p>
     *
     * @return the observation
     */
    public double[] getObs() {
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();

        double[] position = MuJoCoMath.slice(qpos, 0, 7);
        double[] velocity = MuJoCoMath.slice(qvel, 0, 7);

        return MuJoCoMath.concat(position, velocity,
                bodyCom("tips_arm"), bodyCom("object"), bodyCom("goal"));
    }

    /**
     * Apply a control and advance the simulation by {@code frameSkip} steps.
     *
     * @param ctrl the control vector
     */
    private void doSimulation(double[] ctrl) {
        if (ctrl == null || ctrl.length != model.nu()) {
            throw new IllegalArgumentException("Action dimension mismatch. Expected "
                    + model.nu() + ", found " + (ctrl == null ? "null" : ctrl.length));
        }
        data.setCtrl(ctrl);
        data.step(FRAME_SKIP);
        data.rnePostConstraint();
    }

    /**
     * Set the generalized-position and velocity vectors.
     *
     * @param qpos the generalized positions
     * @param qvel the velocities
     */
    private void setState(double[] qpos, double[] qvel) {
        data.setQpos(qpos);
        data.setQvel(qvel);
        data.forward();
    }

    /**
     * The cylinder's initial position.
     *
     * @return the {@code {x, y}} position
     */
    public double[] getCylinderPos() {
        return cylinderPos.clone();
    }

    /**
     * The goal position.
     *
     * @return the {@code {x, y}} position
     */
    public double[] getGoalPos() {
        return goalPos.clone();
    }

    /**
     * Whether the reward uses the pre-step state.
     *
     * @return {@code true} for the v4 behaviour
     */
    public boolean isRewardPreStep() {
        return rewardPreStep;
    }

    /**
     * The effective time step of one Gymnasium step.
     *
     * @return the time step in seconds
     */
    public double dt() {
        return model.timestep() * FRAME_SKIP;
    }

    /**
     * The compiled MJCF model.
     *
     * @return the model
     */
    public org.bytedeco.mujoco.MuJoCo.Model getModel() {
        return model;
    }

    /**
     * The mutable simulation state.
     *
     * @return the simulation state
     */
    public org.bytedeco.mujoco.MuJoCo.Simulation getSimulation() {
        return data;
    }

    @Override
    public DoubleBox getObservationSpace() {
        return observationSpace;
    }

    @Override
    public DoubleBox getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of(
                "render_modes", new String[]{"human", "rgb_array", "depth_array", "rgbd_tuple"},
                "render_fps", (int) Math.round(1.0 / dt())
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public EnvSpec<double[], double[]> getSpec() {
        return spec;
    }

    @Override
    public long getElapsedSteps() {
        return ctx.elapsedSteps();
    }

    @Override
    public void close() {
        if (data != null) {
            data.close();
        }
        if (model != null) {
            model.close();
        }
    }

    @Override
    public String toString() {
        return envToString();
    }
}
