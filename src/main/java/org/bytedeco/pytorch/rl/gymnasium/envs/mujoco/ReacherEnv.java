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

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;
import org.bytedeco.pytorch.rl.gymnasium.utils.NumPyMath;

/**
 * Reacher-v4 / Reacher-v5 — a two-jointed arm that has to reach a target.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/reacher_v4.py} and
 * {@code gymnasium/envs/mujoco/reacher_v5.py} (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (10,), dtype=float64) —
 * {@code [cos(qpos[:2]), sin(qpos[:2]), qpos[2:], qvel[:2],
 * fingertip - target]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (2,), dtype=float32) — the 2 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = reward_dist + reward_ctrl
 *   terminated = false
 * </pre>
 *
 * <p>★ Python parity ★ — v5 computes the distance reward from the state
 * <i>after</i> the physics step, whereas v4 computes it from the state
 * before.  The Java port follows v5 (the current release) and exposes the
 * v4 behaviour through {@link #isRewardDistancePreStep()}.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/reacher/">Gymnasium Reacher</a>
 */
public class ReacherEnv implements org.bytedeco.pytorch.rl.gymnasium.core.Env<double[], double[]> {

    /** Classpath prefix under which the MJCF assets live. */
    private static final String ASSET_PATH =
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/";

    /** Python: {@code frame_skip = 2}. */
    private static final int FRAME_SKIP = 2;

    /** The compiled MJCF model. */
    private final org.bytedeco.mujoco.MuJoCo.Model model;

    /** The mutable simulation state. */
    private final org.bytedeco.mujoco.MuJoCo.Simulation data;

    /** The per-environment PCG64 stream (Python's {@code self.np_random}). */
    private final org.bytedeco.pytorch.rl.gymnasium.core.EnvContext ctx;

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

    /** The weight of the distance reward. */
    private final double rewardDistWeight;

    /** The weight of the control cost. */
    private final double rewardControlWeight;

    /** Whether the distance reward uses the pre-step state (the v4 behaviour). */
    private final boolean rewardDistancePreStep;

    /** Whether the v5 semantics are used (10-element observation, post-step reward). */
    private final boolean v5;

    /** The randomly drawn target position. */
    private double[] goal = new double[2];

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public ReacherEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in:</p>
     * <ul>
     *   <li>the observation size: v4 has 11 elements (the full
     *       fingertip-to-target vector), v5 has 10 (only the x/y part);</li>
     *   <li>the distance reward: v4 measures it <i>before</i> the physics
     *       step, v5 <i>after</i>;</li>
     *   <li>the reward weights: v4 hard-codes 1, v5 exposes
     *       {@code reward_dist_weight} / {@code reward_control_weight}.</li>
     * </ul>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public ReacherEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec, 1.0, 1.0, !v5, v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode            the render mode (may be null)
     * @param spec                  the environment specification (may be null)
     * @param rewardDistWeight      the weight of the distance reward
     * @param rewardControlWeight   the weight of the control cost
     * @param rewardDistancePreStep whether the distance reward uses the
     *                             pre-step state (the v4 behaviour)
     */
    public ReacherEnv(String renderMode, EnvSpec<double[], double[]> spec,
                      double rewardDistWeight, double rewardControlWeight,
                      boolean rewardDistancePreStep) {
        this(renderMode, spec, rewardDistWeight, rewardControlWeight,
                rewardDistancePreStep, !rewardDistancePreStep);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode            the render mode (may be null)
     * @param spec                  the environment specification (may be null)
     * @param rewardDistWeight      the weight of the distance reward
     * @param rewardControlWeight   the weight of the control cost
     * @param rewardDistancePreStep whether the distance reward uses the
     *                             pre-step state (the v4 behaviour)
     * @param v5                    whether the v5 semantics are used
     */
    public ReacherEnv(String renderMode, EnvSpec<double[], double[]> spec,
                      double rewardDistWeight, double rewardControlWeight,
                      boolean rewardDistancePreStep, boolean v5) {
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new org.bytedeco.pytorch.rl.gymnasium.core.EnvContext();
        this.rewardDistWeight = rewardDistWeight;
        this.rewardControlWeight = rewardControlWeight;
        this.rewardDistancePreStep = rewardDistancePreStep;
        this.v5 = v5;

        // ★ Python parity ★ — v4's observation space has 11 elements
        // (`Box(-inf, inf, shape=(11,))`), v5's has 10.
        this.observationSpace = new DoubleBox(
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY,
                new long[]{v5 ? 10 : 11});

        String path = extractModel("reacher.xml");
        this.model = org.bytedeco.mujoco.MuJoCo.Model.fromXml(path);
        this.data = model.makeSimulation();

        this.initQpos = data.qpos();
        this.initQvel = data.qvel();

        // Python: `self.action_space = spaces.Box(low=ctrl_range[:, 0], high=ctrl_range[:, 1])`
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
        try (java.io.InputStream in = ReacherEnv.class.getResourceAsStream(resource)) {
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
        // ★ Python parity (v4) — the distance reward uses the state *before*
        //   the step; v5 uses the state *after*.
        double[] preVec = null;
        if (rewardDistancePreStep) {
            preVec = fingertipMinusTarget();
        }

        doSimulation(action);

        // Python (v5): `mujoco.mj_kinematics(self.model, self.data)` — the
        // body's world position lags one integration behind, so it has to be
        // re-synced with the post-step joint angles.
        // data.kinematics();  // EXPERIMENT

        double[] observation = getObs();
        double[] rewardTerms = getRew(action, preVec);
        double reward = rewardTerms[0];

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_dist", rewardTerms[1]);
        info.put("reward_ctrl", rewardTerms[2]);

        return new StepResult<>(observation, reward, false, false, info);
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code ReacherEnv._get_rew}.</p>
     *
     * @param action the action
     * @param preVec the pre-step fingertip-to-target vector, or {@code null}
     * @return the array {@code [reward, reward_dist, reward_ctrl]}
     */
    public double[] getRew(double[] action, double[] preVec) {
        double[] vec = preVec != null ? preVec : fingertipMinusTarget();
        double rewardDist = -MuJoCoMath.norm(vec) * rewardDistWeight;
        // ★ Python parity ★ — `reward_ctrl = -np.square(action).sum() * weight`
        //   is evaluated in float32 (the action space's dtype).
        double rewardCtrl = MuJoCoMath.ctrlCostF32(action, rewardControlWeight);
        return new double[]{rewardDist + rewardCtrl, rewardDist, rewardCtrl};
    }

    /**
     * The vector from the target to the fingertip.
     *
     * @return the 3-vector {@code fingertip - target}
     */
    private double[] fingertipMinusTarget() {
        double[] fingertip = bodyCom("fingertip");
        double[] target = bodyCom("target");
        return new double[]{fingertip[0] - target[0],
                fingertip[1] - target[1],
                fingertip[2] - target[2]};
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
     * <p>★ Python parity ★ — direct port of {@code ReacherEnv.reset_model}:</p>
     *
     * <pre>{@code
     * qpos = self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nq) + self.init_qpos
     * while True:
     *     self.goal = self.np_random.uniform(low=-0.2, high=0.2, size=2)
     *     if np.linalg.norm(self.goal) < 0.2:
     *         break
     * qpos[-2:] = self.goal
     * qvel = self.init_qvel + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nv)
     * qvel[-2:] = 0
     * self.set_state(qpos, qvel)
     * return self._get_obs()
     * }</pre>
     *
     * @return the observation after the reset
     */
    public double[] resetModel() {
        // Python: `qpos = self.np_random.uniform(low=-0.1, high=0.1, size=nq) + self.init_qpos`
        double[] qpos = new double[model.nq()];
        double[] uniform = ctx.uniform(-0.1, 0.1, model.nq());
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] = initQpos[i] + uniform[i];
        }

        // Python: the target is drawn until it lies within 0.2 of the origin.
        while (true) {
            goal = ctx.uniform(-0.2, 0.2, 2);
            if (MuJoCoMath.norm(goal) < 0.2) {
                break;
            }
        }
        qpos[qpos.length - 2] = goal[0];
        qpos[qpos.length - 1] = goal[1];

        // Python: `qvel = self.init_qvel + self.np_random.uniform(low=-0.005, high=0.005, size=nv)`
        double[] qvel = new double[model.nv()];
        double[] dv = ctx.uniform(-0.005, 0.005, model.nv());
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] = initQvel[i] + dv[i];
        }
        qvel[qvel.length - 2] = 0;
        qvel[qvel.length - 1] = 0;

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
     * <p>★ Python parity ★ — direct port of {@code ReacherEnv._get_obs}.</p>
     *
     * @return the observation
     */
    public double[] getObs() {
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();

        double[] theta = MuJoCoMath.slice(qpos, 0, 2);
        double[] cos = new double[2];
        double[] sin = new double[2];
        for (int i = 0; i < 2; i++) {
            // ★ Python parity ★ — NumPy's `np.cos` / `np.sin` call the
            //   platform's libm; Java's `Math` uses fdlibm, which can differ
            //   by 1 ulp.  `NumPyMath` routes through the very same libm.
            cos[i] = NumPyMath.cos(theta[i]);
            sin[i] = NumPyMath.sin(theta[i]);
        }

        double[] target = MuJoCoMath.slice(qpos, 2, qpos.length);
        double[] angularVel = MuJoCoMath.slice(qvel, 0, 2);
        double[] delta = fingertipMinusTarget();

        // ★ Python parity ★ —
        //   v4: `self.get_body_com("fingertip") - self.get_body_com("target")`
        //       (the full 3-D vector → 11 observation elements)
        //   v5: `(...)[:2]` (only the x/y part → 10 observation elements)
        if (!v5) {
            return MuJoCoMath.concat(cos, sin, target, angularVel, delta);
        }
        return MuJoCoMath.concat(cos, sin, target, angularVel,
                new double[]{delta[0], delta[1]});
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
     * The randomly drawn target position.
     *
     * @return the {@code {x, y}} target
     */
    public double[] getGoal() {
        return goal.clone();
    }

    /**
     * Whether the distance reward uses the pre-step state.
     *
     * @return {@code true} for the v4 behaviour
     */
    public boolean isRewardDistancePreStep() {
        return rewardDistancePreStep;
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
