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
 * HumanoidStandup-v4 / HumanoidStandup-v5 — a humanoid that has to stand up.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/humanoidstandup_v4.py}
 * and {@code gymnasium/envs/mujoco/humanoidstandup_v5.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (348,), dtype=float64) — the concatenation of
 * {@code qpos[2:]}, {@code qvel}, {@code cinert[1:]}, {@code cvel[1:]},
 * {@code qfrc_actuator[6:]} and {@code cfrc_ext[1:]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-0.4, +0.4, (17,), dtype=float32) — the 17 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = uph_cost - quad_ctrl_cost - quad_impact_cost + 1
 *   terminated = false
 * </pre>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/humanoidstandup/">Gymnasium HumanoidStandup</a>
 */
public class HumanoidStandupEnv
        implements org.bytedeco.pytorch.rl.gymnasium.core.Env<double[], double[]> {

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

    /** The weight of the "up" reward. */
    private final double uphCostWeight;

    /** The weight of the control cost. */
    private final double ctrlCostWeight;

    /** The weight of the impact cost. */
    private final double impactCostWeight;

    /** The lower bound of the impact-cost clamp. */
    private final double impactCostMin;

    /** The upper bound of the impact-cost clamp. */
    private final double impactCostMax;

    /** The scale of the initial-state perturbation. */
    private final double resetNoiseScale;

    /** Whether the leading XY position is stripped from the observation. */
    private final boolean excludeCurrentPositions;

    /** Whether the {@code cinert} block is included in the observation. */
    private final boolean includeCinert;

    /** Whether the {@code cvel} block is included in the observation. */
    private final boolean includeCvel;

    /** Whether the {@code qfrc_actuator} block is included in the observation. */
    private final boolean includeQfrcActuator;

    /** Whether the {@code cfrc_ext} block is included in the observation. */
    private final boolean includeCfrcExt;

    /**
     * Whether the v5 semantics are used.
     *
     * <p>★ Python parity ★ — v4 keeps the full inertia/velocity/force
     * blocks in the observation and returns an empty reset info, while v5
     * strips the leading entries and reports the position information.</p>
     */
    private final boolean v5;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HumanoidStandupEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 0.1, 0.5e-6, Double.NEGATIVE_INFINITY, 10.0,
                1e-2, true, true, true, true, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in the
     * observation layout (v4 keeps the full inertia/velocity/force blocks,
     * v5 strips their leading entries), in the reward weights (v4
     * hard-codes 1 / 0.1 / 5e-6 and clamps the impact cost at 10) and in
     * the reset info (v4 returns an empty dictionary).</p>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public HumanoidStandupEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec,
                1.0, 0.1, 0.5e-6, Double.NEGATIVE_INFINITY, 10.0,
                1e-2, true, true, true, true, true, v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param uphCostWeight           the weight of the "up" reward
     * @param ctrlCostWeight          the weight of the control cost
     * @param impactCostWeight        the weight of the impact cost
     * @param impactCostMin           the lower bound of the impact-cost clamp
     * @param impactCostMax           the upper bound of the impact-cost clamp
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param includeCinert           whether to include the {@code cinert} block
     * @param includeCvel             whether to include the {@code cvel} block
     * @param includeQfrcActuator     whether to include {@code qfrc_actuator}
     * @param includeCfrcExt          whether to include {@code cfrc_ext}
     */
    public HumanoidStandupEnv(String renderMode, EnvSpec<double[], double[]> spec,
                              double uphCostWeight, double ctrlCostWeight,
                              double impactCostWeight, double impactCostMin,
                              double impactCostMax, double resetNoiseScale,
                              boolean excludeCurrentPositions, boolean includeCinert,
                              boolean includeCvel, boolean includeQfrcActuator,
                              boolean includeCfrcExt) {
        this(renderMode, spec, uphCostWeight, ctrlCostWeight, impactCostWeight,
                impactCostMin, impactCostMax, resetNoiseScale, excludeCurrentPositions,
                includeCinert, includeCvel, includeQfrcActuator, includeCfrcExt, true);
    }

    /**
     * Create the environment with explicit parameters and an explicit
     * generation.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in:</p>
     * <ul>
     *   <li>the observation layout: v4 keeps the full {@code cinert},
     *       {@code cvel}, {@code qfrc_actuator} and {@code cfrc_ext}
     *       blocks (376 elements), v5 strips their leading entries
     *       (348 elements);</li>
     *   <li>the reward weights: v4 hard-codes 1 / 0.1 / 5e-6 and clamps
     *       the impact cost at 10, v5 exposes them as arguments;</li>
     *   <li>the reset info: v4 returns an empty dictionary, v5 returns
     *       the position information.</li>
     * </ul>
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param uphCostWeight           the weight of the "up" reward
     * @param ctrlCostWeight          the weight of the control cost
     * @param impactCostWeight        the weight of the impact cost
     * @param impactCostMin           the lower bound of the impact-cost clamp
     * @param impactCostMax           the upper bound of the impact-cost clamp
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param includeCinert           whether to include the {@code cinert} block
     * @param includeCvel             whether to include the {@code cvel} block
     * @param includeQfrcActuator     whether to include {@code qfrc_actuator}
     * @param includeCfrcExt          whether to include {@code cfrc_ext}
     * @param v5                      whether the v5 semantics are used
     */
    public HumanoidStandupEnv(String renderMode, EnvSpec<double[], double[]> spec,
                              double uphCostWeight, double ctrlCostWeight,
                              double impactCostWeight, double impactCostMin,
                              double impactCostMax, double resetNoiseScale,
                              boolean excludeCurrentPositions, boolean includeCinert,
                              boolean includeCvel, boolean includeQfrcActuator,
                              boolean includeCfrcExt, boolean v5) {
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new EnvContext();
        this.uphCostWeight = uphCostWeight;
        this.ctrlCostWeight = ctrlCostWeight;
        this.impactCostWeight = impactCostWeight;
        this.impactCostMin = impactCostMin;
        this.impactCostMax = impactCostMax;
        this.resetNoiseScale = resetNoiseScale;
        this.excludeCurrentPositions = excludeCurrentPositions;
        this.includeCinert = includeCinert;
        this.includeCvel = includeCvel;
        this.includeQfrcActuator = includeQfrcActuator;
        this.includeCfrcExt = includeCfrcExt;
        this.v5 = v5;

        String path = extractModel("humanoidstandup.xml");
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

        // ★ Python parity ★ — the observation size is derived from the
        //   model's actual dimensions:
        //   v4: the full blocks are kept   → 376 elements
        //   v5: the blocks lose their leading entries → 348 elements
        int obsSize = data.qpos().length + data.qvel().length;
        obsSize -= 2 * (excludeCurrentPositions ? 1 : 0);
        if (v5) {
            obsSize += (model.nbody() - 1) * 10 * (includeCinert ? 1 : 0);
            obsSize += (model.nbody() - 1) * 6 * (includeCvel ? 1 : 0);
            obsSize += (model.nv() - 6) * (includeQfrcActuator ? 1 : 0);
            obsSize += (model.nbody() - 1) * 6 * (includeCfrcExt ? 1 : 0);
        } else {
            obsSize += model.nbody() * 10 * (includeCinert ? 1 : 0);
            obsSize += model.nbody() * 6 * (includeCvel ? 1 : 0);
            obsSize += model.nv() * (includeQfrcActuator ? 1 : 0);
            obsSize += model.nbody() * 6 * (includeCfrcExt ? 1 : 0);
        }

        this.observationSpace = new DoubleBox(
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{obsSize});
    }

    /**
     * Copy an MJCF asset out of the classpath into a temporary file.
     *
     * @param modelXmlName the MJCF file name
     * @return the path of the extracted file
     */
    private static String extractModel(String modelXmlName) {
        String resource = ASSET_PATH + modelXmlName;
        try (java.io.InputStream in = HumanoidStandupEnv.class.getResourceAsStream(resource)) {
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
        doSimulation(action);

        // Python: `pos_after = self.data.qpos[2]`
        double posAfter = data.qpos()[2];

        double[] observation = getObs();
        double[] rewardTerms = getRew(posAfter, action);
        double reward = rewardTerms[0];

        Map<String, Object> info = new LinkedHashMap<>();
        if (v5) {
            info.put("x_position", data.qpos()[0]);
            info.put("y_position", data.qpos()[1]);
            info.put("z_distance_from_origin", data.qpos()[2] - initQpos[2]);
            info.put("tendon_length", data.tenLength());
            info.put("tendon_velocity", data.tenVelocity());
            info.put("reward_linup", rewardTerms[1]);
            info.put("reward_quadctrl", -rewardTerms[2]);
            info.put("reward_impact", -rewardTerms[3]);
        } else {
            // ★ Python parity (v4) — only the three reward terms are
            //   reported, the position information is not.
            info.put("reward_linup", rewardTerms[1]);
            info.put("reward_quadctrl", -rewardTerms[2]);
            info.put("reward_impact", -rewardTerms[3]);
        }

        return new StepResult<>(observation, reward, false, false, info);
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code HumanoidStandupEnv._get_rew}.</p>
     *
     * @param posAfter the torso's z coordinate after the step
     * @param action   the action
     * @return the array {@code [reward, uph_cost, ctrl_cost, impact_cost]}
     */
    public double[] getRew(double posAfter, double[] action) {
        // Python: `uph_cost = self._uph_cost_weight * (pos_after - 0) / self.model.opt.timestep`
        double uphCost = uphCostWeight * (posAfter - 0) / model.timestep();

        // Python: `quad_ctrl_cost = self._ctrl_cost_weight * np.square(self.data.ctrl).sum()`
        double[] ctrl = data.ctrl();
        double quadCtrlCost = ctrlCostWeight * MuJoCoMath.sumSquares(ctrl);

        // Python: `quad_impact_cost = self._impact_cost_weight * np.square(self.data.cfrc_ext).sum()`
        double[] cfrcExt = data.cfrcExt();
        double quadImpactCost = impactCostWeight * MuJoCoMath.sumSquares(cfrcExt);
        quadImpactCost = Math.max(impactCostMin, Math.min(impactCostMax, quadImpactCost));

        double reward = uphCost - quadCtrlCost - quadImpactCost + 1;

        return new double[]{reward, uphCost, quadCtrlCost, quadImpactCost};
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
     * <p>★ Python parity ★ — direct port of
     * {@code HumanoidStandupEnv.reset_model}:</p>
     *
     * <pre>{@code
     * c = 0.01
     * self.set_state(
     *     self.init_qpos + self.np_random.uniform(low=-c, high=c, size=self.model.nq),
     *     self.init_qvel + self.np_random.uniform(low=-c, high=c, size=self.model.nv),
     * )
     * return self._get_obs()
     * }</pre>
     *
     * @return the observation after the reset
     */
    public double[] resetModel() {
        // Python: `qpos = self.init_qpos + self.np_random.uniform(low=-s, high=s, size=nq)`
        double[] qpos = initQpos.clone();
        double[] dqpos = ctx.uniform(-resetNoiseScale, resetNoiseScale, model.nq());
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += dqpos[i];
        }

        // Python: `qvel = self.init_qvel + self.np_random.uniform(low=-s, high=s, size=nv)`
        double[] qvel = initQvel.clone();
        double[] dqvel = ctx.uniform(-resetNoiseScale, resetNoiseScale, model.nv());
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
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
        return resetInfo();
    }

    /**
     * The observation vector.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code HumanoidStandupEnv._get_obs}.</p>
     *
     * @return the observation
     */
    public double[] getObs() {
        double[] position = data.qpos();
        double[] velocity = data.qvel();

        double[] pos = excludeCurrentPositions
                ? MuJoCoMath.slice(position, 2, position.length)
                : position;

        // ★ Python parity ★ —
        //   v4: `data.cinert.flat`, `data.cvel.flat`,
        //       `data.qfrc_actuator.flat`, `data.cfrc_ext.flat`
        //   v5: `self.data.cinert[1:].flatten()`, `self.data.cvel[1:].flatten()`,
        //       `self.data.qfrc_actuator[6:].flatten()`,
        //       `self.data.cfrc_ext[1:].flatten()`
        double[] comInertia;
        double[] comVelocity;
        double[] actuatorForces;
        double[] externalContactForces;
        if (v5) {
            comInertia = includeCinert
                    ? MuJoCoMath.slice(data.cinert(), 10, data.cinert().length)
                    : new double[0];
            comVelocity = includeCvel
                    ? MuJoCoMath.slice(data.cvel(), 6, data.cvel().length)
                    : new double[0];
            actuatorForces = includeQfrcActuator
                    ? MuJoCoMath.slice(data.qfrcActuator(), 6, data.qfrcActuator().length)
                    : new double[0];
            externalContactForces = includeCfrcExt
                    ? MuJoCoMath.slice(data.cfrcExt(), 6, data.cfrcExt().length)
                    : new double[0];
        } else {
            comInertia = includeCinert ? data.cinert() : new double[0];
            comVelocity = includeCvel ? data.cvel() : new double[0];
            actuatorForces = includeQfrcActuator ? data.qfrcActuator() : new double[0];
            externalContactForces = includeCfrcExt ? data.cfrcExt() : new double[0];
        }

        return MuJoCoMath.concat(pos, velocity, comInertia, comVelocity,
                actuatorForces, externalContactForces);
    }

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * <p>★ Python parity ★ — v5 returns a non-empty dictionary.</p>
     *
     * @return the info
     */
    protected Map<String, Object> resetInfo() {
        // ★ Python parity ★ — v4 returns an empty dictionary, v5 returns
        //   the position information.
        if (!v5) {
            return new LinkedHashMap<>();
        }
        Map<String, Object> info = new LinkedHashMap<>();
        double[] qpos = data.qpos();
        info.put("x_position", qpos[0]);
        info.put("y_position", qpos[1]);
        info.put("z_distance_from_origin", qpos[2] - initQpos[2]);
        info.put("tendon_length", data.tenLength());
        info.put("tendon_velocity", data.tenVelocity());
        return info;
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
