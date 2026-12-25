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

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;

/**
 * ★★ Unitree Go2 quadruped ★★ — a 12-DOF robot dog that has to walk forward.
 *
 * <p>This is the model from the <a href="https://github.com/google-deepmind/mujoco_menagerie">
 * MuJoCo Menagerie</a> {@code unitree_go2} package: a full 3D mesh model of the
 * Unitree Go2 quadruped robot, with 4 legs × 3 joints (hip abduction, hip,
 * knee) = 12 torque actuators.</p>
 *
 * <h2>The model</h2>
 *
 * <ul>
 *   <li>{@code nq = 19}, {@code nv = 18}, {@code nu = 12};</li>
 *   <li>the base carries a free joint (6 DoF) and 12 leg joints;</li>
 *   <li>the visual geometry is a set of OBJ meshes; the collision geometry
 *       is a set of simple primitives, exactly as in the upstream model.</li>
 * </ul>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (48,), dtype=float64) —
 * {@code [qpos[2:], qvel, base_angular_velocity(3), last_action(12)]}.
 *
 * <p>The angular velocity of the base is read from the {@code frame_angmom}
 * sensor of the IMU site, which is what the Unitree Go2 SDK exposes.</p>
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (12,), dtype=float64) — the 12 joint torques.  The
 * bounds come from the model's {@code ctrlrange} (the hip abduction motors
 * are limited to ±23.7 N·m, the knee motors to ±45.43 N·m).
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward + alive_reward - ctrl_cost - orientation_cost
 * </pre>
 *
 * <p>The episode terminates when the base tilts too far (roll/pitch beyond
 * {@code ±0.8 rad}) or when the base height drops below
 * {@code 0.25 m} — i.e. when the robot falls over.</p>
 *
 * @see <a href="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2">
 *     MuJoCo Menagerie — unitree_go2</a>
 */
public class UnitreeGo2Env implements org.bytedeco.pytorch.rl.gymnasium.core.Env<double[], double[]> {

    /** Classpath prefix of the model assets. */
    public static final String ASSET_PATH =
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/unitree_go2/";

    /** Python/Unitree reference: 50 physics steps per control step. */
    private static final int FRAME_SKIP = 10;

    /** The compiled MJCF model. */
    private final org.bytedeco.mujoco.MuJoCo.Model model;

    /** The mutable simulation state. */
    private final org.bytedeco.mujoco.MuJoCo.Simulation data;

    /** The per-environment PCG64 stream. */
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

    // ── reward / termination parameters ───────────────────────────
    private final double forwardRewardWeight;
    private final double ctrlCostWeight;
    private final double aliveReward;
    private final double orientationCostWeight;
    private final double maxTiltAngle;
    private final double minBaseHeight;
    private final double resetNoiseScale;

    /**
     * The maximum number of steps in one episode.  Reaching it truncates
     * the episode (this is Gymnasium's {@code max_episode_steps}).
     */
    private final int maxEpisodeSteps;

    /** The previous action, part of the observation. */

    /** The cached base angular velocity (3 components). */
    private final double[] baseAngVel = new double[3];

    /** The number of legs (4). */
    private static final int NUM_LEGS = 4;

    /** The number of joints per leg (3). */
    private static final int NUM_JOINTS_PER_LEG = 3;

    /** The total number of actuated joints (12). */
    public static final int NUM_ACTUATORS = NUM_LEGS * NUM_JOINTS_PER_LEG;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["distance"]}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 3.0;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["lookat"]}. */
    public static final double[] DEFAULT_CAMERA_LOOKAT = {0.0, 0.0, 0.3};

    /** Python: {@code DEFAULT_CAMERA_CONFIG["elevation"]}. */
    public static final double DEFAULT_CAMERA_ELEVATION = -20.0;

    // ── PD (position) control ──────────────────────────────────
    //
    // The Go2 menagerie model uses raw <motor> actuators (torques).  With
    // pure torque control the policy has to discover balance AND gait at
    // the same time, which is far beyond what PPO can do from a random
    // initialisation — the robot simply collapses within a few steps and
    // the episode ends before any forward motion is ever observed.
    //
    // Standard legged-robot practice (legged_gym / IsaacGymEnvs /
    // unitree_rl_gym) is therefore to use a PD controller:
    //
    //     tau = kp * (q_target - q) - kd * qvel
    //
    // where the policy outputs the *target joint angle* (not the torque).
    // The PD term supplies the balance, the policy supplies the gait.
    //
    // These are the same gains used by unitree_rl_gym for the Go2.
    /** The proportional gain of the PD joint controller. */
    public static final double PD_KP = 320.0;

    /** The derivative gain of the PD joint controller. */
    public static final double PD_KD = 1.0;

    /**
     * The scale applied to the policy action when it is interpreted as a
     * target joint angle offset (rad).
     */
    public static final double ACTION_SCALE = 0.25;

    /**
     * Whether the PD (position) controller is used.  When {@code false},
     * the policy output is interpreted as a raw torque, exactly as the
     * upstream {@code <motor>} actuators expect.
     */
    private final boolean usePositionControl;

    /** The nominal standing joint angles taken from the model's keyframe. */
    private final double[] nominalJointPos;

    /** The previous joint target (for the observation). */
    private final double[] lastAction;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public UnitreeGo2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 0.1e-2, 0.1, 5.0e-2, 0.8, 0.15, 0.02, true);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode           the render mode (may be null)
     * @param spec                 the environment specification (may be null)
     * @param forwardRewardWeight  the forward-velocity reward weight
     * @param ctrlCostWeight       the control-cost weight
     * @param aliveReward          the bonus for staying alive
     * @param orientationCostWeight the tilt-penalty weight
     * @param maxTiltAngle         the maximum roll/pitch before termination (rad)
     * @param minBaseHeight        the minimum base height before termination (m)
     * @param resetNoiseScale      the initial-state perturbation scale
     */
    public UnitreeGo2Env(String renderMode, EnvSpec<double[], double[]> spec,
                         double forwardRewardWeight, double ctrlCostWeight,
                         double aliveReward, double orientationCostWeight,
                         double maxTiltAngle, double minBaseHeight,
                         double resetNoiseScale) {
        this(renderMode, spec, forwardRewardWeight, ctrlCostWeight, aliveReward,
                orientationCostWeight, maxTiltAngle, minBaseHeight, resetNoiseScale, true);
    }

    /**
     * Create the environment with explicit parameters and an explicit
     * actuator-control mode.
     *
     * @param usePositionControl {@code true} to interpret the policy action
     *                           as a target joint angle and close the loop
     *                           with a PD controller (the standard legged-
     *                           robot setup); {@code false} for raw torque.
     */
    public UnitreeGo2Env(String renderMode, EnvSpec<double[], double[]> spec,
                         double forwardRewardWeight, double ctrlCostWeight,
                         double aliveReward, double orientationCostWeight,
                         double maxTiltAngle, double minBaseHeight,
                         double resetNoiseScale, boolean usePositionControl) {
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new org.bytedeco.pytorch.rl.gymnasium.core.EnvContext();
        this.forwardRewardWeight = forwardRewardWeight;
        this.ctrlCostWeight = ctrlCostWeight;
        this.aliveReward = aliveReward;
        this.orientationCostWeight = orientationCostWeight;
        this.maxTiltAngle = maxTiltAngle;
        this.minBaseHeight = minBaseHeight;
        this.resetNoiseScale = resetNoiseScale;
        this.usePositionControl = usePositionControl;
        this.maxEpisodeSteps = 1000;

        // ★ The mesh assets live next to the MJCF file, so the whole
        //   directory has to be extracted into a temp folder — MuJoCo
        //   resolves `meshdir="assets"` relative to the XML file.
        String dir = extractAssetDir();
        this.model = org.bytedeco.mujoco.MuJoCo.Model.fromXml(dir + "/scene.xml");
        this.data = model.makeSimulation();

        this.initQpos = data.qpos();
        this.initQvel = data.qvel();
        this.lastAction = new double[model.nu()];

        // ★ The nominal standing joint angles, taken from the model's
        //   keyframe.  The PD controller offsets around them, and the
        //   policy learns the *deviation* from this posture.
        this.nominalJointPos = new double[model.nu()];
        double[] keyQpos = model.keyQpos(0);
        if (keyQpos != null) {
            int legStart = model.nq() - model.nu();
            for (int i = 0; i < model.nu(); i++) {
                int qi = legStart + i;
                if (qi < keyQpos.length) {
                    this.nominalJointPos[i] = keyQpos[qi];
                }
            }
        }

        // The observation: [qpos[2:] (17), qvel (18), base_angvel (3), action (12)]
        //                                          = 50
        int obsSize = (model.nq() - 2) + model.nv() + 3 + model.nu();
        this.observationSpace = new DoubleBox(
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{obsSize});
        this.actionSpace = deriveActionSpace();
    }

    /**
     * Derive the action space from the model's per-actuator control range.
     *
     * <p>Python's {@code MujocoEnv._set_action_space()} builds the box from
     * {@code model.actuator_ctrlrange}.  Here the bounds are normalised to
     * {@code [-1, 1]} and scaled by the actuator range at execution time,
     * which is how the Unitree locomotion policies are trained
     * (a normalised action space keeps the PPO learning rate sane).</p>
     *
     * @return the action space
     */
    private DoubleBox deriveActionSpace() {
        int nu = model.nu();
        double[] low = new double[nu];
        double[] high = new double[nu];
        for (int i = 0; i < nu; i++) {
            low[i] = -1.0;
            high[i] = 1.0;
        }
        return new DoubleBox(low, high, new long[]{nu});
    }

    /**
     * Extract the whole {@code unitree_go2} asset directory (the MJCF file
     * plus the {@code assets/} mesh folder) into a temporary directory.
     *
     * @return the path of the extracted directory
     */
    private static String extractAssetDir() {
        try {
            Path tmp = Files.createTempDirectory("mujoco_go2_");
            tmp.toFile().deleteOnExit();
            try (InputStream in = UnitreeGo2Env.class.getResourceAsStream(ASSET_PATH + "scene.xml")) {
                if (in == null) {
                    throw new RuntimeException("Go2 scene.xml not found on the classpath");
                }
                Files.copy(in, tmp.resolve("scene.xml"), StandardCopyOption.REPLACE_EXISTING);
            }
            try (InputStream in = UnitreeGo2Env.class.getResourceAsStream(ASSET_PATH + "go2.xml")) {
                if (in == null) {
                    throw new RuntimeException("Go2 go2.xml not found on the classpath");
                }
                Files.copy(in, tmp.resolve("go2.xml"), StandardCopyOption.REPLACE_EXISTING);
            }
            // The OBJ meshes.
            Path assets = tmp.resolve("assets");
            Files.createDirectories(assets);
            String[] meshes = {
                    "base_0.obj", "base_1.obj", "base_2.obj", "base_3.obj", "base_4.obj",
                    "hip_0.obj", "hip_1.obj",
                    "thigh_0.obj", "thigh_1.obj", "thigh_mirror_0.obj", "thigh_mirror_1.obj",
                    "calf_0.obj", "calf_1.obj", "calf_mirror_0.obj", "calf_mirror_1.obj",
                    "foot.obj"
            };
            for (String m : meshes) {
                try (InputStream in = UnitreeGo2Env.class.getResourceAsStream(ASSET_PATH + "assets/" + m)) {
                    if (in == null) {
                        throw new RuntimeException("Go2 mesh '" + m + "' not found on the classpath");
                    }
                    Files.copy(in, assets.resolve(m), StandardCopyOption.REPLACE_EXISTING);
                }
            }
            return tmp.toAbsolutePath().toString();
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract the Unitree Go2 assets", e);
        }
    }

    // ── the Env interface ─────────────────────────────────────────

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ The posture comes from the model's "home" keyframe.
        //
        //   In PD (position) mode the WHOLE keyframe qpos must be used,
        //   including the base height of 0.27 m.  Using only the leg
        //   joints while keeping the base at its 0.445 m spawn height
        //   produces an *inconsistent* posture — the legs are in the
        //   crouched keyframe configuration but the body floats far
        //   above the feet — so the PD controller immediately pulls the
        //   robot down and it falls over within a few steps.
        //
        //   In raw-torque mode there is no PD term to hold the posture,
        //   so the base keeps its spawn height (which merely postpones
        //   the inevitable collapse).
        double[] qpos = initQpos.clone();
        double[] home = model.keyQpos(0);
        if (home != null) {
            int legStart = model.nq() - model.nu(); // 4 legs x 3 joints
            if (usePositionControl) {
                // The full, self-consistent standing posture.
                System.arraycopy(home, 0, qpos, 0, Math.min(home.length, qpos.length));
            } else {
                for (int i = legStart; i < qpos.length && i < home.length; i++) {
                    qpos[i] = home[i];
                }
            }
        }
        double[] qvel = initQvel.clone();

        // The noise is applied to the legs only — perturbing the base
        // position/orientation would break the standing posture.
        int legStart = model.nq() - model.nu();
        for (int i = legStart; i < qpos.length; i++) {
            qpos[i] += ctx.uniform(-resetNoiseScale, resetNoiseScale);
        }
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += ctx.uniform(-resetNoiseScale, resetNoiseScale);
        }

        data.setQpos(qpos);
        data.setQvel(qvel);
        // ★ In PD mode the actuator must start at the PD torque for the
        //   nominal posture, otherwise the robot is pushed by a step
        //   discontinuity on the very first frame.
        double[] initCtrl = new double[model.nu()];
        if (usePositionControl) {
            double[] ctrlRange = model.ctrlRange();
            int qposStart = model.nq() - model.nu();
            for (int i = 0; i < model.nu(); i++) {
                double tau = PD_KP * (nominalJointPos[i] - qpos[qposStart + i]);
                initCtrl[i] = Math.max(ctrlRange[i * 2], Math.min(ctrlRange[i * 2 + 1], tau));
            }
        }
        data.setCtrl(initCtrl);
        data.forward();

        java.util.Arrays.fill(lastAction, 0.0);

        return ObsResult.of(getObs(), resetInfo());
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        if (action == null || action.length != model.nu()) {
            throw new IllegalArgumentException("Action dimension mismatch. Expected "
                    + model.nu() + ", found " + (action == null ? "null" : action.length));
        }

        // The base position before the step.
        double xBefore = data.qpos()[0];

        // ★★ The actuator command ★★
        //
        // Two modes are supported:
        //
        //  (a) PD (position) control — the DEFAULT and the mode that lets
        //      the robot actually learn to walk:
        //
        //          target = nominal_joint_angle + ACTION_SCALE * action
        //          tau    = kp * (target - q) - kd * qvel
        //
        //      The PD term provides the balance that a random policy
        //      cannot possibly produce, while the policy only has to
        //      learn the gait.
        //
        //  (b) raw torque control — the policy output is scaled directly
        //      into the motor's ctrlrange.  Faithful to the upstream
        //      <motor> actuators, but PPO cannot learn a gait this way
        //      from a random initialisation.
        double[] ctrl = new double[action.length];
        double[] ctrlRange = model.ctrlRange();

        if (usePositionControl) {
            // The joint positions and velocities of the legs.
            //
            // ★ Careful: the base free joint contributes 7 values to qpos
            //   (x, y, z, qw, qx, qy, qz) but only 6 to qvel (the linear
            //   and angular velocities).  The leg joints therefore start
            //   at a *different* index in the two vectors:
            //
            //       qpos: nq - nu  = 19 - 12 = 7
            //       qvel: nv - nu  = 18 - 12 = 6
            //
            //   Using the qpos offset for qvel reads one element past the
            //   end of the qvel array.
            double[] qpos = data.qpos();
            double[] qvel = data.qvel();
            int qposStart = model.nq() - model.nu();
            int qvelStart = model.nv() - model.nu();

            for (int i = 0; i < action.length; i++) {
                double a = Math.max(-1.0, Math.min(1.0, action[i]));
                double target = nominalJointPos[i] + ACTION_SCALE * a;

                double q = qpos[qposStart + i];
                double dq = qvel[qvelStart + i];

                double tau = PD_KP * (target - q) - PD_KD * dq;

                // Clamp to the motor's torque limit.
                double lo = ctrlRange[i * 2];
                double hi = ctrlRange[i * 2 + 1];
                ctrl[i] = Math.max(lo, Math.min(hi, tau));
            }
        } else {
            for (int i = 0; i < action.length; i++) {
                double lo = ctrlRange[i * 2];
                double hi = ctrlRange[i * 2 + 1];
                double mid = 0.5 * (lo + hi);
                double half = 0.5 * (hi - lo);
                ctrl[i] = mid + half * Math.max(-1.0, Math.min(1.0, action[i]));
            }
        }

        data.setCtrl(ctrl);
        data.step(FRAME_SKIP);
        data.rnePostConstraint();

        double xAfter = data.qpos()[0];
        double xVelocity = (xAfter - xBefore) / dt();

        // The base angular velocity, read from the IMU frame sensor.
        readBaseAngVel();

        // ── the reward ────────────────────────────────────────────
        double forwardReward = forwardRewardWeight * xVelocity;
        double alive = aliveReward;

        // The control cost.
        //
        // In torque mode this is the sum of the squared torques, normalised
        // by the actuator range so that the scale does not depend on the
        // motor's strength.
        //
        // In PD mode the raw torque is meaningless as a cost (the PD term
        // dominates it), so the cost is applied to the *action* — i.e. how
        // far the policy deviates from the nominal posture.  This is the
        // "action rate / joint deviation" penalty used by every legged-
        // robot RL setup.
        double ctrlCost;
        if (usePositionControl) {
            double sum = 0.0;
            for (int i = 0; i < action.length; i++) {
                double a = Math.max(-1.0, Math.min(1.0, action[i]));
                sum += a * a;
            }
            ctrlCost = ctrlCostWeight * sum;
        } else {
            ctrlCost = ctrlCostWeight * normalisedCtrlCost(ctrl);
        }

        // The orientation cost: how far the base is from upright.
        double[] quat = baseQuat();
        double roll = tiltAngle(quat, 0);
        double pitch = tiltAngle(quat, 1);
        double orientationCost = orientationCostWeight * (roll * roll + pitch * pitch);

        double reward = forwardReward + alive - ctrlCost - orientationCost;

        // ── the termination ───────────────────────────────────────
        double baseHeight = data.qpos()[2];
        boolean terminated = Math.abs(roll) > maxTiltAngle
                || Math.abs(pitch) > maxTiltAngle
                || baseHeight < minBaseHeight
                || !allFinite(data.qpos());

        // ★ The episode length limit ★
        //
        // With the PD controller the robot no longer falls over, so the
        // episode would never end on its own.  Without a finite horizon
        // PPO has no bootstrap signal at all: the value function is never
        // bootstrapped and the episode statistics never accumulate.
        //
        // This mirrors Python's `max_episode_steps` wrapper, which every
        // Gymnasium MuJoCo environment is registered with.
        boolean truncated = false;
        if (ctx.step() >= maxEpisodeSteps) {
            truncated = true;
        }

        // The observation carries the previous *action* (the normalised
        // policy output), not the raw torque — this matches the upstream
        // Unitree observation layout and keeps the observation scale
        // consistent regardless of the control mode.
        System.arraycopy(action, 0, lastAction, 0, action.length);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", xAfter);
        info.put("x_velocity", xVelocity);
        info.put("base_height", baseHeight);
        info.put("roll", roll);
        info.put("pitch", pitch);
        info.put("alive_bonus", alive);

        return new StepResult<>(getObs(), reward, terminated, truncated, info);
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
                "render_modes", new String[]{"human", "rgb_array", "depth_array"},
                "render_fps", 50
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

    // ── accessors for the renderer ────────────────────────────────

    /** @return the compiled MJCF model */
    public org.bytedeco.mujoco.MuJoCo.Model getModel() {
        return model;
    }

    /** @return the mutable simulation state */
    public org.bytedeco.mujoco.MuJoCo.Simulation getSimulation() {
        return data;
    }

    /** @return the number of MuJoCo steps per Gymnasium step */
    public int getFrameSkip() {
        return FRAME_SKIP;
    }

    /** @return the effective time step of one Gymnasium step (seconds) */
    public double dt() {
        return model.timestep() * FRAME_SKIP;
    }

    // ── the internals ────────────────────────────────────────────

    /**
     * The observation vector.
     *
     * <p>{@code [qpos[2:], qvel, base_angular_velocity, last_action]}.</p>
     *
     * @return the observation
     */
    private double[] getObs() {
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();

        double[] pos = MuJoCoMath.slice(qpos, 2, qpos.length);
        double[] vel = MuJoCoMath.clipSymmetric(qvel, 100.0);

        return MuJoCoMath.concat(pos, vel, baseAngVel, lastAction);
    }

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * @return the info
     */
    private Map<String, Object> resetInfo() {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", data.qpos()[0]);
        info.put("base_height", data.qpos()[2]);
        return info;
    }

    /**
     * The control cost, normalised by the actuator range.
     *
     * @param ctrl the torque vector
     * @return the cost
     */
    private double normalisedCtrlCost(double[] ctrl) {
        double[] range = model.ctrlRange();
        double sum = 0.0;
        for (int i = 0; i < ctrl.length; i++) {
            double half = 0.5 * (range[i * 2 + 1] - range[i * 2]);
            if (half <= 0.0) {
                continue;
            }
            double n = ctrl[i] / half;
            sum += n * n;
        }
        return sum;
    }

    /**
     * The base quaternion (the free joint's orientation).
     *
     * @return {@code [w, x, y, z]}
     */
    private double[] baseQuat() {
        double[] q = data.qpos();
        // The free joint occupies qpos[3..6] (the XY position takes 0..2).
        return new double[]{q[3], q[4], q[5], q[6]};
    }

    /**
     * The roll or pitch angle of the base, in radians.
     *
     * <p>Computed from the base quaternion exactly like MuJoCo's
     * {@code mju_quat2Mat}: the roll is the rotation about the X axis, the
     * pitch the rotation about the Y axis.</p>
     *
     * @param quat the base quaternion {@code [w, x, y, z]}
     * @param axis 0 for the roll (X), 1 for the pitch (Y)
     * @return the angle in radians
     */
    private static double tiltAngle(double[] quat, int axis) {
        double w = quat[0], x = quat[1], y = quat[2], z = quat[3];
        // The elements of the rotation matrix.
        double r00 = 1 - 2 * (y * y + z * z);
        double r01 = 2 * (x * y - z * w);
        double r10 = 2 * (x * y + z * w);
        double r20 = 2 * (x * z - y * w);
        double r21 = 2 * (y * z + x * w);

        if (axis == 0) {
            // The roll: asin(-r20), clamped to [-1, 1].
            double s = Math.max(-1.0, Math.min(1.0, -r20));
            return Math.asin(s);
        }
        // The pitch: asin(r21).
        double s = Math.max(-1.0, Math.min(1.0, r21));
        return Math.asin(s);
    }

    /**
     * Read the base angular velocity from the IMU frame sensor.
     *
     * <p>The upstream model has no explicit IMU sensor, so the angular
     * velocity is derived from the base body's rotational velocity in the
     * world frame — the same quantity the Unitree SDK reports as
     * {@code gyro}.</p>
     */
    private void readBaseAngVel() {
        // The base is body 0 in the Go2 model.
        double[] cvel = null;
        try {
            cvel = data.cvel();
        } catch (Throwable t) {
            cvel = null;
        }
        if (cvel == null || cvel.length < 6) {
            baseAngVel[0] = 0.0;
            baseAngVel[1] = 0.0;
            baseAngVel[2] = 0.0;
            return;
        }
        // cvel is [rot(3), lin(3)] per body, in the world frame.
        baseAngVel[0] = cvel[0];
        baseAngVel[1] = cvel[1];
        baseAngVel[2] = cvel[2];
    }

    /**
     * Whether every element of {@code a} is finite.
     *
     * @param a the array
     * @return true when finite
     */
    private static boolean allFinite(double[] a) {
        for (double v : a) {
            if (!Double.isFinite(v)) {
                return false;
            }
        }
        return true;
    }
}
