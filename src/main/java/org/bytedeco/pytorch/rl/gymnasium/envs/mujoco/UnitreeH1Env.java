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

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.mujoco.MuJoCo;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvContext;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;

/**
 * ★★ Unitree H1 humanoid ★★ — a 19-DoF bipedal robot that has to walk.
 *
 * <p>The model comes from the <a href="https://github.com/google-deepmind/mujoco_menagerie">
 * MuJoCo Menagerie</a> {@code unitree_h1} package: the full 3D mesh model of
 * the Unitree H1 humanoid (19 DoF: 5 per leg, 1 torso, 4 per arm).</p>
 *
 * <h2>The model</h2>
 *
 * <ul>
 *   <li>{@code nq = 26}, {@code nv = 25}, {@code nu = 19};</li>
 *   <li>the pelvis carries a free joint (6 DoF) and the rest are the
 *       actuated joints;</li>
 *   <li>the actuators are raw {@code <motor>} elements — the control value
 *       is a torque, so a PD controller has to close the loop (see
 *       {@link UnitreeGo2Env} for the details);</li>
 *   <li>the model has <b>no keyframe</b>, so the standing posture is the
 *       mid-point of every joint's range.</li>
 * </ul>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (63,), dtype=float64) —
 * {@code [joint_pos(19), joint_vel(19), base_angvel(3), projected_gravity(3),
 * last_action(19)]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (19,), dtype=float64) — the normalised joint-position
 * targets, which the PD controller turns into torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward + alive_reward - ctrl_cost - orientation_cost
 * </pre>
 *
 * <p>The episode terminates when the torso tilts too far (roll/pitch beyond
 * {@code ±0.6 rad}) or when the base height drops below {@code 0.5 m} —
 * i.e. when the humanoid falls over.</p>
 *
 * @see <a href="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1">
 *     MuJoCo Menagerie — unitree_h1</a>
 */
public class UnitreeH1Env implements Env<double[], double[]> {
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


    /** Classpath prefix of the model assets. */
    public static final String ASSET_PATH =
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/unitree_h1/";

    /** The number of MuJoCo steps per Gymnasium step. */
    private static final int FRAME_SKIP = 10;

    /** The proportional gain of the PD joint controller. */
    public static final double PD_KP = 320.0;

    /** The derivative gain of the PD joint controller. */
    public static final double PD_KD = 1.0;

    /**
     * The scale applied to the policy action when it is interpreted as a
     * target joint angle offset (rad).
     */
    public static final double ACTION_SCALE = 0.25;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["distance"]}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 2.4;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["lookat"]}. */
    public static final double[] DEFAULT_CAMERA_LOOKAT = {0.0, 0.0, 0.95};

    /** Python: {@code DEFAULT_CAMERA_CONFIG["elevation"]}. */
    public static final double DEFAULT_CAMERA_ELEVATION = -20.0;

    /** The compiled MJCF model. */
    private final MuJoCo.Model model;

    /** The mutable simulation state. */
    private final MuJoCo.Simulation data;

    /** The per-environment PCG64 stream. */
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

    /** The per-actuator control range, flattened {@code [lo, hi, …]}. */
    private final double[] ctrlRange;

    /** The nominal standing joint angles. */
    private final double[] nominalJointPos;

    /** The previous action, part of the observation. */
    private final double[] lastAction;

    /** The torso's angular velocity (3 components). */
    private final double[] baseAngVel = new double[3];

    /** The gravity direction in the torso frame (3 components). */
    private final double[] projectedGravity = new double[3];

    // ── reward / termination parameters ───────────────────────────
    private final double forwardRewardWeight;
    private final double ctrlCostWeight;
    private final double aliveReward;
    private final double orientationCostWeight;
    private final double maxTiltAngle;
    private final double minBaseHeight;
    private final double resetNoiseScale;

    /** The episode horizon. */
    private final int maxEpisodeSteps;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public UnitreeH1Env(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 0.1e-2, 0.1, 5.0e-2, 0.6, 0.5, 0.02);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-velocity reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param aliveReward             the bonus for staying alive
     * @param orientationCostWeight   the tilt-penalty weight
     * @param maxTiltAngle            the maximum roll/pitch before termination (rad)
     * @param minBaseHeight           the minimum base height before termination (m)
     * @param resetNoiseScale         the initial-state perturbation scale
     */
    public UnitreeH1Env(String renderMode, EnvSpec<double[], double[]> spec,
                        double forwardRewardWeight, double ctrlCostWeight,
                        double aliveReward, double orientationCostWeight,
                        double maxTiltAngle, double minBaseHeight,
                        double resetNoiseScale) {
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new EnvContext();
        this.forwardRewardWeight = forwardRewardWeight;
        this.ctrlCostWeight = ctrlCostWeight;
        this.aliveReward = aliveReward;
        this.orientationCostWeight = orientationCostWeight;
        this.maxTiltAngle = maxTiltAngle;
        this.minBaseHeight = minBaseHeight;
        this.resetNoiseScale = resetNoiseScale;
        this.maxEpisodeSteps = 1000;

        // ★ The mesh assets live next to the MJCF file, so the whole
        //   directory has to be extracted into a temp folder — MuJoCo
        //   resolves `meshdir="assets"` relative to the XML file. ★
        String dir = extractAssetDir();
        this.model = MuJoCo.Model.fromXml(dir + "/scene_lit.xml");
        this.data = model.makeSimulation();

        this.initQpos = data.qpos();
        this.initQvel = data.qvel();
        this.lastAction = new double[model.nu()];
        this.ctrlRange = model.ctrlRange();

        // ★ The nominal standing joint angles.  The H1 has no keyframe, so
        //   every joint starts at zero — that is the upright posture. ★
        this.nominalJointPos = new double[model.nu()];
        double[] keyQpos = model.keyQpos(0);
        if (keyQpos != null) {
            int start = model.nq() - model.nu();
            for (int i = 0; i < model.nu(); i++) {
                int qi = start + i;
                if (qi < keyQpos.length) {
                    this.nominalJointPos[i] = keyQpos[qi];
                }
            }
        }

        // The observation: [joint_pos(19), joint_vel(19), base_angvel(3),
        //                projected_gravity(3), last_action(19)] = 63
        int obsSize = model.nu() * 3 + 6;
        this.observationSpace = new DoubleBox(
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{obsSize});
        this.actionSpace = new DoubleBox(
                -1.0, 1.0, new long[]{model.nu()});
    }

    /**
     * Extract the whole {@code unitree_h1} asset directory into a temporary
     * directory.
     *
     * @return the path of the extracted directory
     */
    private static String extractAssetDir() {
        try {
            Path tmp = Files.createTempDirectory("mujoco_h1_");
            tmp.toFile().deleteOnExit();
            copyResource(tmp, "scene_lit.xml");
            copyResource(tmp, "scene.xml");
            copyResource(tmp, "h1.xml");

            Path assets = tmp.resolve("assets");
            Files.createDirectories(assets);
            for (String m : meshNames(tmp.resolve("h1.xml"))) {
                try (InputStream in = UnitreeH1Env.class.getResourceAsStream(
                        ASSET_PATH + "assets/" + m)) {
                    if (in == null) {
                        throw new RuntimeException("H1 mesh '" + m + "' not found on the classpath");
                    }
                    Files.copy(in, assets.resolve(m), StandardCopyOption.REPLACE_EXISTING);
                }
            }
            return tmp.toAbsolutePath().toString();
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract the Unitree H1 assets", e);
        }
    }

    /**
     * Read the {@code <mesh file="…"/>} names out of an MJCF file.
     *
     * @param xml the MJCF file
     * @return the mesh file names, in the order they appear
     */
    private static java.util.List<String> meshNames(Path xml) {
        java.util.List<String> names = new java.util.ArrayList<>();
        String text;
        try {
            text = new String(Files.readAllBytes(xml), "UTF-8");
        } catch (IOException e) {
            return names;
        }
        java.util.regex.Matcher m = java.util.regex.Pattern
                .compile("<mesh\\b[^>]*?file=\"([^\"]+)\"").matcher(text);
        while (m.find()) {
            if (!names.contains(m.group(1))) {
                names.add(m.group(1));
            }
        }
        return names;
    }

    /**
     * Copy one classpath resource into the extracted directory.
     *
     * @param dir  the target directory
     * @param name the resource file name
     */
    private static void copyResource(Path dir, String name) {
        try (InputStream in = UnitreeH1Env.class.getResourceAsStream(ASSET_PATH + name)) {
            if (in == null) {
                throw new RuntimeException("H1 asset '" + name + "' not found on the classpath");
            }
            Files.copy(in, dir.resolve(name), StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract the H1 asset '" + name + "'", e);
        }
    }

    // ── the Env interface ─────────────────────────────────────────

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        double[] qpos = initQpos.clone();
        double[] home = model.keyQpos(0);
        if (home != null) {
            System.arraycopy(home, 0, qpos, 0, Math.min(home.length, qpos.length));
        }
        double[] qvel = initQvel.clone();

        // The noise is applied to the actuated joints only.
        int start = model.nq() - model.nu();
        for (int i = start; i < qpos.length; i++) {
            qpos[i] += ctx.uniform(-resetNoiseScale, resetNoiseScale);
        }
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += ctx.uniform(-resetNoiseScale, resetNoiseScale);
        }

        data.setQpos(qpos);
        data.setQvel(qvel);

        // ★ The actuator must start at the PD torque for the nominal
        //   posture, otherwise the robot is pushed by a step discontinuity
        //   on the very first frame. ★
        double[] initCtrl = new double[model.nu()];
        for (int i = 0; i < model.nu(); i++) {
            double tau = PD_KP * (nominalJointPos[i] - qpos[start + i]);
            initCtrl[i] = Math.max(ctrlRange[i * 2], Math.min(ctrlRange[i * 2 + 1], tau));
        }
        data.setCtrl(initCtrl);
        data.forward();

        Arrays.fill(lastAction, 0.0);
        readImu();

        return ObsResult.of(getObs(), resetInfo());
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        if (action == null || action.length != model.nu()) {
            throw new IllegalArgumentException("Action dimension mismatch. Expected "
                    + model.nu() + ", found " + (action == null ? "null" : action.length));
        }

        double xBefore = data.qpos()[0];

        // ★ The PD controller turns the policy output into a torque. ★
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();
        int qposStart = model.nq() - model.nu();
        int qvelStart = model.nv() - model.nu();

        double[] ctrl = new double[action.length];
        for (int i = 0; i < action.length; i++) {
            double a = Math.max(-1.0, Math.min(1.0, action[i]));
            double target = nominalJointPos[i] + ACTION_SCALE * a;
            double q = qpos[qposStart + i];
            double dq = qvel[qvelStart + i];
            double tau = PD_KP * (target - q) - PD_KD * dq;
            ctrl[i] = Math.max(ctrlRange[i * 2], Math.min(ctrlRange[i * 2 + 1], tau));
        }

        data.setCtrl(ctrl);
        data.step(FRAME_SKIP);
        data.rnePostConstraint();

        double xAfter = data.qpos()[0];
        double xVelocity = (xAfter - xBefore) / dt();

        readImu();

        // ── the reward ────────────────────────────────────────────
        double forwardReward = forwardRewardWeight * xVelocity;
        double ctrlCost = ctrlCostWeight * sumSquares(action);
        double[] quat = baseQuat();
        double roll = tiltAngle(quat, 0);
        double pitch = tiltAngle(quat, 1);
        double orientationCost = orientationCostWeight * (roll * roll + pitch * pitch);
        double reward = forwardReward + aliveReward - ctrlCost - orientationCost;

        // ── the termination ───────────────────────────────────────
        double baseHeight = data.qpos()[2];
        boolean terminated = Math.abs(roll) > maxTiltAngle
                || Math.abs(pitch) > maxTiltAngle
                || baseHeight < minBaseHeight
                || !allFinite(data.qpos());
        boolean truncated = ctx.step() >= maxEpisodeSteps;

        System.arraycopy(action, 0, lastAction, 0, action.length);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", xAfter);
        info.put("x_velocity", xVelocity);
        info.put("base_height", baseHeight);
        info.put("roll", roll);
        info.put("pitch", pitch);
        info.put("alive_bonus", aliveReward);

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
    public MuJoCo.Model getModel() {
        return model;
    }

    /** @return the mutable simulation state */
    public MuJoCo.Simulation getSimulation() {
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
     * <p>{@code [joint_pos, joint_vel, base_angvel, projected_gravity,
     * last_action]}.</p>
     *
     * @return the observation
     */
    private double[] getObs() {
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();
        int nu = model.nu();
        double[] jointPos = MuJoCoMath.slice(qpos, qpos.length - nu, qpos.length);
        double[] jointVel = MuJoCoMath.slice(qvel, qvel.length - nu, qvel.length);
        return MuJoCoMath.concat(jointPos, jointVel, baseAngVel, projectedGravity, lastAction);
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
     * Read the IMU sensors, or fall back to the base body's spatial
     * velocity when the model carries none.
     */
    private void readImu() {
        double[] sensors = data.sensorValues();
        if (sensors != null && sensors.length >= 6) {
            baseAngVel[0] = sensors[0];
            baseAngVel[1] = sensors[1];
            baseAngVel[2] = sensors[2];
            double ax = sensors[3];
            double ay = sensors[4];
            double az = sensors[5];
            double norm = Math.sqrt(ax * ax + ay * ay + az * az);
            if (norm > 1e-9) {
                projectedGravity[0] = -ax / norm;
                projectedGravity[1] = -ay / norm;
                projectedGravity[2] = -az / norm;
            }
        } else {
            double[] cvel = null;
            try {
                cvel = data.cvel();
            } catch (Throwable t) {
                cvel = null;
            }
            if (cvel != null && cvel.length >= 6) {
                baseAngVel[0] = cvel[0];
                baseAngVel[1] = cvel[1];
                baseAngVel[2] = cvel[2];
            }
            double[] q = baseQuat();
            projectedGravity[0] = 2.0 * (q[1] * q[2] - q[0] * q[3]);
            projectedGravity[1] = 2.0 * (q[0] * q[2] + q[1] * q[3]);
            projectedGravity[2] = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]);
        }
    }

    /**
     * The base quaternion (the free joint's orientation).
     *
     * @return {@code [w, x, y, z]}
     */
    private double[] baseQuat() {
        double[] q = data.qpos();
        return new double[]{q[3], q[4], q[5], q[6]};
    }

    /**
     * The roll or pitch angle of the base, in radians.
     *
     * @param quat the base quaternion {@code [w, x, y, z]}
     * @param axis 0 for the roll (X), 1 for the pitch (Y)
     * @return the angle in radians
     */
    private static double tiltAngle(double[] quat, int axis) {
        double w = quat[0], x = quat[1], y = quat[2], z = quat[3];
        double r20 = 2 * (x * z - y * w);
        double r21 = 2 * (y * z + x * w);
        if (axis == 0) {
            double s = Math.max(-1.0, Math.min(1.0, -r20));
            return Math.asin(s);
        }
        double s = Math.max(-1.0, Math.min(1.0, r21));
        return Math.asin(s);
    }

    /**
     * The sum of the squares of an array.
     *
     * @param a the array
     * @return the sum of the squares
     */
    private static double sumSquares(double[] a) {
        double s = 0.0;
        for (double v : a) {
            s += v * v;
        }
        return s;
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
