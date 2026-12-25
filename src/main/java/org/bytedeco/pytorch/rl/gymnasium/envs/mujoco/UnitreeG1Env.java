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
 * ★★ Unitree G1 humanoid ★★ — a 29-DoF bipedal robot that has to walk.
 *
 * <p>The model comes from the <a href="https://github.com/google-deepmind/mujoco_menagerie">
 * MuJoCo Menagerie</a> {@code unitree_g1} package: the full 3D mesh model of
 * the Unitree G1 humanoid robot (29 DoF: 12 legs, 3 waist, 14 arms).</p>
 *
 * <h2>The model</h2>
 *
 * <ul>
 *   <li>{@code nq = 36}, {@code nv = 35}, {@code nu = 29};</li>
 *   <li>the pelvis carries a free joint (6 DoF) and the rest are the
 *       actuated joints;</li>
 *   <li>the actuators are <b>position</b> actuators ({@code kp=500},
 *       {@code dampratio=1}) — the action is a <i>target joint angle</i>,
 *       not a torque;</li>
 *   <li>the model carries real IMU sensors: a gyro and an accelerometer on
 *       the torso and on the pelvis.</li>
 * </ul>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (85,), dtype=float64) —
 * {@code [joint_pos(29), joint_vel(29), base_angvel(3), projected_gravity(3),
 * last_action(29)]}.
 *
 * <p>This is the classic humanoid observation layout: the joint angles and
 * velocities, the torso's angular velocity, the gravity direction
 * expressed in the torso frame, and the previous action.</p>
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (29,), dtype=float64) — the normalised joint-position
 * targets.  They are mapped onto each joint's own range at execution time.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward + alive_reward - ctrl_cost
 *          - orientation_cost - joint_deviation_cost
 * </pre>
 *
 * <p>The episode terminates when the torso tilts too far (roll/pitch beyond
 * {@code ±0.6 rad}) or when the base height drops below
 * {@code 0.5 m} — i.e. when the humanoid falls over.</p>
 *
 * @see <a href="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1">
 *     MuJoCo Menagerie — unitree_g1</a>
 */
public class UnitreeG1Env implements Env<double[], double[]> {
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
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/unitree_g1/";

    /** The number of MuJoCo steps per Gymnasium step. */
    private static final int FRAME_SKIP = 10;

    /**
     * The scale of the action offset around the nominal pose.
     *
     * <p>The classic humanoid setup uses {@code 0.25}: the policy commands
     * a small deviation from the standing pose, which keeps the robot
     * upright while it learns.</p>
     */
    private static final double ACTION_SCALE = 0.25;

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

    /** The joint range of every actuated joint, flattened {@code [lo, hi, …]}. */
    private final double[] jointRange;

    // ── reward / termination parameters ───────────────────────────
    private final double forwardRewardWeight;
    private final double ctrlCostWeight;
    private final double aliveReward;
    private final double orientationCostWeight;
    private final double jointDeviationCostWeight;
    private final double maxTiltAngle;
    private final double minBaseHeight;
    private final double resetNoiseScale;

    /** The previous action, part of the observation. */
    private final double[] lastAction;

    /** The torso's angular velocity (3 components). */
    private final double[] baseAngVel = new double[3];

    /** The gravity direction in the torso frame (3 components). */
    private final double[] projectedGravity = new double[3];

    /** Python: {@code DEFAULT_CAMERA_CONFIG["distance"]}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 3.0;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["lookat"]}. */
    public static final double[] DEFAULT_CAMERA_LOOKAT = {0.0, 0.0, 0.7};

    /** Python: {@code DEFAULT_CAMERA_CONFIG["elevation"]}. */
    public static final double DEFAULT_CAMERA_ELEVATION = -20.0;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public UnitreeG1Env(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 0.1e-2, 0.1, 5.0e-2, 1.0e-2,
                0.6, 0.5, 0.01);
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
     * @param jointDeviationCostWeight the joint-deviation penalty weight
     * @param maxTiltAngle            the maximum roll/pitch before termination (rad)
     * @param minBaseHeight           the minimum base height before termination (m)
     * @param resetNoiseScale         the initial-state perturbation scale
     */
    public UnitreeG1Env(String renderMode, EnvSpec<double[], double[]> spec,
                        double forwardRewardWeight, double ctrlCostWeight,
                        double aliveReward, double orientationCostWeight,
                        double jointDeviationCostWeight,
                        double maxTiltAngle, double minBaseHeight,
                        double resetNoiseScale) {
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new EnvContext();
        this.forwardRewardWeight = forwardRewardWeight;
        this.ctrlCostWeight = ctrlCostWeight;
        this.aliveReward = aliveReward;
        this.orientationCostWeight = orientationCostWeight;
        this.jointDeviationCostWeight = jointDeviationCostWeight;
        this.maxTiltAngle = maxTiltAngle;
        this.minBaseHeight = minBaseHeight;
        this.resetNoiseScale = resetNoiseScale;

        // ★ The mesh assets live next to the MJCF file, so the whole
        //   directory has to be extracted into a temp folder — MuJoCo
        //   resolves `meshdir="assets"` relative to the XML file.
        String dir = extractAssetDir();
        this.model = MuJoCo.Model.fromXml(dir + "/scene.xml");
        this.data = model.makeSimulation();

        this.initQpos = data.qpos();
        this.initQvel = data.qvel();
        this.lastAction = new double[model.nu()];

        // The joint ranges, so that the normalised action can be mapped
        // onto each joint's own limits.
        this.jointRange = deriveJointRange();

        // The observation: joint_pos(29) + joint_vel(29) + angvel(3)
        //                + projected_gravity(3) + action(29) = 93
        int obsSize = model.nu() * 2 + 6 + model.nu();
        this.observationSpace = new DoubleBox(
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{obsSize});
        this.actionSpace = new DoubleBox(
                -1.0, 1.0, new long[]{model.nu()});
    }

    /**
     * Derive the joint ranges from the model.
     *
     * @return the flattened {@code [lo_0, hi_0, lo_1, hi_1, …]} array
     */
    private double[] deriveJointRange() {
        int nu = model.nu();
        double[] out = new double[nu * 2];
        // The joints are the actuated ones; in the G1 model the actuated
        // joints come last in the joint list (the free joint is first).
        // `model.jnt_range` is not exposed by the façade, so the range is
        // read through the actuator control range when available and
        // falls back to the joint limits.
        double[] ctrl = model.ctrlRange();
        for (int i = 0; i < nu; i++) {
            double lo = ctrl[i * 2];
            double hi = ctrl[i * 2 + 1];
            // A position actuator inherits the joint range
            // (`inheritrange="1"`), so the ctrlrange is the joint range.
            out[i * 2] = lo;
            out[i * 2 + 1] = hi;
        }
        return out;
    }

    /**
     * Extract the whole {@code unitree_g1} asset directory into a temporary
     * directory.
     *
     * @return the path of the extracted directory
     */
    private static String extractAssetDir() {
        try {
            Path tmp = Files.createTempDirectory("mujoco_g1_");
            tmp.toFile().deleteOnExit();
            copyResource(tmp, "scene.xml");
            copyResource(tmp, "g1.xml");

            // ★ The mesh names are read out of the model XML itself, so the
            //   extraction stays correct when the upstream model changes.
            Path assets = tmp.resolve("assets");
            Files.createDirectories(assets);
            for (String m : meshNames(tmp.resolve("g1.xml"))) {
                try (InputStream in = UnitreeG1Env.class.getResourceAsStream(
                        ASSET_PATH + "assets/" + m)) {
                    if (in == null) {
                        throw new RuntimeException("G1 mesh '" + m + "' not found on the classpath");
                    }
                    Files.copy(in, assets.resolve(m), StandardCopyOption.REPLACE_EXISTING);
                }
            }
            return tmp.toAbsolutePath().toString();
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract the Unitree G1 assets", e);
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
        try (InputStream in = UnitreeG1Env.class.getResourceAsStream(ASSET_PATH + name)) {
            if (in == null) {
                throw new RuntimeException("G1 asset '" + name + "' not found on the classpath");
            }
            Files.copy(in, dir.resolve(name), StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract the G1 asset '" + name + "'", e);
        }
    }

    // ── the Env interface ─────────────────────────────────────────

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ The standing pose comes from the model's "stand" keyframe:
        //   the pelvis at 0.79 m, the arms slightly raised.
        double[] qpos = initQpos.clone();
        double[] stand = model.keyQpos(0);
        if (stand != null) {
            System.arraycopy(stand, 0, qpos, 0, Math.min(stand.length, qpos.length));
        }
        double[] qvel = initQvel.clone();

        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += ctx.uniform(-resetNoiseScale, resetNoiseScale);
        }
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += ctx.uniform(-resetNoiseScale, resetNoiseScale);
        }

        data.setQpos(qpos);
        data.setQvel(qvel);
        data.setCtrl(new double[model.nu()]);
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

        // ★ The action is a small offset from the nominal standing pose.
        //   The G1 uses *position* actuators, so a full-range action would
        //   fling the arms around and the humanoid would fall over after a
        //   single step.  The classic humanoid setup scales the action down
        //   (0.25) and adds it to the nominal pose.
        double[] ctrl = new double[action.length];
        double[] nominal = model.keyCtrl(0);
        for (int i = 0; i < action.length; i++) {
            double lo = jointRange[i * 2];
            double hi = jointRange[i * 2 + 1];
            double base = (nominal != null && i < nominal.length) ? nominal[i] : 0.0;
            double v = base + ACTION_SCALE * Math.max(-1.0, Math.min(1.0, action[i]));
            ctrl[i] = Math.max(lo, Math.min(hi, v));
        }

        data.setCtrl(ctrl);
        data.step(FRAME_SKIP);
        data.rnePostConstraint();

        double xAfter = data.qpos()[0];
        double xVelocity = (xAfter - xBefore) / dt();

        readImu();

        // ── the reward ────────────────────────────────────────────
        double forwardReward = forwardRewardWeight * xVelocity;
        double alive = aliveReward;

        double ctrlCost = ctrlCostWeight * sumSquares(ctrl);

        double[] quat = baseQuat();
        double roll = tiltAngle(quat, 0);
        double pitch = tiltAngle(quat, 1);
        double orientationCost = orientationCostWeight * (roll * roll + pitch * pitch);

        // The joint-deviation cost: how far the joint angles are from the
        // nominal standing pose.  It keeps the robot from flailing.
        double deviationCost = jointDeviationCostWeight * jointDeviation();

        double reward = forwardReward + alive - ctrlCost - orientationCost - deviationCost;

        // ── the termination ───────────────────────────────────────
        double baseHeight = data.qpos()[2];
        boolean terminated = Math.abs(roll) > maxTiltAngle
                || Math.abs(pitch) > maxTiltAngle
                || baseHeight < minBaseHeight
                || !allFinite(data.qpos());

        System.arraycopy(ctrl, 0, lastAction, 0, ctrl.length);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", xAfter);
        info.put("x_velocity", xVelocity);
        info.put("base_height", baseHeight);
        info.put("roll", roll);
        info.put("pitch", pitch);
        info.put("alive_bonus", alive);

        return new StepResult<>(getObs(), reward, terminated, false, info);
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

        // The free joint takes qpos[0..6]; the actuated joints follow.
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
     * Read the IMU sensors: the torso's angular velocity and the gravity
     * direction expressed in the torso frame.
     *
     * <p>The model has a gyro and an accelerometer on the torso and on the
     * pelvis; the sensor order follows the model's sensor list, so the
     * first three values of the gyro sensor are the torso's angular
     * velocity.</p>
     */
    private void readImu() {
        // The sensor values are laid out as [gyro_torso(3), acc_torso(3),
        // gyro_pelvis(3), acc_pelvis(3)].
        double[] sensors = data.sensorValues();
        if (sensors != null && sensors.length >= 6) {
            baseAngVel[0] = sensors[0];
            baseAngVel[1] = sensors[1];
            baseAngVel[2] = sensors[2];
            // The accelerometer measures the specific force; the gravity
            // direction is the normalised, sign-flipped accelerometer
            // reading projected onto the unit axes.
            double ax = sensors[3];
            double ay = sensors[4];
            double az = sensors[5];
            double norm = Math.sqrt(ax * ax + ay * ay + az * az);
            if (norm > 1e-9) {
                projectedGravity[0] = -ax / norm;
                projectedGravity[1] = -ay / norm;
                projectedGravity[2] = -az / norm;
            }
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
     * The mean squared deviation of the joint angles from the standing pose.
     *
     * @return the deviation
     */
    private double jointDeviation() {
        double[] stand = model.keyQpos(0);
        if (stand == null) {
            return 0.0;
        }
        double[] qpos = data.qpos();
        int nu = model.nu();
        int start = qpos.length - nu;
        double sum = 0.0;
        int n = 0;
        for (int i = 0; i < nu; i++) {
            int idx = start + i;
            if (idx >= qpos.length || idx >= stand.length) {
                break;
            }
            double d = qpos[idx] - stand[idx];
            sum += d * d;
            n++;
        }
        return n == 0 ? 0.0 : sum / n;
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
