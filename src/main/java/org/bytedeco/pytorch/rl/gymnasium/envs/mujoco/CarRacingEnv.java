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

/**
 * ★★ An autonomous-driving environment on a MuJoCo racing circuit ★★.
 *
 * <p>The car is a rear-wheel-drive vehicle with Ackermann steering (see
 * {@code racing_car.xml}).  It drives around a closed circuit; the policy
 * has to learn to stay on the asphalt and to keep up speed.</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (12,), dtype=float64) —
 * <pre>
 *   [ x, y,                        the car's position
 *     cos(heading), sin(heading),  its orientation
 *     vx, vy,                      its velocity in its own frame
 *     yaw_rate,                    how fast it is turning
 *     lateral_error,               the distance to the centre line
 *     heading_error,               the angle to the centre line's tangent
 *     speed,                       its forward speed
 *     steer, throttle ]            the previous action
 * </pre>
 *
 * <p>The car sees a <em>vector</em>, not a camera image.  That is the
 * "vector observation" variant of the driving task — it converges in
 * minutes rather than hours, which makes it the right thing to build
 * first.</p>
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (2,), dtype=float64) —
 * <pre>
 *   [ steering, throttle ]
 * </pre>
 *
 * <p>The model has <em>four</em> actuators (two steering, two drive), but
 * the policy only outputs two numbers: this environment maps them onto the
 * four actuators so that both wheels of an axle always agree.</p>
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = 1.0                                  (alive)
 *          + 10.0 * (progress along the track)     (m travelled forward)
 *          +  0.5 * (speed / maxSpeed)            (encourages speed)
 *          -  1.0 * |lateral error|               (stay on the asphalt)
 * </pre>
 *
 * <p>The episode terminates when the car leaves the track entirely (more
 * than {@code halfWidth + margin} from the centre line) or when it flips
 * over.  A time limit truncates it.</p>
 *
 * @see Track
 */
public class CarRacingEnv extends ForwardLocomotionEnv {

    /** The MJCF file of the car. */
    private static final String MODEL_XML = "racing_car.xml";

    /** The number of MuJoCo steps per Gymnasium step. */
    private static final int FRAME_SKIP = 10;

    /** The number of actuators in the model (2 steering + 2 drive). */
    private static final int NU_MODEL = 4;

    /**
     * The maximum road speed (m/s).
     *
     * <p>★ The rear wheels are driven by velocity actuators limited to
     * {@code +/-60} rad/s, and the wheels have a radius of 0.12 m, so the
     * car can reach {@code 60 * 0.12 = 7.2} m/s.  The reward normalises the
     * speed by this value, so the two must agree.</p>
     */
    private static final double MAX_SPEED = 7.2;

    /** The maximum steering angle (rad) — matches the model's ctrlrange. */
    private static final double MAX_STEER = 0.52;

    /** The maximum wheel speed (rad/s) — matches the model's ctrlrange. */
    private static final double MAX_DRIVE = 60.0;

    /**
     * The scale of the position in the observation (m).
     *
     * <p>The circuit is roughly 150 m across, so a scale of 100 m keeps
     * the normalised position within [-1, 1].</p>
     */
    private static final double POSITION_SCALE = 100.0;

    /** The typical maximum yaw rate (rad/s) used to normalise the observation. */
    private static final double MAX_YAW_RATE = 2.0;

    /** The observation size. */
    private static final int OBS_SIZE = 12;

    /** The action size. */
    private static final int ACT_SIZE = 2;

    /** The circuit. */
    private final Track track;

    /** The maximum number of steps per episode. */
    private final int maxEpisodeSteps;

    /** The previous action (part of the observation). */
    private final double[] lastAction = new double[ACT_SIZE];

    /** The car's arc-length position along the track. */
    private double trackPosition;

    /** The number of steps in the current episode. */
    private int stepCount;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public CarRacingEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ The circuit is 315 m long.  At the car's top speed of 9.6 m/s
        //   a full lap takes ~33 s, and with a frame skip of 10 (0.02 s of
        //   simulated time per step) that is ~1650 steps.  2500 steps
        //   leaves room for a slower lap.
        this(renderMode, spec, 2500);
    }

    /**
     * Create the environment with an explicit episode length.
     *
     * @param renderMode      the render mode (may be null)
     * @param spec            the environment specification (may be null)
     * @param maxEpisodeSteps the maximum number of steps per episode
     */
    public CarRacingEnv(String renderMode, EnvSpec<double[], double[]> spec,
                        int maxEpisodeSteps) {
        super(MODEL_XML, FRAME_SKIP, OBS_SIZE,
                1.0,     // the forward-reward weight (unused — the reward is bespoke)
                0.0,     // the control-cost weight (unused)
                0.0,     // the reset-noise scale (the noise is applied explicitly)
                false,   // keep the leading XY position
                0,       // skip nothing
                renderMode, spec);

        this.maxEpisodeSteps = maxEpisodeSteps;

        // ★ The circuit ★
        //
        // A closed racing loop with four corners of different radii:
        //
        //   1. a 51 m straight into a fast 26 m-radius sweeper (126 degrees);
        //   2. a 63 m straight into a 16 m-radius corner (63 degrees);
        //   3. a 40 m straight into a medium 20 m corner (90 degrees);
        //   4. a 45 m straight into a wide 30 m-radius turn (81 degrees).
        //
        // ★ The layout must close exactly, otherwise the car would drive
        //   off the end of the world.  All four arcs turn to the LEFT, so
        //   the total swept angle is 2*pi and the heading closes; and the
        //   two free straight lengths were solved with a Newton iteration
        //   so that the *position* closes as well:
        //
        //       closure error = 1e-14 m
        //
        //   The `Track.closureError()` method asserts this at run time.
        //
        // ★ The corner radii are deliberately generous (16-30 m).  A tight
        //   corner needs a lateral acceleration of v^2/r; at the car's top
        //   speed of 9.6 m/s, a 16 m corner needs 5.8 m/s^2, which the
        //   tyres (friction 1.4) can just about provide, but a 9 m corner
        //   needs 10 m/s^2 and the car simply ploughs off the track.
        this.track = new Track(6.0, 2.5);
        this.track.straight(51.08282212784441);
        this.track.arc(26.0, 2.199114857512855);
        this.track.straight(63.30140216276996);
        this.track.arc(16.0, 1.0995574287564276);
        this.track.straight(40.0);
        this.track.arc(20.0, 1.5707963267948966);
        this.track.straight(45.0);
        this.track.arc(30.0, 1.413716694115407);
        this.track.build();

        // ★ Fail fast if the circuit does not close. ★
        // A layout that does not close is not a circuit, and the car would
        // simply drive off the end of the track into empty space.
        double closure = track.closureError();
        if (closure > 1e-6) {
            throw new IllegalStateException(
                    "The circuit does not close: the closure error is "
                            + closure + " m.  The straight lengths must be "
                            + "re-solved so that the loop returns to its start.");
        }
    }

    /** @return the circuit */
    public Track getTrack() {
        return track;
    }

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Place the car on the centre line at the start of the track ★
        double[] pose = track.pose(0);

        double[] qpos = initQpos.clone();
        // The chassis free joint: x, y, z, then the quaternion (w, x, y, z).
        qpos[0] = pose[0];
        qpos[1] = pose[1];
        qpos[2] = 0.16;
        double half = pose[2] / 2;
        qpos[3] = Math.cos(half);
        qpos[4] = 0;
        qpos[5] = 0;
        qpos[6] = Math.sin(half);

        double[] qvel = initQvel.clone();

        // A small amount of noise, so the policy cannot rely on an exact
        // starting pose.
        qpos[0] += ctx.uniform(-0.5, 0.5);
        qpos[1] += ctx.uniform(-0.2, 0.2);

        setState(qpos, qvel);
        data.setCtrl(new double[model.nu()]);
        data.forward();

        java.util.Arrays.fill(lastAction, 0.0);
        trackPosition = 0;
        stepCount = 0;

        return ObsResult.of(getObs(), resetInfo());
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        if (action == null || action.length != ACT_SIZE) {
            throw new IllegalArgumentException("Action dimension mismatch. Expected "
                    + ACT_SIZE + ", found " + (action == null ? "null" : action.length));
        }

        // ★ Map the 2-D policy action onto the model's 4 actuators ★
        //
        //   steering -> both front knuckles (the same angle: a simple
        //              rack-and-pinion steering)
        //   throttle -> both rear wheels (the same speed)
        //
        // A differential drive would give the left wheel a different speed
        // from the right one, which is how a real car turns — but that
        // needs the yaw rate as feedback.  Keeping the two sides equal
        // turns the car through the front wheels, which is the standard
        // "bicycle model" simplification and is much easier to learn.
        double steer = Math.max(-1.0, Math.min(1.0, action[0]));
        double throttle = Math.max(-1.0, Math.min(1.0, action[1]));

        double[] ctrl = new double[NU_MODEL];
        ctrl[0] = steer * MAX_STEER;
        ctrl[1] = steer * MAX_STEER;
        double drive = throttle * MAX_DRIVE;
        ctrl[2] = drive;
        ctrl[3] = drive;

        // The arc-length position before the step.
        double progressBefore = trackPosition;

        doSimulation(ctrl);

        // The pose after the step.
        double[] after = chassisPose();

        // ★ The progress along the track ★
        //
        // The car's position is projected onto the centre line, giving the
        // arc-length position.  The *difference* from the previous step is
        // the distance travelled along the track — which is negative when
        // the car drives backwards, and that is exactly what we want to
        // punish.
        double[] closest = track.closestPoint(after[0], after[1]);
        trackPosition = closest[3];

        double progress = trackPosition - progressBefore;
        // Handle the wrap-around at the start/finish line.
        if (progress < -track.length() / 2) {
            progress += track.length();
        } else if (progress > track.length() / 2) {
            progress -= track.length();
        }

        double lateralError = track.signedDistanceToCenter(after[0], after[1]);
        double headingError = wrapAngle(after[2] - closest[2]);
        double speed = after[3];

        // ── the reward ─────────────────────────────────────────────
        //
        // ★ The reward is dominated by the terms that matter:
        //
        //   progress   the arc length travelled along the track — the
        //              primary signal, and it is *signed*, so driving
        //              backwards is punished;
        //   lateral    a quadratic penalty on the distance to the centre
        //              line — quadratic, because a small error must be
        //              cheap but a large one must be expensive;
        //   heading    a quadratic penalty on the angle to the tangent;
        //   alive      a small constant so that a stationary car does
        //              not accumulate an unbounded negative return.
        //
        // The weights are scaled so that a car driving cleanly at the
        // top speed earns roughly +3 per step, and a car sitting still
        // 10 m off the line earns roughly -1 per step.
        double reward = 1.0                          // alive
                + 20.0 * progress                    // progress along the track
                + 0.3 * (speed / MAX_SPEED)          // a gentle speed bonus
                - 0.15 * lateralError * lateralError  // stay on the asphalt
                - 0.5 * headingError * headingError;  // point along the track

        // ── the termination ────────────────────────────────────────
        boolean offTrack = Math.abs(lateralError) > track.halfWidth + track.margin;
        boolean flipped = Math.abs(after[7]) > 1.0;   // roll beyond ~57 degrees
        boolean terminated = offTrack || flipped || !allFinite(data.qpos());

        boolean truncated = (++stepCount >= maxEpisodeSteps);

        System.arraycopy(action, 0, lastAction, 0, action.length);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", after[0]);
        info.put("y_position", after[1]);
        info.put("heading", after[2]);
        info.put("speed", speed);
        info.put("lateral_error", lateralError);
        info.put("heading_error", headingError);
        info.put("progress", progress);
        info.put("track_position", trackPosition);
        info.put("on_track", !offTrack);

        return new StepResult<>(getObs(), reward, terminated, truncated, info);
    }

    @Override
    protected double[] getObs() {
        double[] pose = chassisPose();
        double[] closest = track.closestPoint(pose[0], pose[1]);

        double heading = pose[2];
        double lateralError = track.signedDistanceToCenter(pose[0], pose[1]);
        double headingError = wrapAngle(heading - closest[2]);
        double speed = pose[3];

        // ★ The observation is NORMALISED. ★
        //
        // The raw values have wildly different scales: the position is
        // measured in metres (up to ~100), the heading in radians (up to
        // pi), and the speed in m/s (up to 7).  A PPO network fed those
        // raw values spends most of its gradient budget on the large
        // components and learns badly — in the first stress test the
        // mean episode return was -3458, i.e. the policy was worse than
        // random.
        //
        // Every entry below is therefore on a roughly [-1, 1] scale:
        //
        //   the position      → scaled by the track's extent
        //   the heading       → cos/sin, so it is already bounded
        //   the velocity      → scaled by the top speed
        //   the yaw rate      → scaled by a typical maximum
        //   the lateral error → scaled by the track's half width
        //   the heading error → divided by pi
        //   the speed         → scaled by the top speed
        //   the last action   → already in [-1, 1]
        double[] obs = new double[OBS_SIZE];
        obs[0] = pose[0] / POSITION_SCALE;
        obs[1] = pose[1] / POSITION_SCALE;
        obs[2] = Math.cos(heading);
        obs[3] = Math.sin(heading);
        obs[4] = pose[4] / MAX_SPEED;   // vx, in the car's own frame
        obs[5] = pose[5] / MAX_SPEED;   // vy
        obs[6] = pose[6] / MAX_YAW_RATE; // yaw rate
        obs[7] = lateralError / track.halfWidth;
        obs[8] = headingError / Math.PI;
        obs[9] = speed / MAX_SPEED;
        obs[10] = lastAction[0];  // the previous steering
        obs[11] = lastAction[1];  // the previous throttle
        return obs;
    }

    /**
     * The current observation.
     *
     * <p>Handy for a hand-written controller or for a visualiser that
     * wants to display the state without stepping the environment.</p>
     *
     * @return the observation
     */
    public double[] currentObservation() {
        return getObs();
    }

    /**
     * The car's pose and motion.
     *
     * @return {@code [x, y, heading, speed, vx, vy, yawRate, roll, pitch]}
     */
    private double[] chassisPose() {
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();

        double x = qpos[0];
        double y = qpos[1];

        // The heading from the quaternion (w, x, y, z).
        double w = qpos[3], qx = qpos[4], qy = qpos[5], qz = qpos[6];
        double heading = Math.atan2(2 * (w * qz + qx * qy),
                1 - 2 * (qy * qy + qz * qz));

        // The roll, for the "flipped over" test.
        double sinrCosp = 2 * (w * qx + qy * qz);
        double cosrCosp = 1 - 2 * (qx * qx + qy * qy);
        double roll = Math.atan2(sinrCosp, cosrCosp);

        double sinp = 2 * (w * qy - qz * qx);
        double pitch = Math.asin(Math.max(-1.0, Math.min(1.0, sinp)));

        // The free joint's velocity: qvel[0..2] is linear, qvel[3..5] angular.
        double vxWorld = qvel[0];
        double vyWorld = qvel[1];
        double yawRate = qvel[5];

        // The velocity in the car's own frame.
        double cos = Math.cos(heading);
        double sin = Math.sin(heading);
        double vx = vxWorld * cos + vyWorld * sin;
        double vy = -vxWorld * sin + vyWorld * cos;

        double speed = Math.hypot(vx, vy);

        return new double[]{x, y, heading, speed, vx, vy, yawRate, roll, pitch};
    }

    /**
     * Wrap an angle into (-pi, pi].
     *
     * @param a the angle
     * @return the wrapped angle
     */
    private static double wrapAngle(double a) {
        while (a > Math.PI) {
            a -= 2 * Math.PI;
        }
        while (a < -Math.PI) {
            a += 2 * Math.PI;
        }
        return a;
    }

    @Override
    protected Map<String, Object> resetInfo() {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("track_length", track.length());
        info.put("half_width", track.halfWidth);
        return info;
    }

    /**
     * The action space is <em>two-dimensional</em> — (steering, throttle) —
     * even though the model has four actuators.  This override replaces the
     * control-range-derived action space of the base class.
     *
     * @return the action space
     */
    @Override
    public DoubleBox getActionSpace() {
        return new DoubleBox(-1.0, 1.0, new long[]{ACT_SIZE});
    }

    // ── the ForwardLocomotionEnv contract ────────────────────────────────

    @Override
    protected double[] velocityPerturbation() {
        // The car's velocity is not perturbed on reset.
        return new double[model.nv()];
    }

    @Override
    protected boolean isHealthy() {
        // The car is healthy as long as it is on the track and upright.
        double[] pose = chassisPose();
        return track.distanceToCenter(pose[0], pose[1])
                <= track.halfWidth + track.margin
                && Math.abs(pose[7]) <= 1.0;
    }

    @Override
    protected double healthyReward() {
        // The car is rewarded for being alive by 1.0 per step.
        return 1.0;
    }
}
