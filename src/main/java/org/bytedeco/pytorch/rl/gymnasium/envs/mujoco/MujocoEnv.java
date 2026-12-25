/*
 * Copyright (C) 2024-2025 torchMuller Project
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
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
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
 * Base class for the Gymnasium MuJoCo environments.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/mujoco_env.py}
 * (Gymnasium 1.4.0).  The physics runs through the JavaCPP MuJoCo preset,
 * which links directly against the local MuJoCo 4.1.0 dylib — the very same
 * binary the Python reference uses — so trajectories match bit for bit.</p>
 *
 * <h2>Python ↔ Java correspondence</h2>
 *
 * <table border="1">
 *   <caption>Mapping of the Python API onto this Java class</caption>
 *   <tr><th>Python</th><th>Java</th></tr>
 *   <tr><td>{@code MujocoEnv.__init__}</td><td>{@link #MujocoEnv}</td></tr>
 *   <tr><td>{@code model}, {@code data}</td><td>{@link MuJoCo.Model}, {@link MuJoCo.Simulation}</td></tr>
 *   <tr><td>{@code self.init_qpos}</td><td>{@link #initQpos}</td></tr>
 *   <tr><td>{@code self.frame_skip}</td><td>{@link #frameSkip}</td></tr>
 *   <tr><td>{@code do_simulation(ctrl, n_frames)}</td><td>{@link #doSimulation}</td></tr>
 *   <tr><td>{@code set_state(qpos, qvel)}</td><td>{@link #setState}</td></tr>
 *   <tr><td>{@code self.state_vector()}</td><td>{@link #stateVector}</td></tr>
 *   <tr><td>{@code self.dt}</td><td>{@link #dt}</td></tr>
 * </table>
 *
 * <h2>Model files</h2>
 *
 * <p>The MJCF assets are loaded from the classpath resource
 * {@code /org/bytedeco/pytorch/rl/gymnasium/mujoco/<name>.xml}; they are
 * copied verbatim from the Gymnasium Python package, so the compiled model
 * is identical to Python's.</p>
 *
 * @param <Obs> the observation type (always {@code double[]}: Python's MuJoCo
 *             environments use a float64 observation space)
 */
public abstract class MujocoEnv implements Env<double[], double[]> {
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


    /** Classpath prefix under which the MJCF assets live. */
    public static final String ASSET_PATH = "/org/bytedeco/pytorch/rl/gymnasium/mujoco/";

    /** The compiled MJCF model. */
    protected final MuJoCo.Model model;

    /** The mutable simulation state. */
    protected final MuJoCo.Simulation data;

    /** The per-environment PCG64 stream (Python's {@code self.np_random}). */
    protected final EnvContext ctx;

    /** The observation space. */
    protected final DoubleBox observationSpace;

    /** The action space. */
    protected final DoubleBox actionSpace;

    /**
     * The mutable holder of the currently installed action space.
     *
     * <p>★ Java note ★ — {@link #setActionSpace()} mirrors Python's
     * {@code _set_action_space()}, which may be called again after
     * construction.  The public getter always reports the installed
     * space.</p>
     */
    private volatile DoubleBox actionSpaceHolder;

    /** The environment specification (may be null). */
    protected final EnvSpec<double[], double[]> spec;

    /** The render mode (may be null). */
    protected final String renderMode;

    /** Number of MuJoCo internal steps per Gymnasium step. */
    protected final int frameSkip;

    /** The initial generalized-position vector ({@code self.init_qpos}). */
    protected final double[] initQpos;

    /** The initial velocity vector ({@code self.init_qvel}). */
    protected final double[] initQvel;

    /**
     * Create a MuJoCo environment.
     *
     * <p>The action space is derived from the model's
     * {@code actuator_ctrlrange}, exactly like Python's
     * {@code MujocoEnv._set_action_space()}:</p>
     *
     * <pre>{@code
     * bounds = self.model.actuator_ctrlrange.copy().astype(np.float32)
     * low, high = bounds.T
     * self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
     * }</pre>
     *
     * @param modelXmlName   the MJCF file name (e.g. {@code "inverted_pendulum.xml"})
     * @param frameSkip      the number of MuJoCo internal steps per Gymnasium step
     * @param observationSpace the observation space
     * @param actionSpace    the action space (may be null — then it is derived
     *                       from the model's control range)
     * @param renderMode     the render mode (may be null)
     * @param spec           the environment specification (may be null)
     */
    protected MujocoEnv(String modelXmlName, int frameSkip,
                        DoubleBox observationSpace, DoubleBox actionSpace,
                        String renderMode, EnvSpec<double[], double[]> spec) {
        this.frameSkip = frameSkip;
        this.observationSpace = observationSpace;
        this.renderMode = renderMode;
        this.spec = spec;
        this.ctx = new EnvContext();

        String path = extractModel(modelXmlName);
        this.model = MuJoCo.Model.fromXml(path);
        this.data = model.makeSimulation();

        // Python: `self.init_qpos = self.data.qpos.ravel().copy()`
        //         `self.init_qvel = self.data.qvel.ravel().copy()`
        this.initQpos = data.qpos();
        this.initQvel = data.qvel();

        this.actionSpace = actionSpace != null ? actionSpace : deriveActionSpace();
        this.actionSpaceHolder = this.actionSpace;
    }

    /**
     * Derive the action space from the model's per-actuator control range.
     *
     * <p>Python's {@code _set_action_space()} builds the box from
     * {@code model.actuator_ctrlrange}, cast to float32.  The Java port keeps
     * the values in double (the MuJoCo control range is a float64 array) but
     * rounds each bound to float32 so the boundary matches Python's
     * float32 action space exactly.</p>
     *
     * @return the derived action space
     */
    protected DoubleBox deriveActionSpace() {
        double[] range = model.ctrlRange();
        int nu = model.nu();
        double[] low = new double[nu];
        double[] high = new double[nu];
        for (int i = 0; i < nu; i++) {
            low[i] = (float) range[i * 2];
            high[i] = (float) range[i * 2 + 1];
        }
        return new DoubleBox(low, high, new long[]{nu});
    }

    /**
     * Copy an MJCF asset out of the classpath into a temporary file so that
     * MuJoCo — which can only read from the filesystem — can load it.
     *
     * @param modelXmlName the MJCF file name
     * @return the path of the extracted file
     */
    protected static String extractModel(String modelXmlName) {
        String resource = ASSET_PATH + modelXmlName;
        try (InputStream in = MujocoEnv.class.getResourceAsStream(resource)) {
            if (in != null) {
                Path tmp = Files.createTempFile("mujoco_", "_" + modelXmlName);
                tmp.toFile().deleteOnExit();
                Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
                return tmp.toAbsolutePath().toString();
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract MuJoCo model '" + modelXmlName + "'", e);
        }
        // Fall back to a file next to the sources (development checkout).
        File local = new File("src/main/resources" + ASSET_PATH + modelXmlName);
        if (local.exists()) {
            return local.getAbsolutePath();
        }
        throw new RuntimeException("MuJoCo model '" + modelXmlName
                + "' not found on the classpath at " + resource);
    }

    /**
     * The effective time step of one Gymnasium step.
     *
     * <p>Python: {@code model.opt.timestep * frame_skip}.</p>
     *
     * @return the time step in seconds
     */
    public double dt() {
        return model.timestep() * frameSkip;
    }

    /**
     * Initialise the MuJoCo simulation data structures.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code MujocoEnv._initialize_simulation}:</p>
     *
     * <pre>{@code
     * def _initialize_simulation(self) -> tuple["mujoco.MjModel", "mujoco.MjData"]:
     *     model = mujoco.MjModel.from_xml_path(self.fullpath)
     *     model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
     *     model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
     *     data = mujoco.MjData(model)
     *     return model, data
     * }</pre>
     *
     * <p>★ Java note ★ — the Java port compiles the model in the
     * constructor, so the model and the simulation data already exist when
     * this method is called.  It therefore only resets the data to the
     * model's default state, which is what a fresh {@code MjData} holds.</p>
     *
     * @return the model and the simulation data
     */
    public MuJoCo.Simulation initializeSimulation() {
        data.reset();
        return data;
    }

    /**
     * Restore the simulation data to the model's default state.
     *
     * <p>★ Python parity ★ — direct port of the {@code mujoco.mj_resetData}
     * call that opens {@code MujocoEnv.reset}:</p>
     *
     * <pre>{@code
     * def reset(self, *, seed=None, options=None):
     *     super().reset(seed=seed)
     *     mujoco.mj_resetData(self.model, self.data)
     *     ob = self.reset_model()
     *     info = self._get_reset_info()
     *     return ob, info
     * }</pre>
     *
     * <p>★ Why it matters ★ — {@code mj_resetData} clears every derived
     * quantity of the previous episode, most importantly
     * {@code qacc_warmstart}.  That vector seeds MuJoCo's constraint
     * solver, so leaving it behind makes the very first frames of the new
     * episode differ from Python's.  Without this call the Java port only
     * matches Python during the <i>first</i> episode.</p>
     *
     * <p>It must be called <i>after</i> the RNG has been (re)seeded but
     * <i>before</i> {@link #resetModel()}, exactly like in Python.</p>
     */
    protected void resetSimulationData() {
        data.reset();
    }

    /**
     * Step over the MuJoCo simulation.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code MujocoEnv._step_mujoco_simulation}:</p>
     *
     * <pre>{@code
     * def _step_mujoco_simulation(self, ctrl, n_frames):
     *     self.data.ctrl[:] = ctrl
     *     mujoco.mj_step(self.model, self.data, nstep=n_frames)
     *     mujoco.mj_rnePostConstraint(self.model, self.data)
     * }</pre>
     *
     * @param ctrl    the control vector
     * @param nFrames the number of MuJoCo internal steps
     */
    public void stepMujocoSimulation(double[] ctrl, int nFrames) {
        if (ctrl == null || ctrl.length != model.nu()) {
            throw new IllegalArgumentException("Action dimension mismatch. Expected "
                    + model.nu() + ", found " + (ctrl == null ? "null" : ctrl.length));
        }
        data.setCtrl(ctrl);
        data.step(nFrames);
        data.rnePostConstraint();
    }

    /**
     * Derive and install the action space.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code MujocoEnv._set_action_space}:</p>
     *
     * <pre>{@code
     * def _set_action_space(self):
     *     bounds = self.model.actuator_ctrlrange.copy().astype(np.float32)
     *     low, high = bounds.T
     *     self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
     *     return self.action_space
     * }</pre>
     *
     * @return the action space
     */
    public DoubleBox setActionSpace() {
        DoubleBox derived = deriveActionSpace();
        this.actionSpaceHolder = derived;
        return derived;
    }

    /**
     * Reset the robot degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of the abstract
     * {@code MujocoEnv.reset_model}.  Every concrete environment overrides
     * this method; the base implementation throws, exactly like Python's
     * {@code raise NotImplementedError}.</p>
     *
     * @return the observation after the reset
     * @throws UnsupportedOperationException when not overridden
     */
    public double[] resetModel() {
        throw new UnsupportedOperationException(
                getClass().getSimpleName() + " does not implement resetModel()");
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
        // ★ Python parity ★ — upstream returns a *fresh* `{}` on every
        // call.  `Map.of()` returns a shared singleton, so consecutive
        // calls would hand the caller the same object and trip the
        // passive checker's data-reuse warning.
        return new LinkedHashMap<>();
    }

    /**
     * The compiled MJCF model.
     *
     * <p>Exposed so that a renderer (e.g. the MuJoCo visualizer) can be
     * attached to this environment.</p>
     *
     * @return the model
     */
    public MuJoCo.Model getModel() {
        return model;
    }

    /**
     * The mutable simulation state.
     *
     * <p>Exposed so that a renderer (e.g. the MuJoCo visualizer) can be
     * attached to this environment.</p>
     *
     * @return the simulation state
     */
    public MuJoCo.Simulation getSimulation() {
        return data;
    }

    /**
     * The number of MuJoCo internal steps per Gymnasium step.
     *
     * @return the frame skip
     */
    public int getFrameSkip() {
        return frameSkip;
    }

    /**
     * Set the generalized-position and velocity vectors.
     *
     * <p>Python: {@code MujocoEnv.set_state(qpos, qvel)} — including the
     * trailing {@code mj_forward} call, which recomputes the derived
     * quantities.</p>
     *
     * @param qpos the generalized positions
     * @param qvel the velocities
     */
    public void setState(double[] qpos, double[] qvel) {
        data.setQpos(qpos);
        data.setQvel(qvel);
        // Python: `if self.model.na == 0: self.data.act[:] = None`
        // — a no-op for a zero-length actuator vector.
        // Python: `mujoco.mj_forward(self.model, self.data)`
        data.forward();
    }

    /**
     * Apply a control and advance the simulation by {@code frameSkip} steps.
     *
     * <p>Python: {@code do_simulation(ctrl, self.frame_skip)}.</p>
     *
     * @param ctrl the control vector (length must equal {@code nu})
     */
    public void doSimulation(double[] ctrl) {
        if (ctrl == null || ctrl.length != model.nu()) {
            throw new IllegalArgumentException("Action dimension mismatch. Expected "
                    + model.nu() + ", found " + (ctrl == null ? "null" : ctrl.length));
        }
        // Python: `self.data.ctrl[:] = ctrl`
        data.setCtrl(ctrl);
        // Python: `mujoco.mj_step(self.model, self.data, nstep=n_frames)`
        data.step(frameSkip);
        // Python: `mujoco.mj_rnePostConstraint(self.model, self.data)`
        data.rnePostConstraint();
    }

    /**
     * The concatenated position/velocity state vector.
     *
     * <p>Python: {@code state_vector()}.</p>
     *
     * @return {@code [qpos…, qvel…]}
     */
    public double[] stateVector() {
        double[] qpos = data.qpos();
        double[] qvel = data.qvel();
        double[] out = new double[qpos.length + qvel.length];
        System.arraycopy(qpos, 0, out, 0, qpos.length);
        System.arraycopy(qvel, 0, out, qpos.length, qvel.length);
        return out;
    }

    /**
     * Draw the initial state perturbation.
     *
     * <p>Python's {@code reset_model} typically does:</p>
     *
     * <pre>{@code
     *   qpos = self.init_qpos + self.np_random.uniform(size=self.model.nq, low=-0.01, high=0.01)
     *   qvel = self.init_qvel + self.np_random.uniform(size=self.model.nv, low=-0.01, high=0.01)
     * }</pre>
     *
     * @param low  the lower bound of the perturbation
     * @param high the upper bound of the perturbation
     * @return the perturbed vector, of length {@code n}
     */
    protected double[] perturb(int n, double low, double high) {
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            out[i] = ctx.uniform(low, high);
        }
        return out;
    }

    /**
     * The world-space position of a named body.
     *
     * <p>Python: {@code self.data.body(body_name).xpos}.</p>
     *
     * @param bodyName the body name (e.g. {@code "torso"})
     * @return the 3-vector {@code [x, y, z]}
     */
    public double[] getBodyCom(String bodyName) {
        return bodyCom(bodyName);
    }

    /**
     * The world-space position of a named body.
     *
     * <p>Python: {@code self.data.body(body_name).xpos}.</p>
     *
     * @param bodyName the body name (e.g. {@code "torso"})
     * @return the 3-vector {@code [x, y, z]}
     */
    protected double[] bodyCom(String bodyName) {
        int id = model.bodyId(bodyName);
        if (id < 0) {
            throw new IllegalArgumentException("No body named '" + bodyName + "' in the model");
        }
        double[] xpos = data.bodyXpos();
        return new double[]{xpos[id * 3], xpos[id * 3 + 1], xpos[id * 3 + 2]};
    }

    /**
     * The world-space position of a named site.
     *
     * <p>Python: {@code self.data.site_xpos[site_id]}.</p>
     *
     * @param siteName the site name
     * @return the 3-vector {@code [x, y, z]}
     */
    protected double[] siteXpos(String siteName) {
        int id = model.siteId(siteName);
        if (id < 0) {
            throw new IllegalArgumentException("No site named '" + siteName + "' in the model");
        }
        double[] p = data.siteXpos();
        return new double[]{p[id * 3], p[id * 3 + 1], p[id * 3 + 2]};
    }

    /**
     * The XY position of the first site.
     *
     * <p>Python: {@code x, _, y = self.data.site_xpos[0]}.</p>
     *
     * @return {@code [x, y]}
     */
    protected double[] siteXpos0XY() {
        double[] p = data.siteXpos();
        return new double[]{p[0], p[2]};
    }

    /**
     * Clip every element of {@code a} into {@code [-limit, limit]}.
     *
     * <p>Python: {@code np.clip(a, -10, 10)}.</p>
     *
     * @param a     the source array
     * @param limit the symmetric limit
     * @return a new clipped array
     */
    protected static double[] clip(double[] a, double limit) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = Math.max(-limit, Math.min(limit, a[i]));
        }
        return out;
    }

    /**
     * Concatenate several arrays.
     *
     * <p>Python: {@code np.concatenate([...])}.</p>
     *
     * @param arrays the arrays to join
     * @return the joined array
     */
    protected static double[] concat(double[]... arrays) {
        int n = 0;
        for (double[] a : arrays) {
            n += a.length;
        }
        double[] out = new double[n];
        int off = 0;
        for (double[] a : arrays) {
            System.arraycopy(a, 0, out, off, a.length);
            off += a.length;
        }
        return out;
    }

    /**
     * The Euclidean norm of a vector.
     *
     * <p>Python: {@code np.linalg.norm(v, ord=2)}.</p>
     *
     * @param v the vector
     * @return the 2-norm
     */
    protected static double norm(double[] v) {
        double s = 0.0;
        for (double x : v) {
            s += x * x;
        }
        return Math.sqrt(s);
    }

    /**
     * The sum of the squares of a vector.
     *
     * <p>Python: {@code np.sum(np.square(a))}.</p>
     *
     * @param v the vector
     * @return the sum of squares
     */
    protected static double sumSquares(double[] v) {
        double s = 0.0;
        for (double x : v) {
            s += x * x;
        }
        return s;
    }

    /**
     * @return true if every component of {@code a} is finite
     */
    protected static boolean allFinite(double[] a) {
        for (double v : a) {
            if (!Double.isFinite(v)) {
                return false;
            }
        }
        return true;
    }

    @Override
    public DoubleBox getObservationSpace() {
        return observationSpace;
    }

    @Override
    public DoubleBox getActionSpace() {
        DoubleBox installed = actionSpaceHolder;
        return installed != null ? installed : actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of(
                "render_modes", new String[]{"human", "rgb_array", "depth_array", "rgbd_tuple"},
                "render_fps", 25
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
}
