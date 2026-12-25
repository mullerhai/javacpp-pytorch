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
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.mujoco.mjModel;
import org.bytedeco.mujoco.render.MuJoCoRenderer;

/**
 * The MuJoCo renderer manager class for every MuJoCo environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/mujoco/mujoco_rendering.py}
 * {@code class MujocoRenderer}:</p>
 *
 * <pre>{@code
 * class MujocoRenderer:
 *     """This is the MuJoCo renderer manager class for every MuJoCo environment.
 *
 *     The class has two main public methods available:
 *     - :meth:`render` - Renders the environment in four possible modes:
 *       "human", "rgb_array", "depth_array", or "rgbd_tuple"
 *     - :meth:`close` - Closes all contexts initialized with the renderer
 *     """
 *
 *     def __init__(self, model, data, default_cam_config=None, width=None,
 *                  height=None, max_geom=1000, camera_id=None, camera_name=None,
 *                  visual_options=None):
 *         self.model = model
 *         self.data = data
 *         self._viewers = {}
 *         self.viewer = None
 *         self.default_cam_config = default_cam_config
 *         self.width = width
 *         self.height = height
 *         self.max_geom = max_geom
 *         self._vopt = visual_options or {}
 *
 *         if camera_id is not None and camera_name is not None:
 *             raise ValueError(
 *                 "Both `camera_id` and `camera_name` cannot be specified at the same time."
 *             )
 *
 *         no_camera_specified = camera_name is None and camera_id is None
 *         if no_camera_specified:
 *             camera_name = "track"
 *
 *         if camera_id is None:
 *             self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
 *             if no_camera_specified and self.camera_id != -1:
 *                 self.camera_id = -1
 *         else:
 *             self.camera_id = camera_id
 *
 *     def render(self, render_mode):
 *         ...
 *
 *     def _get_viewer(self, render_mode):
 *         ...
 *
 *     def _set_cam_config(self):
 *         ...
 *
 *     def close(self):
 *         for _, viewer in self._viewers.items():
 *             viewer.close()
 * }</pre>
 */
public class MujocoRenderer implements AutoCloseable {

    /** The compiled model. */
    private final mjModel model;

    /** The simulation state. */
    private final Object data;

    /** The viewers, keyed by render mode. */
    private final Map<String, BaseRender> viewers = new LinkedHashMap<>();

    /** The currently active viewer. */
    private BaseRender viewer;

    /** The default camera configuration. */
    private final Map<String, Object> defaultCamConfig;

    /** The width of the rendering context. */
    private final int width;

    /** The height of the rendering context. */
    private final int height;

    /** The maximum number of geometries to render. */
    private final int maxGeom;

    /** The visualisation flags to apply. */
    private final Map<Integer, Boolean> visualOptions;

    /** The id of the camera to render from, or {@code -1} for the free camera. */
    private int cameraId;

    /**
     * Create a MuJoCo renderer manager.
     *
     * @param model            the compiled model
     * @param data             the simulation state
     * @param defaultCamConfig the default camera configuration
     * @param width            the width of the rendering context
     * @param height           the height of the rendering context
     * @param maxGeom          the maximum number of geometries to render
     * @param cameraId         the camera id, or {@code null} to resolve it
     * @param cameraName       the camera name, or {@code null}
     * @param visualOptions    the visualisation flags to apply
     */
    public MujocoRenderer(mjModel model, Object data,
                          Map<String, Object> defaultCamConfig,
                          Integer width, Integer height, int maxGeom,
                          Integer cameraId, String cameraName,
                          Map<Integer, Boolean> visualOptions) {
        if (cameraId != null && cameraName != null) {
            throw new IllegalArgumentException(
                    "Both `camera_id` and `camera_name` cannot be specified at the same time.");
        }
        this.model = model;
        this.data = data;
        this.defaultCamConfig = defaultCamConfig;
        this.width = width == null ? 0 : width;
        this.height = height == null ? 0 : height;
        this.maxGeom = maxGeom;
        this.visualOptions = visualOptions == null ? new LinkedHashMap<>() : visualOptions;

        boolean noCameraSpecified = cameraName == null && cameraId == null;
        if (noCameraSpecified) {
            cameraName = "track";
        }

        if (cameraId == null) {
            int resolved = resolveCameraId(cameraName);
            this.cameraId = resolved;
            // If a model camera was resolved (camera_id != -1), using it as a
            // FIXED camera ignores any user-provided default_camera_config values
            // (distance, elevation, etc.). Force FREE camera so that the config
            // takes effect, and rely on default_camera_config (e.g. trackbodyid)
            // for tracking behaviour.
            if (noCameraSpecified && resolved != -1) {
                this.cameraId = -1;
            }
        } else {
            this.cameraId = cameraId;
        }
    }

    /**
     * Create a MuJoCo renderer manager with the upstream defaults.
     *
     * @param model the compiled model
     * @param data  the simulation state
     */
    public MujocoRenderer(mjModel model, Object data) {
        this(model, data, null, null, null, 1000, null, null, null);
    }

    /**
     * Resolve a camera name into a camera id.
     *
     * @param cameraName the camera name
     * @return the camera id, or {@code -1} if it does not exist
     */
    private int resolveCameraId(String cameraName) {
        try {
            return org.bytedeco.mujoco.global.mujoco.mj_name2id(
                    model, org.bytedeco.mujoco.global.mujoco.mjOBJ_CAMERA, cameraName);
        } catch (Throwable t) {
            return -1;
        }
    }

    /**
     * Python's {@code render(render_mode)} — render a frame in a specific
     * format and camera view.
     *
     * @param renderMode the format to render the frame in: {@code "human"},
     *                   {@code "rgb_array"}, {@code "depth_array"} or
     *                   {@code "rgbd_tuple"}
     * @return the rendered frame, or {@code null} for the {@code "human"} mode
     */
    public Object render(String renderMode) {
        if (!"human".equals(renderMode) && (width == 0 || height == 0)) {
            throw new IllegalStateException(
                    "The width: " + width + " and height: " + height
                            + " cannot be `None` when the render_mode is not `human`.");
        }
        BaseRender v = getViewer(renderMode);
        if (v instanceof OffScreenViewer) {
            return ((OffScreenViewer) v).render(renderMode, cameraId, false);
        }
        ((WindowViewer) v).render();
        return null;
    }

    /**
     * Python's {@code _get_viewer(render_mode)} — initialise and return the
     * viewer class matching the render mode.
     *
     * @param renderMode the render mode
     * @return the viewer
     */
    public BaseRender getViewer(String renderMode) {
        BaseRender v = viewers.get(renderMode);
        if (v == null) {
            if ("human".equals(renderMode)) {
                v = new WindowViewer(model, data, width, height, maxGeom, visualOptions);
            } else if ("rgb_array".equals(renderMode)
                    || "depth_array".equals(renderMode)
                    || "rgbd_tuple".equals(renderMode)) {
                v = new OffScreenViewer(model, data, width, height, maxGeom, visualOptions);
            } else {
                throw new IllegalArgumentException(
                        "Unexpected mode: " + renderMode
                                + ", expected modes: human, rgb_array, depth_array, or rgbd_tuple");
            }
            // Add default camera parameters
            setCamConfig(v);
            viewers.put(renderMode, v);
        }
        this.viewer = v;
        // Other renderers or applications can change the current OpenGL context.
        v.makeContextCurrent();
        return v;
    }

    /**
     * Python's {@code _set_cam_config()} — set the default camera parameters.
     */
    public void setCamConfig() {
        setCamConfig(viewer);
    }

    /**
     * Python's {@code _set_cam_config()} — set the default camera parameters
     * on a specific viewer.
     *
     * @param v the viewer to configure
     */
    public void setCamConfig(BaseRender v) {
        if (v == null || defaultCamConfig == null) {
            return;
        }
        org.bytedeco.mujoco.mjvCamera cam = v.getCam();
        for (Map.Entry<String, Object> e : defaultCamConfig.entrySet()) {
            Object value = e.getValue();
            switch (e.getKey()) {
                case "distance":
                    cam.distance(((Number) value).doubleValue());
                    break;
                case "azimuth":
                    cam.azimuth(((Number) value).doubleValue());
                    break;
                case "elevation":
                    cam.elevation(((Number) value).doubleValue());
                    break;
                case "lookat":
                    double[] lookat = toDoubleArray(value);
                    for (int i = 0; i < lookat.length && i < 3; i++) {
                        cam.lookat(i, lookat[i]);
                    }
                    break;
                case "type":
                    cam.type(((Number) value).intValue());
                    break;
                case "fixedcamid":
                    cam.fixedcamid(((Number) value).intValue());
                    break;
                case "trackbodyid":
                    cam.trackbodyid(((Number) value).intValue());
                    break;
                default:
                    break;
            }
        }
    }

    /**
     * Convert an array-like value into a {@code double[]}.
     *
     * @param value the value
     * @return the converted array
     */
    private static double[] toDoubleArray(Object value) {
        if (value instanceof double[]) {
            return (double[]) value;
        }
        if (value instanceof float[]) {
            float[] f = (float[]) value;
            double[] out = new double[f.length];
            for (int i = 0; i < f.length; i++) {
                out[i] = f[i];
            }
            return out;
        }
        if (value instanceof int[]) {
            int[] f = (int[]) value;
            double[] out = new double[f.length];
            for (int i = 0; i < f.length; i++) {
                out[i] = f[i];
            }
            return out;
        }
        if (value instanceof Object[]) {
            Object[] f = (Object[]) value;
            double[] out = new double[f.length];
            for (int i = 0; i < f.length; i++) {
                out[i] = ((Number) f[i]).doubleValue();
            }
            return out;
        }
        return new double[0];
    }

    /**
     * The id of the camera to render from.
     *
     * @return the camera id, or {@code -1} for the free camera
     */
    public int getCameraId() {
        return cameraId;
    }

    /**
     * The currently active viewer.
     *
     * @return the viewer
     */
    public BaseRender getViewer() {
        return viewer;
    }

    /**
     * The viewers, keyed by render mode.
     *
     * @return the viewer map
     */
    public Map<String, BaseRender> getViewers() {
        return new LinkedHashMap<>(viewers);
    }

    /**
     * The width of the rendering context.
     *
     * @return the width
     */
    public int getWidth() {
        return width;
    }

    /**
     * The height of the rendering context.
     *
     * @return the height
     */
    public int getHeight() {
        return height;
    }

    /**
     * The maximum number of geometries to render.
     *
     * @return the maximum geometry count
     */
    public int getMaxGeom() {
        return maxGeom;
    }

    /**
     * Python's {@code close()} — close the OpenGL rendering contexts of all
     * viewer modes.
     */
    @Override
    public void close() {
        for (BaseRender v : viewers.values()) {
            v.close();
        }
        viewers.clear();
        viewer = null;
    }

    /**
     * The underlying native renderer, if one has been created.
     *
     * @return the native renderer or {@code null}
     */
    public MuJoCoRenderer nativeRenderer() {
        if (viewer instanceof OffScreenViewer) {
            return ((OffScreenViewer) viewer).getRenderer();
        }
        if (viewer instanceof WindowViewer) {
            return ((WindowViewer) viewer).getRenderer();
        }
        return null;
    }
}
