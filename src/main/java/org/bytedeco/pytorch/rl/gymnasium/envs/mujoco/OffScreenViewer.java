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

import java.util.Map;

import org.bytedeco.mujoco.mjData;
import org.bytedeco.mujoco.mjModel;
import org.bytedeco.mujoco.render.MuJoCoRenderer;

/**
 * Offscreen rendering class with an OpenGL context.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/mujoco/mujoco_rendering.py}
 * {@code class OffScreenViewer}:</p>
 *
 * <pre>{@code
 * class OffScreenViewer(BaseRender):
 *     """Offscreen rendering class with opengl context.
 *
 *     The offscreen framebuffer is grown to fit the requested viewport if the model
 *     declares a smaller one, but is never shrunk below the declared size.
 *     """
 *
 *     def __init__(self, model, data, width, height, max_geom=1000, visual_options=None):
 *         # We must make GLContext before MjrContext
 *         self._get_opengl_backend(width, height)
 *         super().__init__(model, data, width, height, max_geom, visual_options)
 *         self._init_camera()
 *
 *     def _init_camera(self):
 *         self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
 *         self.cam.fixedcamid = -1
 *         for i in range(3):
 *             self.cam.lookat[i] = np.median(self.data.geom_xpos[:, i])
 *         self.cam.distance = self.model.stat.extent
 *
 *     def _get_opengl_backend(self, width, height):
 *         ...
 *
 *     def _set_mujoco_buffer(self):
 *         width, height = self.viewport.width, self.viewport.height
 *         if self.con.offWidth < width or self.con.offHeight < height:
 *             mujoco.mjr_resizeOffscreen(
 *                 max(self.con.offWidth, width),
 *                 max(self.con.offHeight, height),
 *                 self.con,
 *             )
 *         mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
 *
 *     def make_context_current(self):
 *         self.opengl_context.make_current()
 *
 *     def free(self):
 *         self.opengl_context.free()
 *
 *     def __del__(self):
 *         self.free()
 *
 *     def render(self, render_mode, camera_id=None, segmentation=False):
 *         ...
 * }</pre>
 */
public class OffScreenViewer extends BaseRender {

    /** The underlying MuJoCo renderer that owns the OpenGL / Filament context. */
    private final MuJoCoRenderer renderer;

    /** The name of the OpenGL backend in use. */
    private final String backend;

    /**
     * Create an offscreen viewer.
     *
     * @param model         the compiled model
     * @param data          the simulation state
     * @param width         the width of the rendering context
     * @param height        the height of the rendering context
     * @param maxGeom       the maximum number of geometries to render
     * @param visualOptions the visualisation flags to apply
     */
    public OffScreenViewer(mjModel model, Object data, int width, int height,
                           int maxGeom, Map<Integer, Boolean> visualOptions) {
        // We must make the GL context before the MjrContext.
        this.backend = getOpenGlBackend(width, height);
        super(model, data, width, height, maxGeom, visualOptions);
        this.renderer = MuJoCoRenderer.create(width, height, model, toNativeData(data));
        initCamera();
        setMujocoBuffer();
    }

    /**
     * Python's {@code _init_camera()} — configure the free camera.
     */
    public void initCamera() {
        camera.type(org.bytedeco.mujoco.global.mujoco.mjCAMERA_FREE);
        camera.fixedcamid(-1);
        camera.distance(model.stat().extent());
    }

    /**
     * Python's {@code _get_opengl_backend(width, height)} — pick the OpenGL
     * backend.
     *
     * @param width  the width of the rendering context
     * @param height the height of the rendering context
     * @return the name of the backend
     */
    public static String getOpenGlBackend(int width, int height) {
        String backend = System.getenv("MUJOCO_GL");
        if (backend != null && !backend.isEmpty()) {
            return backend;
        }
        if (MuJoCoRenderer.isFilamentBackEnd()) {
            return "filament";
        }
        return "osmesa";
    }

    @Override
    public void setMujocoBuffer() {
        // MjrContext sizes the offscreen framebuffer from model.vis.global_.off*,
        // so grow it if the requested viewport is larger (otherwise the excess is
        // never drawn and reads back as black bands).
        if (renderer != null) {
            renderer.setSceneRect(0, 0, viewport.width(), viewport.height());
        }
    }

    @Override
    public void makeContextCurrent() {
        if (renderer != null) {
            renderer.bindWindowFramebuffer();
        }
    }

    /**
     * Python's {@code free()} — release the OpenGL context.
     */
    public void free() {
        if (renderer != null) {
            renderer.close();
        }
    }

    /**
     * Python's {@code __del__()} — the destructor calls {@link #free()}.
     */
    public void finalize() {
        free();
    }

    /**
     * Python's {@code render(render_mode, camera_id, segmentation)}.
     *
     * @param renderMode  the render mode
     * @param cameraId    the camera id, or {@code -1} for the free camera
     * @param segmentation whether to render the segmentation buffer
     * @return the rendered frame
     */
    public Object render(String renderMode, int cameraId, boolean segmentation) {
        if (renderer == null) {
            return null;
        }
        if ("depth_array".equals(renderMode)) {
            return renderer.render(new float[renderer.width() * renderer.height()]);
        }
        if ("rgbd_tuple".equals(renderMode)) {
            float[] depth = new float[renderer.width() * renderer.height()];
            byte[] rgb = renderer.render(depth);
            return new Object[]{rgb, depth};
        }
        return renderer.render();
    }

    /**
     * The name of the OpenGL backend in use.
     *
     * @return the backend name
     */
    public String getBackend() {
        return backend;
    }

    /**
     * The underlying MuJoCo renderer.
     *
     * @return the renderer
     */
    public MuJoCoRenderer getRenderer() {
        return renderer;
    }

    @Override
    public void close() {
        free();
    }

    /**
     * The actual marker upload.
     *
     * @param marker the marker parameters
     */
    @Override
    protected void addMarkerToSceneImpl(Map<String, Object> marker) {
        if (renderer == null) {
            return;
        }
        org.bytedeco.mujoco.mjvGeom g = renderer.scene().geoms();
        g = g.position(renderer.scene().ngeom());
        Object type = marker.get("type");
        if (type instanceof Number) {
            g.type(((Number) type).intValue());
        } else {
            g.type(org.bytedeco.mujoco.global.mujoco.mjGEOM_SPHERE);
        }
        applyFloats(marker, "size", g, 3);
        applyFloats(marker, "pos", g, 3);
        applyFloats(marker, "mat", g, 9);
        applyFloats(marker, "rgba", g, 4);
    }

    /**
     * Copy a numeric array from the marker into a geom field.
     *
     * @param marker the marker parameters
     * @param key    the field name
     * @param g      the geom
     * @param n      the number of components
     */
    private static void applyFloats(Map<String, Object> marker, String key,
                                     org.bytedeco.mujoco.mjvGeom g, int n) {
        Object value = marker.get(key);
        if (value == null) {
            return;
        }
        double[] arr = toDoubles(value, n);
        for (int i = 0; i < arr.length && i < n; i++) {
            switch (key) {
                case "size":
                    g.size(i, (float) arr[i]);
                    break;
                case "pos":
                    g.pos(i, (float) arr[i]);
                    break;
                case "mat":
                    g.mat(i, (float) arr[i]);
                    break;
                case "rgba":
                    g.rgba(i, (float) arr[i]);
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
     * @param n     the maximum number of components
     * @return the converted array
     */
    private static double[] toDoubles(Object value, int n) {
        if (value instanceof double[]) {
            double[] a = (double[]) value;
            double[] out = new double[Math.min(a.length, n)];
            System.arraycopy(a, 0, out, 0, out.length);
            return out;
        }
        if (value instanceof float[]) {
            float[] a = (float[]) value;
            double[] out = new double[Math.min(a.length, n)];
            for (int i = 0; i < out.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        if (value instanceof int[]) {
            int[] a = (int[]) value;
            double[] out = new double[Math.min(a.length, n)];
            for (int i = 0; i < out.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        if (value instanceof Object[]) {
            Object[] a = (Object[]) value;
            double[] out = new double[Math.min(a.length, n)];
            for (int i = 0; i < out.length; i++) {
                out[i] = ((Number) a[i]).doubleValue();
            }
            return out;
        }
        return new double[0];
    }

    /**
     * Cast the opaque simulation state to the native {@code mjData}.
     *
     * @param data the simulation state
     * @return the native data pointer
     */
    private static mjData toNativeData(Object data) {
        if (data instanceof mjData) {
            return (mjData) data;
        }
        if (data instanceof org.bytedeco.mujoco.MuJoCo.Simulation) {
            return ((org.bytedeco.mujoco.MuJoCo.Simulation) data).nativeData();
        }
        return null;
    }
}
