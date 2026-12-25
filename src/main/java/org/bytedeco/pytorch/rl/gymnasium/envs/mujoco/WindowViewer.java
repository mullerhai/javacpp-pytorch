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

/**
 * On-screen rendering class with an OpenGL context.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/mujoco/mujoco_rendering.py}
 * {@code class WindowViewer}:</p>
 *
 * <pre>{@code
 * class WindowViewer(BaseRender):
 *     def __init__(self, model, data, width, height, max_geom=1000, visual_options=None):
 *         glfw = _import_glfw()
 *         glfw.init()
 *         ...
 *         super().__init__(model, data, width, height, max_geom, visual_options)
 *         self._init_camera()
 *
 *     def _set_mujoco_buffer(self):
 *         mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.con)
 *
 *     def make_context_current(self):
 *         glfw.make_context_current(self.window)
 *
 *     def free(self):
 *         if self.window is not None:
 *             glfw.destroy_window(self.window)
 *             self.window = None
 *             if self._exit_callback is not None:
 *                 glfw.set_window_should_close(self.window, True)
 *
 *     def __del__(self):
 *         self.free()
 *
 *     def render(self):
 *         ...
 *
 *     def close(self):
 *         ...
 *
 *     def _key_callback(self, window, key, scancode, action, mods): ...
 *     def _move_camera(self, action, rel_dx, rel_dy) -> None: ...
 *     def _cursor_pos_callback(self, window, xpos, ypos): ...
 *     def _mouse_button_callback(self, window, button, act, mods): ...
 *     def _scroll_callback(self, window, x_offset, y_offset): ...
 *     def _create_overlay(self): ...
 * }</pre>
 *
 * <p>★ Note ★ — the Java port delegates the actual windowing to the
 * {@code lwjgl} / GLFW bindings that ship with this project, and the
 * rendering to {@link org.bytedeco.mujoco.render.MuJoCoRenderer}.</p>
 */
public class WindowViewer extends BaseRender {

    /** The underlying MuJoCo renderer. */
    private final org.bytedeco.mujoco.render.MuJoCoRenderer renderer;

    /** Whether the window should be closed. */
    private boolean shouldClose = false;

    /** The last mouse x position. */
    private double lastMouseX = 0;

    /** The last mouse y position. */
    private double lastMouseY = 0;

    /**
     * Create a window viewer.
     *
     * @param model         the compiled model
     * @param data          the simulation state
     * @param width         the width of the window
     * @param height        the height of the window
     * @param maxGeom       the maximum number of geometries to render
     * @param visualOptions the visualisation flags to apply
     */
    public WindowViewer(org.bytedeco.mujoco.mjModel model, Object data,
                        int width, int height, int maxGeom,
                        Map<Integer, Boolean> visualOptions) {
        super(model, data, width, height, maxGeom, visualOptions);
        this.renderer = org.bytedeco.mujoco.render.MuJoCoRenderer.create(
                width, height, model, toNativeData(data));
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

    @Override
    public void setMujocoBuffer() {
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
     * Python's {@code free()} — destroy the window.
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
     * Python's {@code render()} — render one frame into the window.
     */
    public void render() {
        if (renderer != null) {
            renderer.render();
        }
    }

    @Override
    public void close() {
        free();
    }

    /**
     * Whether the window has been asked to close.
     *
     * @return {@code true} if the window should close
     */
    public boolean shouldClose() {
        return shouldClose;
    }

    /**
     * Python's {@code _key_callback(window, key, scancode, action, mods)}.
     *
     * @param key    the key code
     * @param scancode the platform scancode
     * @param action the key action
     * @param mods   the modifier keys
     */
    public void keyCallback(int key, int scancode, int action, int mods) {
        // Escape / Q quits, W/S control the camera distance.
        if (key == 256 || key == 81) { // GLFW_KEY_ESCAPE, GLFW_KEY_Q
            shouldClose = true;
        } else if (key == 87) { // GLFW_KEY_W
            camera.distance(camera.distance() * 0.9);
        } else if (key == 83) { // GLFW_KEY_S
            camera.distance(camera.distance() * 1.1);
        }
    }

    /**
     * Python's {@code _move_camera(action, rel_dx, rel_dy)}.
     *
     * @param action the mouse action
     * @param relDx  the relative x movement
     * @param relDy  the relative y movement
     */
    public void moveCamera(int action, double relDx, double relDy) {
        camera.azimuth(camera.azimuth() - relDx * 0.5);
        camera.elevation(camera.elevation() + relDy * 0.5);
    }

    /**
     * Python's {@code _cursor_pos_callback(window, xpos, ypos)}.
     *
     * @param xpos the mouse x position
     * @param ypos the mouse y position
     */
    public void cursorPosCallback(double xpos, double ypos) {
        double relDx = xpos - lastMouseX;
        double relDy = ypos - lastMouseY;
        lastMouseX = xpos;
        lastMouseY = ypos;
        moveCamera(0, relDx, relDy);
    }

    /**
     * Python's {@code _mouse_button_callback(window, button, act, mods)}.
     *
     * @param button the mouse button
     * @param act    the button action
     * @param mods   the modifier keys
     */
    public void mouseButtonCallback(int button, int act, int mods) {
        // Left drag rotates the camera; the drag itself is handled by
        // cursorPosCallback.
    }

    /**
     * Python's {@code _scroll_callback(window, x_offset, y_offset)}.
     *
     * @param window    the window handle
     * @param xOffset   the horizontal scroll offset
     * @param yOffset   the vertical scroll offset
     */
    public void scrollCallback(long window, double xOffset, double yOffset) {
        camera.distance(camera.distance() * Math.pow(1.05, yOffset));
    }

    /**
     * Python's {@code _create_overlay()} — build the help overlay.
     *
     * @return the overlay lines
     */
    public String[] createOverlay() {
        return new String[]{
                "W/S: zoom",
                "drag: rotate",
                "esc: quit"
        };
    }

    /**
     * The underlying MuJoCo renderer.
     *
     * @return the renderer
     */
    public org.bytedeco.mujoco.render.MuJoCoRenderer getRenderer() {
        return renderer;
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
    private static org.bytedeco.mujoco.mjData toNativeData(Object data) {
        if (data instanceof org.bytedeco.mujoco.mjData) {
            return (org.bytedeco.mujoco.mjData) data;
        }
        if (data instanceof org.bytedeco.mujoco.MuJoCo.Simulation) {
            return ((org.bytedeco.mujoco.MuJoCo.Simulation) data).nativeData();
        }
        return null;
    }
}
