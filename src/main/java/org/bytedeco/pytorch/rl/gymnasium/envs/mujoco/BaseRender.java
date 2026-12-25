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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.mujoco.mjModel;
import org.bytedeco.mujoco.mjrRect;
import org.bytedeco.mujoco.mjvCamera;
import org.bytedeco.mujoco.mjvGeom;
import org.bytedeco.mujoco.mjvOption;
import org.bytedeco.mujoco.mjvPerturb;
import org.bytedeco.mujoco.mjvScene;

/**
 * Render context superclass for offscreen and window rendering.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/mujoco/mujoco_rendering.py}
 * {@code class BaseRender}:</p>
 *
 * <pre>{@code
 * class BaseRender:
 *     def __init__(self, model, data, width, height, max_geom=1000, visual_options=None):
 *         self.model = model
 *         self.data = data
 *         self._markers = []
 *         self._overlays = {}
 *         self.viewport = mujoco.MjrRect(0, 0, width, height)
 *         self.scn = mujoco.MjvScene(self.model, max_geom)
 *         self.cam = mujoco.MjvCamera()
 *         self.vopt = mujoco.MjvOption()
 *         self.pert = mujoco.MjvPerturb()
 *         if visual_options is None:
 *             visual_options = {}
 *         for flag, value in visual_options.items():
 *             self.vopt.flags[flag] = value
 *         self.make_context_current()
 *         self.con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
 *         self._set_mujoco_buffer()
 *
 *     def _set_mujoco_buffer(self):
 *         raise NotImplementedError
 *
 *     def make_context_current(self):
 *         raise NotImplementedError
 *
 *     def add_overlay(self, gridpos, text1, text2):
 *         if gridpos not in self._overlays:
 *             self._overlays[gridpos] = ["", ""]
 *         self._overlays[gridpos][0] += text1 + "\n"
 *         self._overlays[gridpos][1] += text2 + "\n"
 *
 *     def add_marker(self, **marker_params):
 *         self._markers.append(marker_params)
 * }</pre>
 *
 * <p>★ Note ★ — the Java port delegates the actual OpenGL / Filament work to
 * {@link org.bytedeco.mujoco.render.MuJoCoRenderer}, which already owns the
 * {@code mjvScene} / {@code mjvCamera} / {@code mjrContext} lifetime.  This
 * class therefore keeps the <i>upstream data model</i> (the marker and
 * overlay lists) and forwards the rendering to the underlying renderer.</p>
 */
public abstract class BaseRender implements AutoCloseable {

    /** The compiled model. */
    protected final mjModel model;

    /** The simulation state. */
    protected final Object data;

    /** The visual scene. */
    protected final mjvScene scene;

    /** The scene camera. */
    protected final mjvCamera camera;

    /** The visualisation options. */
    protected final mjvOption options;

    /** The camera perturbation state. */
    protected final mjvPerturb perturb;

    /** The viewport of the rendering context. */
    protected final mjrRect viewport;

    /** The pending markers, in insertion order. */
    protected final List<Map<String, Object>> markers = new ArrayList<>();

    /** The pending overlays, keyed by grid position. */
    protected final Map<Integer, String[]> overlays = new LinkedHashMap<>();

    /** The maximum number of geometries to render. */
    protected final int maxGeom;

    /**
     * Create a render context.
     *
     * @param model         the compiled model
     * @param data          the simulation state
     * @param width         the width of the rendering context
     * @param height        the height of the rendering context
     * @param maxGeom       the maximum number of geometries to render
     * @param visualOptions the visualisation flags to apply
     */
    protected BaseRender(mjModel model, Object data, int width, int height,
                         int maxGeom, Map<Integer, Boolean> visualOptions) {
        this.model = model;
        this.data = data;
        this.maxGeom = maxGeom;

        this.viewport = new mjrRect();
        this.viewport.left(0);
        this.viewport.bottom(0);
        this.viewport.width(width);
        this.viewport.height(height);

        this.scene = new mjvScene();
        this.camera = new mjvCamera();
        this.options = new mjvOption();
        this.perturb = new mjvPerturb();

        if (visualOptions != null) {
            for (Map.Entry<Integer, Boolean> e : visualOptions.entrySet()) {
                this.options.flags(e.getKey(), e.getValue() ? (byte) 1 : (byte) 0);
            }
        }
        makeContextCurrent();
    }

    /**
     * Python's {@code _set_mujoco_buffer()} — bind the framebuffer.
     *
     * <p>Subclasses must implement this.</p>
     */
    public abstract void setMujocoBuffer();

    /**
     * Python's {@code make_context_current()} — make the OpenGL context
     * current on the calling thread.
     *
     * <p>Subclasses must implement this.</p>
     */
    public abstract void makeContextCurrent();

    /**
     * Python's {@code add_overlay(gridpos, text1, text2)} — overlay text on
     * the scene.
     *
     * @param gridpos the grid position of the overlay
     * @param text1   the first line of text
     * @param text2   the second line of text
     */
    public void addOverlay(int gridpos, String text1, String text2) {
        String[] entry = overlays.get(gridpos);
        if (entry == null) {
            entry = new String[]{"", ""};
            overlays.put(gridpos, entry);
        }
        entry[0] = entry[0] + text1 + "\n";
        entry[1] = entry[1] + text2 + "\n";
    }

    /**
     * Python's {@code add_marker(**marker_params)} — queue a marker.
     *
     * @param markerParams the marker parameters
     */
    public void addMarker(Map<String, Object> markerParams) {
        markers.add(new LinkedHashMap<>(markerParams));
    }

    /**
     * Python's {@code _add_marker_to_scene(marker)} — add a marker to the
     * visual scene.
     *
     * @param marker the marker parameters
     * @throws RuntimeException if the scene has run out of geometries
     */
    public void addMarkerToScene(Map<String, Object> marker) {
        if (scene.ngeom() >= scene.maxgeom()) {
            throw new RuntimeException("Ran out of geoms. maxgeom: " + scene.maxgeom());
        }
        addMarkerToSceneImpl(marker);
        scene.ngeom(scene.ngeom() + 1);
    }

    /**
     * The actual marker upload — implemented by the concrete viewers.
     *
     * @param marker the marker parameters
     */
    protected abstract void addMarkerToSceneImpl(Map<String, Object> marker);

    /**
     * Python's {@code _legacy_add_marker_to_scene(marker)} — add a marker
     * using the pre-MuJoCo-3.2 geometry API.
     *
     * <p>MuJoCo 3.2 introduced breaking changes to the visual geometries API,
     * so the legacy path writes the fields of the {@code mjvGeom} struct
     * directly.</p>
     *
     * @param marker the marker parameters
     */
    public void legacyAddMarkerToScene(Map<String, Object> marker) {
        mjvGeom g = scene.geoms();
        g = g.position(scene.ngeom());

        // default values.
        g.dataid(-1);
        g.objtype(org.bytedeco.mujoco.global.mujoco.mjOBJ_UNKNOWN);
        g.objid(-1);
        g.category(org.bytedeco.mujoco.global.mujoco.mjCAT_DECOR);
        g.texid(-1);
        g.texuniform(0);
        g.texrepeat(0, 1);
        g.texrepeat(1, 1);
        g.emission(0);
        g.specular(0.5f);
        g.shininess(0.5f);
        g.reflectance(0);
        g.type(org.bytedeco.mujoco.global.mujoco.mjGEOM_BOX);
        for (int i = 0; i < 3; i++) {
            g.size(i, 0.1f);
            g.mat(i, i == 0 || i == 4 ? 1f : 0f);
        }
        for (int i = 0; i < 4; i++) {
            g.rgba(i, 1f);
        }

        for (Map.Entry<String, Object> e : marker.entrySet()) {
            Object value = e.getValue();
            if (value instanceof Number) {
                continue; // handled by the concrete viewer
            }
            if (value instanceof String) {
                if (!"label".equals(e.getKey())) {
                    throw new IllegalArgumentException(
                            "Only label is a string in mjtGeom.");
                }
            } else if (!(value instanceof List) && !value.getClass().isArray()) {
                throw new IllegalArgumentException(
                        "mjtGeom has attr " + e.getKey() + " but type "
                                + value.getClass().getSimpleName() + " is invalid");
            }
        }
        addMarkerToSceneImpl(marker);
        scene.ngeom(scene.ngeom() + 1);
    }

    /**
     * The pending markers.
     *
     * @return a copy of the marker list
     */
    public List<Map<String, Object>> getMarkers() {
        return new ArrayList<>(markers);
    }

    /**
     * The pending overlays.
     *
     * @return the overlay map
     */
    public Map<Integer, String[]> getOverlays() {
        return new LinkedHashMap<>(overlays);
    }

    /**
     * The scene camera.
     *
     * @return the camera
     */
    public mjvCamera getCam() {
        return camera;
    }

    /**
     * The visualisation options.
     *
     * @return the options
     */
    public mjvOption getVopt() {
        return options;
    }

    /**
     * The camera perturbation state.
     *
     * @return the perturbation state
     */
    public mjvPerturb getPert() {
        return perturb;
    }

    /**
     * The viewport of the rendering context.
     *
     * @return the viewport
     */
    public mjrRect getViewport() {
        return viewport;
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
     * Python's {@code close()} — release the rendering resources.
     */
    @Override
    public abstract void close();
}
