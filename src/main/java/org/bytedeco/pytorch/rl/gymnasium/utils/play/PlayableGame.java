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
package org.bytedeco.pytorch.rl.gymnasium.utils.play;

import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.event.Event;
import org.bytedeco.pytorch.rl.pygame.event.EventType;
import org.bytedeco.pytorch.rl.pygame.key.KeyConstants;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Wraps an environment allowing keyboard inputs to interact with the
 * environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/utils/play.py}
 * {@code class PlayableGame}:</p>
 *
 * <pre>{@code
 * class PlayableGame:
 *     def __init__(self, env, keys_to_action=None, zoom=None):
 *         if env.render_mode not in {"rgb_array", "rgb_array_list"}:
 *             raise ValueError(...)
 *         if zoom is not None and zoom <= 0:
 *             raise ValueError(f"Zoom must be a positive float, got {zoom}")
 *
 *         self.env = env
 *         self.relevant_keys = self._get_relevant_keys(keys_to_action)
 *         # Store the immutable base video size to prevent cumulative scaling drift
 *         self.original_video_size = self._get_video_size(zoom)
 *         self.video_size = self.original_video_size
 *         self.screen = pygame.display.set_mode(self.video_size, pygame.RESIZABLE)
 *         self.pressed_keys = set()
 *         self.running = True
 *
 *     def _get_relevant_keys(self, keys_to_action=None) -> set[int]:
 *         if keys_to_action is None:
 *             if self.env.has_wrapper_attr("get_keys_to_action"):
 *                 keys_to_action = self.env.get_wrapper_attr("get_keys_to_action")()
 *             else:
 *                 raise MissingKeysToAction(...)
 *         if not isinstance(keys_to_action, dict):
 *             raise TypeError(...)
 *         relevant_keys = set(sum((list(k) for k in keys_to_action.keys()), []))
 *         return relevant_keys
 *
 *     def _get_video_size(self, zoom=None) -> tuple[int, int]:
 *         rendered = self.env.render()
 *         if isinstance(rendered, list):
 *             rendered = rendered[-1]
 *         video_size = (rendered.shape[1], rendered.shape[0])
 *         if zoom is not None:
 *             video_size = (int(video_size[0] * zoom), int(video_size[1] * zoom))
 *         return video_size
 *
 *     def process_event(self, event) -> None:
 *         if event.type == pygame.KEYDOWN:
 *             if event.key in self.relevant_keys:
 *                 self.pressed_keys.add(event.key)
 *             elif event.key == pygame.K_ESCAPE:
 *                 self.running = False
 *         elif event.type == pygame.KEYUP:
 *             if event.key in self.relevant_keys:
 *                 self.pressed_keys.discard(event.key)
 *         elif event.type == pygame.QUIT:
 *             self.running = False
 *         elif event.type == pygame.WINDOWRESIZED:
 *             scale_width = event.x / self.original_video_size[0]
 *             scale_height = event.y / self.original_video_size[1]
 *             scale = min(scale_height, scale_width)
 *             self.video_size = (
 *                 round(scale * self.original_video_size[0]),
 *                 round(scale * self.original_video_size[1]),
 *             )
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class PlayableGame<ObsType, ActType> {

    /** The wrapped environment. */
    private final Env<ObsType, ActType> env;

    /** The keys that trigger an action. */
    private final Set<Integer> relevantKeys = new LinkedHashSet<>();

    /** The immutable base video size, used to prevent cumulative scaling drift. */
    private final int[] originalVideoSize;

    /** The current video size. */
    private int[] videoSize;

    /** The rendering screen. */
    private Surface screen;

    /** The keys that are currently pressed. */
    private final Set<Integer> pressedKeys = new LinkedHashSet<>();

    /** Whether the game loop is still running. */
    private boolean running = true;

    /**
     * Create a playable game.
     *
     * @param env the environment to play
     * @param keysToAction the mapping from key combinations to actions, or
     *                     {@code null} to use the environment's own mapping
     * @param zoom the zoom factor applied to the rendered frame, or
     *             {@code null} for no zoom
     * @throws IllegalArgumentException if the render mode is not supported, or
     *                                  the zoom is not positive
     * @throws MissingKeysToAction if the environment has no key-to-action
     *                             mapping and none was supplied
     */
    public PlayableGame(Env<ObsType, ActType> env,
                         Map<Object, ActType> keysToAction,
                         Double zoom) {
        if (env.getRenderMode() == null
                || !(env.getRenderMode().equals("rgb_array") || env.getRenderMode().equals("rgb_array_list"))) {
            throw new IllegalArgumentException(
                    "PlayableGame wrapper works only with rgb_array and rgb_array_list render modes, "
                            + "but your environment render_mode = " + env.getRenderMode() + ".");
        }
        if (zoom != null && zoom <= 0.0) {
            throw new IllegalArgumentException("Zoom must be a positive float, got " + zoom);
        }
        this.env = env;

        Map<Object, ActType> mapping = keysToAction;
        if (mapping == null) {
            Object fromEnv = env.hasWrapperAttr("get_keys_to_action")
                    ? env.getWrapperAttr("get_keys_to_action") : null;
            if (fromEnv == null) {
                EnvSpec<?, ?> spec = env.getSpec();
                throw new MissingKeysToAction(
                        (spec != null ? spec.getId() : "The environment")
                                + " does not have explicit key to action mapping, "
                                + "please specify one manually, `play(env, keys_to_action=...)`");
            }
            @SuppressWarnings("unchecked")
            Map<Object, ActType> cast = (Map<Object, ActType>) fromEnv;
            mapping = cast;
        }
        this.relevantKeys.addAll(getRelevantKeys(mapping));

        this.originalVideoSize = getVideoSize(zoom);
        this.videoSize = this.originalVideoSize.clone();
        Display.init();
        this.screen = Display.set_mode(videoSize[0], videoSize[1], Display.RESIZABLE);
    }

    /**
     * Create a playable game without a zoom factor.
     *
     * @param env the environment to play
     * @param keysToAction the mapping from key combinations to actions
     */
    public PlayableGame(Env<ObsType, ActType> env, Map<Object, ActType> keysToAction) {
        this(env, keysToAction, null);
    }

    /**
     * Collect the keys that trigger an action.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code PlayableGame._get_relevant_keys}.</p>
     *
     * @param keysToAction the key-to-action mapping
     * @return the relevant key codes
     */
    public static Set<Integer> getRelevantKeys(Map<?, ?> keysToAction) {
        Set<Integer> relevant = new LinkedHashSet<>();
        for (Object key : keysToAction.keySet()) {
            if (key instanceof Integer) {
                relevant.add((Integer) key);
            } else if (key instanceof int[]) {
                for (int k : (int[]) key) {
                    relevant.add(k);
                }
            } else if (key instanceof Object[]) {
                for (Object k : (Object[]) key) {
                    if (k instanceof Number) {
                        relevant.add(((Number) k).intValue());
                    }
                }
            } else if (key instanceof String) {
                for (char c : ((String) key).toCharArray()) {
                    relevant.add((int) c);
                }
            } else {
                throw new IllegalArgumentException(
                        "Keys in keys_to_action must be integers or strings, got "
                                + key.getClass().getSimpleName());
            }
        }
        return relevant;
    }

    /**
     * Compute the video size of the rendered frame.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code PlayableGame._get_video_size}.</p>
     *
     * <p>★ Note ★ — upstream reads the size straight off the rendered
     * array's {@code shape}, i.e. {@code (rendered.shape[1], rendered.shape[0])}
     * = {@code (width, height)}.  The Java port flattens the frame into a
     * {@code byte[]}, so the shape is recovered from
     * {@link Env#getRenderFrameSize()} — falling back to the ambiguous
     * square-root heuristic only when the environment cannot report it.</p>
     *
     * @param zoom the zoom factor, or {@code null} for no zoom
     * @return the {@code {width, height}} pair
     */
    public int[] getVideoSize(Double zoom) {
        Object rendered = env.render();
        if (rendered instanceof List) {
            List<?> list = (List<?>) rendered;
            if (!list.isEmpty()) {
                rendered = list.get(list.size() - 1);
            }
        }
        int[] size = frameSize(rendered);
        int width = size[0];
        int height = size[1];
        if (zoom != null) {
            width = (int) (width * zoom);
            height = (int) (height * zoom);
        }
        return new int[]{width, height};
    }

    /**
     * Determine the {@code {width, height}} of a rendered frame.
     *
     * @param rendered the rendered frame
     * @return the {@code {width, height}} pair
     */
    private int[] frameSize(Object rendered) {
        int[] declared = env.getRenderFrameSize();
        if (declared != null && declared.length == 2 && declared[0] > 0 && declared[1] > 0) {
            return declared;
        }
        if (!(rendered instanceof byte[])) {
            throw new IllegalStateException(
                "Expected the rendered frame to be a numpy array, actual type: "
                        + (rendered == null ? "null" : rendered.getClass().getSimpleName()));
        }
        int pixels = ((byte[]) rendered).length / 3;
        int width = (int) Math.round(Math.sqrt(pixels));
        if (width < 1) {
            width = 1;
        }
        int height = Math.max(1, pixels / width);
        return new int[]{width, height};
    }

    /**
     * Process a PyGame event.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code PlayableGame.process_event}.  In particular, this keeps track of
     * which buttons are currently pressed and exits the game loop when the
     * window is closed.</p>
     *
     * @param event the event to process
     */
    public void processEvent(Event event) {
        if (event == null) {
            return;
        }
        if (event.type == EventType.KEYDOWN) {
            Object key = event.attr("key");
            int code = key instanceof Number ? ((Number) key).intValue() : -1;
            if (relevantKeys.contains(code)) {
                pressedKeys.add(code);
            } else if (code == KeyConstants.K_ESCAPE) {
                running = false;
            }
        } else if (event.type == EventType.KEYUP) {
            Object key = event.attr("key");
            int code = key instanceof Number ? ((Number) key).intValue() : -1;
            if (relevantKeys.contains(code)) {
                pressedKeys.remove(code);
            }
        } else if (event.type == EventType.QUIT) {
            running = false;
        } else if (event.type == EventType.WINDOWEVENT) {
            // ★ Python parity — compute the maximum video size that fits into
            // the new window, scaled relative to the *immutable* original size
            // to prevent cumulative drift.
            Object x = event.attr("x");
            Object y = event.attr("y");
            if (x instanceof Number && y instanceof Number) {
                double scaleWidth = ((Number) x).doubleValue() / originalVideoSize[0];
                double scaleHeight = ((Number) y).doubleValue() / originalVideoSize[1];
                double scale = Math.min(scaleHeight, scaleWidth);
                videoSize = new int[]{
                        (int) Math.round(scale * originalVideoSize[0]),
                        (int) Math.round(scale * originalVideoSize[1])};
            }
        }
    }

    /**
     * The wrapped environment.
     *
     * @return the environment
     */
    public Env<ObsType, ActType> getEnv() {
        return env;
    }

    /**
     * The keys that trigger an action.
     *
     * @return the relevant keys
     */
    public Set<Integer> getRelevantKeys() {
        return relevantKeys;
    }

    /**
     * The immutable base video size.
     *
     * @return the {@code {width, height}} pair
     */
    public int[] getOriginalVideoSize() {
        return originalVideoSize.clone();
    }

    /**
     * The current video size.
     *
     * @return the {@code {width, height}} pair
     */
    public int[] getVideoSize() {
        return videoSize.clone();
    }

    /**
     * The rendering screen.
     *
     * @return the screen
     */
    public Surface getScreen() {
        return screen;
    }

    /**
     * The keys that are currently pressed.
     *
     * @return the pressed keys
     */
    public Set<Integer> getPressedKeys() {
        return pressedKeys;
    }

    /**
     * Whether the game loop is still running.
     *
     * @return {@code true} while running
     */
    public boolean isRunning() {
        return running;
    }

    /**
     * Stop the game loop.
     */
    public void stop() {
        running = false;
    }

    /**
     * Build the key-to-action mapping used by the game loop.
     *
     * <p>★ Python parity ★ — upstream normalises every key combination into
     * a sorted tuple of key codes so that the lookup
     * {@code key_code_to_action[tuple(sorted(pressed_keys))]} is
     * order-independent.</p>
     *
     * @param keysToAction the raw key-to-action mapping
     * @return the normalised mapping
     */
    public static <T> Map<int[], T> normaliseKeysToAction(Map<?, ? extends T> keysToAction) {
        Map<int[], T> out = new LinkedHashMap<>();
        for (Map.Entry<?, ? extends T> entry : keysToAction.entrySet()) {
            Object key = entry.getKey();
            int[] combination;
            if (key instanceof Integer) {
                combination = new int[]{(Integer) key};
            } else if (key instanceof int[]) {
                combination = ((int[]) key).clone();
            } else if (key instanceof Object[]) {
                Object[] objs = (Object[]) key;
                combination = new int[objs.length];
                for (int i = 0; i < objs.length; i++) {
                    combination[i] = objs[i] instanceof Number
                            ? ((Number) objs[i]).intValue() : (int) objs[i].toString().charAt(0);
                }
            } else if (key instanceof String) {
                String s = (String) key;
                combination = new int[s.length()];
                for (int i = 0; i < s.length(); i++) {
                    combination[i] = s.charAt(i);
                }
            } else {
                throw new IllegalArgumentException(
                        "Keys in keys_to_action must be integers or strings, got "
                                + key.getClass().getSimpleName());
            }
            java.util.Arrays.sort(combination);
            out.put(combination, entry.getValue());
        }
        return out;
    }
}
