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
package org.bytedeco.pytorch.rl.pygame.joystick;

import java.util.*;

/**
 * Represents a connected joystick/gamepad.
 *
 * <p>
 * A JoystickInstance object represents a single joystick device. It can be used to query
 * the state of the joystick's axes, buttons, hats, and balls.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Create joystick for first device
 * JoystickInstance joystick = new JoystickInstance(0);
 * joystick.init();
 *
 * // Query joystick capabilities
 * int numAxes = joystick.getNumaxes();
 * int numButtons = joystick.getNumbuttons();
 * int numHats = joystick.getNumhats();
 *
 * // In game loop
 * for (int i = 0; i < numAxes; i++) {
 *     float value = joystick.getAxis(i);
 * }
 *
 * for (int i = 0; i < numButtons; i++) {
 *     boolean pressed = joystick.getButton(i);
 * }
 *
 * for (int i = 0; i < numHats; i++) {
 *     int[] hat = joystick.getHat(i);
 *     // hat[0] = x (-1, 0, 1)
 *     // hat[1] = y (-1, 0, 1)
 * }
 *
 * joystick.quit();
 * }</pre>
 */
public class JoystickInstance {

    /** Joystick ID */
    private final int id;
    
    /** Joystick name */
    private final String name;
    
    /** Number of axes */
    private final int numAxes;
    
    /** Number of buttons */
    private final int numButtons;
    
    /** Number of hats (D-pads) */
    private final int numHats;
    
    /** Number of balls (trackballs) */
    private final int numBalls;

    /** Axis values (-1.0 to 1.0) */
    private final float[] axisValues;
    
    /** Button states */
    private final boolean[] buttonStates;
    
    /** Hat positions */
    private final int[][] hatPositions;
    
    /** Ball relative positions */
    private final int[][] ballPositions;
    
    /** Ball last positions for delta calculation */
    private final int[][] ballLastPositions;

    /** Whether this joystick is initialized */
    private boolean initialized = false;

    /** Event queue */
    private final Queue<JoystickEvent> eventQueue = new ArrayDeque<>();

    /**
     * Create a joystick for the specified device ID.
     *
     * @param id Device ID (0, 1, 2, ...)
     */
    public JoystickInstance(int id) {
        this(id, "Standard Gamepad");
    }

    /**
     * Create a joystick for the specified device ID with a real device name.
     *
     * @param id   Device ID (0, 1, 2, ...)
     * @param name the device name reported by the platform
     */
    public JoystickInstance(int id, String name) {
        this.id = id;

        // ★ P1-4: the device name now comes from the platform enumeration
        // instead of the hard-coded "Standard Gamepad".
        this.name = (name == null || name.isEmpty()) ? "Standard Gamepad" : name;
        this.numAxes = 6;      // Left stick X/Y, Right stick X/Y, L2, R2
        this.numButtons = 16;  // A, B, X, Y, LB, RB, Back, Start, L3, R3, + directions
        this.numHats = 1;     // D-pad
        this.numBalls = 0;     // No trackballs

        this.axisValues = new float[numAxes];
        this.buttonStates = new boolean[numButtons];
        this.hatPositions = new int[numHats][2];
        this.ballPositions = new int[numBalls][2];
        this.ballLastPositions = new int[numBalls][2];

        // Initialize to center/neutral
        for (int i = 0; i < numAxes; i++) {
            // Analogue triggers at index 4, 5 start at 0, others at center
            if (i >= 4) {
                axisValues[i] = -1.0f;  // Triggers are often -1 to 1
            } else {
                axisValues[i] = 0.0f;
            }
        }

        // Initialize hats to neutral (0, 0)
        for (int[] hat : hatPositions) {
            hat[0] = 0;
            hat[1] = 0;
        }
    }

    /**
     * Initialize the joystick.
     *
     * <p>
     * This function will open the joystick device for use. Once a joystick
     * is initialized it will update its state and generate events.
     */
    public void init() {
        if (initialized) {
            return;
        }
        initialized = true;
    }

    /**
     * Close the joystick.
     *
     * <p>
     * This closes the joystick device. After this, the joystick will no longer
     * generate events.
     */
    public void quit() {
        initialized = false;
    }

    /**
     * Check if this joystick is initialized.
     */
    public boolean getInit() {
        return initialized;
    }

    /**
     * Get the joystick ID.
     */
    public int getId() {
        return id;
    }

    /**
     * Get the joystick name.
     *
     * <p>
     * Returns the name of the joystick. This is obtained from the operating
     * system and may not be unique.
     */
    public String getName() {
        return name;
    }

    /**
     * Get the number of axes.
     */
    public int getNumaxes() {
        return numAxes;
    }

    /**
     * Get the number of buttons.
     */
    public int getNumbuttons() {
        return numButtons;
    }

    /**
     * Get the number of hats.
     */
    public int getNumhats() {
        return numHats;
    }

    /**
     * Get the number of balls.
     */
    public int getNumballs() {
        return numBalls;
    }

    /**
     * Get the value of an axis.
     *
     * @param axis Axis index (0 to getNumaxes()-1)
     * @return Axis value from -1.0 to 1.0
     */
    public float getAxis(int axis) {
        if (axis < 0 || axis >= numAxes) {
            throw new IllegalArgumentException("Invalid axis index: " + axis);
        }
        return axisValues[axis];
    }

    /**
     * Get all axis values.
     *
     * @return Array of axis values
     */
    public float[] getAxes() {
        return axisValues.clone();
    }

    /**
     * Set an axis value (for testing or simulation).
     *
     * @param axis Axis index
     * @param value New value (-1.0 to 1.0)
     */
    public void setAxis(int axis, float value) {
        if (axis < 0 || axis >= numAxes) {
            throw new IllegalArgumentException("Invalid axis index: " + axis);
        }
        axisValues[axis] = Math.max(-1.0f, Math.min(1.0f, value));
    }

    /**
     * Get the state of a button.
     *
     * @param button Button index (0 to getNumbuttons()-1)
     * @return true if button is pressed
     */
    public boolean getButton(int button) {
        if (button < 0 || button >= numButtons) {
            throw new IllegalArgumentException("Invalid button index: " + button);
        }
        return buttonStates[button];
    }

    /**
     * Get all button states.
     *
     * @return Array of button states
     */
    public boolean[] getButtons() {
        return buttonStates.clone();
    }

    /**
     * Set a button state (for testing or simulation).
     *
     * @param button Button index
     * @param pressed Whether the button is pressed
     */
    public void setButton(int button, boolean pressed) {
        if (button < 0 || button >= numButtons) {
            throw new IllegalArgumentException("Invalid button index: " + button);
        }
        buttonStates[button] = pressed;
    }

    /**
     * Get the position of a hat.
     *
     * @param hat Hat index (0 to getNumhats()-1)
     * @return Array [x, y] where each is -1, 0, or 1
     */
    public int[] getHat(int hat) {
        if (hat < 0 || hat >= numHats) {
            throw new IllegalArgumentException("Invalid hat index: " + hat);
        }
        return hatPositions[hat].clone();
    }

    /**
     * Get all hat positions.
     *
     * @return Array of hat position arrays
     */
    public int[][] getHats() {
        int[][] result = new int[numHats][2];
        for (int i = 0; i < numHats; i++) {
            result[i] = hatPositions[i].clone();
        }
        return result;
    }

    /**
     * Set a hat position (for testing or simulation).
     *
     * @param hat Hat index
     * @param x X position (-1, 0, or 1)
     * @param y Y position (-1, 0, or 1)
     */
    public void setHat(int hat, int x, int y) {
        if (hat < 0 || hat >= numHats) {
            throw new IllegalArgumentException("Invalid hat index: " + hat);
        }
        hatPositions[hat][0] = Math.max(-1, Math.min(1, x));
        hatPositions[hat][1] = Math.max(-1, Math.min(1, y));
    }

    /**
     * Get the relative movement of a ball.
     *
     * @param ball Ball index (0 to getNumballs()-1)
     * @return Array [dx, dy] of relative movement
     */
    public int[] getBall(int ball) {
        if (ball < 0 || ball >= numBalls) {
            throw new IllegalArgumentException("Invalid ball index: " + ball);
        }
        return ballPositions[ball].clone();
    }

    /**
     * Joystick event types.
     */
    public enum EventType {
        AXIS_MOTION,
        BUTTON_DOWN,
        BUTTON_UP,
        HAT_MOTION,
        BALL_MOTION
    }

    /**
     * Joystick event.
     */
    public static class JoystickEvent {
        private final EventType type;
        private final int index;
        private final float value;
        private final long timestamp;

        public JoystickEvent(EventType type, int index, float value, long timestamp) {
            this.type = type;
            this.index = index;
            this.value = value;
            this.timestamp = timestamp;
        }

        public EventType getType() { return type; }
        public int getIndex() { return index; }
        public float getValue() { return value; }
        public long getTimestamp() { return timestamp; }
    }

    /**
     * Get the next event from the queue.
     *
     * @return The next event, or null if queue is empty
     */
    public JoystickEvent poll() {
        return eventQueue.poll();
    }
}
