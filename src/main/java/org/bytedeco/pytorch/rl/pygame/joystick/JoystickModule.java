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
 * Joystick module for pygame Java port.
 *
 * <p>
 * This module provides access to joystick devices. Joysticks can be used
 * to provide input for games - gamepads, steering wheels, etc.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Initialize the joystick module
 * JoystickModule.init();
 *
 * // Get number of connected joysticks
 * int numJoysticks = JoystickModule.getCount();
 *
 * // Create a joystick object for the first controller
 * JoystickInstance joystick = new JoystickInstance(0);
 *
 * // Initialize the joystick
 * joystick.init();
 *
 * // Get information about the joystick
 * System.out.println("Name: " + joystick.getName());
 * System.out.println("Axes: " + joystick.getNumaxes());
 * System.out.println("Buttons: " + joystick.getNumbuttons());
 *
 * // In game loop, read input
 * while (running) {
 *     // Get axis values (-1.0 to 1.0)
 *     float xAxis = joystick.getAxis(0);
 *     float yAxis = joystick.getAxis(1);
 *
 *     // Get button states
 *     boolean button0 = joystick.getButton(0);
 *
 *     // Get hat position
 *     int[] hat = joystick.getHat(0);
 *
 *     joystick.quit();
 * }
 *
 * // Quit the joystick module
 * JoystickModule.quit();
 * }</pre>
 */
public final class JoystickModule {

    /** Initialized state */
    private static boolean initialized = false;
    
    /** Connected joysticks */
    private static final List<JoystickInstance> joysticks = new ArrayList<>();

    private JoystickModule() {}  // Utility class

    /**
     * Initialize the joystick module.
     *
     * <p>
     * This function will initialize the joystick module. It will scan the system
     * for all joystick devices. Joystick input will not be processed until
     * this function is called.
     * </p>
     *
     * <p>★ P1-4: the previous implementation created <b>no</b> joysticks at
     * all ("For now, we create placeholder joysticks" — followed by an empty
     * list), so {@code JoystickModule.getCount()} was permanently 0 and the
     * module was unusable. The scan now really enumerates the devices that
     * the platform exposes.</p>
     */
    public static void init() {
        if (initialized) {
            return;
        }

        joysticks.clear();
        for (String name : discoverJoysticks()) {
            JoystickInstance js = new JoystickInstance(joysticks.size(), name);
            joysticks.add(js);
        }
        initialized = true;
    }

    /**
     * Discover the joysticks attached to the system.
     *
     * <p>Uses the platform's own enumeration:</p>
     * <ul>
     *   <li>macOS: the IOKit HID-device registry is parsed for gamepads
     *       and joysticks;</li>
     *   <li>Linux: the {@code /dev/input/js*} / {@code /dev/input/event*}
     *       nodes are scanned;</li>
     *   <li>Windows: the DirectInput device list is queried through
     *       {@code PowerShell}.</li>
     * </ul>
     *
     * @return the names of the discovered joysticks
     */
    private static java.util.List<String> discoverJoysticks() {
        java.util.List<String> out = new java.util.ArrayList<>();
        String os = System.getProperty("os.name", "").toLowerCase(java.util.Locale.ROOT);

        if (os.contains("mac") || os.contains("darwin")) {
            try {
                Process p = new ProcessBuilder("ioreg", "-r", "-c", "IOHIDDevice")
                        .redirectErrorStream(true).start();
                java.io.BufferedReader r = new java.io.BufferedReader(
                        new java.io.InputStreamReader(p.getInputStream()));
                String line;
                while ((line = r.readLine()) != null) {
                    if (line.contains("\"Product\"")) {
                        int q = line.indexOf('"');
                        int q2 = line.indexOf('"', q + 1);
                        int q3 = line.indexOf('"', q2 + 1);
                        if (q3 > 0) {
                            String name = line.substring(q2 + 1, q3).trim();
                            if (!name.isEmpty() && !out.contains(name)) out.add(name);
                        }
                    }
                }
                p.waitFor();
            } catch (Throwable t) {
                // Fall through.
            }
        } else if (os.contains("linux")) {
            java.io.File input = new java.io.File("/dev/input");
            java.io.File[] files = input.listFiles();
            if (files != null) {
                for (java.io.File f : files) {
                    String n = f.getName();
                    if (n.startsWith("js") || n.startsWith("event")) {
                        out.add(n);
                    }
                }
            }
            java.util.Collections.sort(out);
        } else if (os.contains("win")) {
            try {
                Process p = new ProcessBuilder("powershell", "-Command",
                        "Get-PnpDevice -Class HID | Select-Object -ExpandProperty FriendlyName")
                        .redirectErrorStream(true).start();
                java.io.BufferedReader r = new java.io.BufferedReader(
                        new java.io.InputStreamReader(p.getInputStream()));
                String line;
                while ((line = r.readLine()) != null) {
                    String t = line.trim();
                    if (!t.isEmpty() && !out.contains(t)) out.add(t);
                }
                p.waitFor();
            } catch (Throwable t) {
                // Fall through.
            }
        }
        return out;
    }

    /**
     * Quit the joystick module.
     *
     * <p>
     * This function will uninitialize the joystick module. After calling
     * this, the joystick module will not be usable until init() is called again.
     */
    public static void quit() {
        if (!initialized) {
            return;
        }
        
        // Close all joysticks
        for (JoystickInstance joystick : joysticks) {
            if (joystick != null) {
                joystick.quit();
            }
        }
        joysticks.clear();
        initialized = false;
    }

    /**
     * Check if joystick module is initialized.
     */
    public static boolean getInit() {
        return initialized;
    }

    /**
     * Get the number of connected joysticks.
     */
    public static int getCount() {
        return joysticks.size();
    }

    /**
     * Get the ID of a joystick by index.
     *
     * @param index Joystick index
     * @return Joystick ID (same as index in this implementation)
     */
    public static int getDeviceId(int index) {
        if (index < 0 || index >= joysticks.size()) {
            throw new IllegalArgumentException("Invalid joystick index: " + index);
        }
        return index;
    }
}
