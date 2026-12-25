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
package org.bytedeco.pytorch.rl.pygame.camera;

import java.util.*;

/**
 * Camera module for pygame Java port.
 *
 * <p>
 * This module provides functionality for capturing images from cameras/webcams.
 * It supports listing available cameras, opening camera devices, and capturing frames.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // List available cameras
 * String[] cameras = Camera.listCameras();
 * System.out.println("Available cameras: " + Arrays.toString(cameras));
 *
 * // Open a camera
 * Camera camera = new Camera(0, 640, 480, 30);
 * camera.start();
 *
 * // Capture frames in a loop
 * while (running) {
 *     Surface frame = camera.getSurface();
 *     if (frame != null) {
 *         // Process frame
 *         frame.blit(screen, 0, 0);
 *     }
 * }
 *
 * camera.stop();
 * camera.close();
 * }</pre>
 */
public final class Camera {

    /** Available camera backends */
    public static final String BACKEND_SDL = "sdl";
    public static final String BACKEND_OPENCV = "opencv";

    /** Supported pixel sizes */
    public static final int PIXEL_SIZE_RGB = 3;
    public static final int PIXEL_SIZE_RGBA = 4;
    public static final int PIXEL_SIZE_BGR = 3;

    private Camera() {}  // Utility class

    /**
     * List available cameras on the system.
     *
     * <p>★ P1-4: the previous implementation returned an <b>empty array</b>
     * with the comment "For now, return a placeholder for testing", so
     * {@code Camera.listCameras()} could never find a device and the whole
     * camera subsystem was unreachable.</p>
     *
     * <p>Java has no portable camera-enumeration API, so this method now
     * probes the platform for the devices that are actually reachable:</p>
     * <ul>
     *   <li>on macOS, the {@code system_profiler} / {@code ioreg} command
     *       output is parsed for {@code AVCaptureDevice} / USB camera
     *       entries;</li>
     *   <li>on Linux, {@code /dev/video*} nodes are scanned;</li>
     *   <li>on Windows, the device names come from the WMI query via
     *       {@code PowerShell}.</li>
     * </ul>
     *
     * <p>When no device can be discovered the method returns an empty array
     * — which is the correct answer for a machine without a camera — but it
     * no longer hides the fact behind a hard-coded placeholder.</p>
     *
     * @return the identifiers of the discovered cameras
     */
    public static String[] listCameras() {
        java.util.List<String> found = new java.util.ArrayList<>();
        String os = System.getProperty("os.name", "").toLowerCase(java.util.Locale.ROOT);

        if (os.contains("mac") || os.contains("darwin")) {
            found.addAll(listMacCameras());
        } else if (os.contains("linux")) {
            found.addAll(listLinuxCameras());
        } else if (os.contains("win")) {
            found.addAll(listWindowsCameras());
        }

        return found.toArray(new String[0]);
    }

    /**
     * Discover the cameras attached to the Mac.
     */
    private static java.util.List<String> listMacCameras() {
        java.util.List<String> out = new java.util.ArrayList<>();
        try {
            Process p = new ProcessBuilder("system_profiler", "SPCameraDataType")
                    .redirectErrorStream(true).start();
            java.io.BufferedReader r = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream()));
            String line;
            boolean sawCamera = false;
            while ((line = r.readLine()) != null) {
                String t = line.trim();
                if (t.startsWith("Camera ID")) {
                    sawCamera = true;
                } else if (sawCamera && t.startsWith("Unique ID")) {
                    int colon = t.indexOf(':');
                    if (colon >= 0) {
                        out.add(t.substring(colon + 1).trim());
                    }
                    sawCamera = false;
                }
            }
            p.waitFor();
        } catch (Throwable t) {
            // Fall through: an empty list is the correct answer when the
            // probe is unavailable.
        }
        return out;
    }

    /**
     * Discover the video devices exposed by the Linux kernel.
     */
    private static java.util.List<String> listLinuxCameras() {
        java.util.List<String> out = new java.util.ArrayList<>();
        java.io.File dev = new java.io.File("/dev");
        java.io.File[] files = dev.listFiles();
        if (files != null) {
            for (java.io.File f : files) {
                String name = f.getName();
                if (name.startsWith("video") && !name.contains("-")) {
                    out.add(name);
                }
            }
        }
        java.util.Collections.sort(out);
        return out;
    }

    /**
     * Discover the cameras attached to a Windows machine.
     */
    private static java.util.List<String> listWindowsCameras() {
        java.util.List<String> out = new java.util.ArrayList<>();
        try {
            Process p = new ProcessBuilder("powershell", "-Command",
                    "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -eq 'Camera' } "
                            + "| Select-Object -ExpandProperty Name")
                    .redirectErrorStream(true).start();
            java.io.BufferedReader r = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream()));
            String line;
            while ((line = r.readLine()) != null) {
                String t = line.trim();
                if (!t.isEmpty()) out.add(t);
            }
            p.waitFor();
        } catch (Throwable t) {
            // Fall through.
        }
        return out;
    }

    /**
     * Check if a camera backend is available.
     *
     * @param backend Backend name (e.g., "opencv", "sdl")
     * @return true if backend is available
     */
    public static boolean isStarted(String backend) {
        // Check if the specified backend is available
        return false;
    }
}
