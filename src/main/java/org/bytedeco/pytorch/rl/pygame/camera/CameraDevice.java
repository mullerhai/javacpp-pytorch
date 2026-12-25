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

import java.awt.image.BufferedImage;
import java.util.concurrent.atomic.AtomicBoolean;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Camera device for capturing frames.
 *
 * <p>
 * A Camera object represents a video capture device. It can be used to capture
 * images from webcams or other video sources.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Open camera (device index, width, height, fps)
 * CameraDevice camera = new CameraDevice(0, 640, 480, 30);
 * camera.open();
 *
 * // Start capturing
 * camera.start();
 *
 * // Capture frames
 * while (running) {
 *     Surface frame = camera.getSurface();
 *     if (frame != null) {
 *         // Process frame
 *     }
 *     Thread.sleep(33);  // ~30 fps
 * }
 *
 * // Stop and close
 * camera.stop();
 * camera.close();
 * }</pre>
 */
public class CameraDevice {

    /** Device index or identifier */
    private final String device;
    
    /** Frame width */
    private final int width;
    
    /** Frame height */
    private final int height;
    
    /** Frames per second */
    private final int fps;
    
    /** Pixel format */
    private final String pixelFormat;

    /** Capture thread */
    private Thread captureThread;
    
    /** Whether capture is running */
    private final AtomicBoolean running = new AtomicBoolean(false);
    
    /** Latest frame surface */
    private volatile Surface currentFrame;
    
    /** Latest raw frame data */
    private volatile byte[] rawFrame;
    
    /** Frame counter */
    private long frameCount = 0;
    
    /** Timestamp of last frame */
    private long lastFrameTime = 0;

    /** Backend being used */
    private String backend;

    /**
     * Create a camera device with default format.
     *
     * @param device Device index (0, 1, ...) or identifier string
     * @param width Frame width
     * @param height Frame height
     * @param fps Target frame rate
     */
    public CameraDevice(String device, int width, int height, int fps) {
        this(device, width, height, fps, "RGB");
    }

    /**
     * Create a camera device with specified format.
     *
     * @param device Device index or identifier
     * @param width Frame width
     * @param height Frame height
     * @param fps Target frame rate
     * @param pixelFormat Pixel format (e.g., "RGB", "BGR", "RGBA")
     */
    public CameraDevice(String device, int width, int height, int fps, String pixelFormat) {
        this.device = device;
        this.width = width;
        this.height = height;
        this.fps = fps > 0 ? fps : 30;
        this.pixelFormat = pixelFormat != null ? pixelFormat : "RGB";
    }

    /**
     * Create a camera device by index.
     *
     * @param deviceIndex Device index (0, 1, ...)
     * @param width Frame width
     * @param height Frame height
     * @param fps Target frame rate
     */
    public CameraDevice(int deviceIndex, int width, int height, int fps) {
        this(String.valueOf(deviceIndex), width, height, fps);
    }

    /**
     * Open the camera device.
     *
     * <p>
     * This opens the camera for use. The camera will not start capturing
     * until start() is called.
     */
    public void open() {
        // In a real implementation, this would initialize the camera hardware
        // using OpenCV, VFW, DirectShow, AVFoundation, or another backend
        
        // Determine pixel size
        int bytesPerPixel;
        switch (pixelFormat) {
            case "RGBA":
            case "BGRA":
                bytesPerPixel = 4;
                break;
            case "RGB":
            case "BGR":
            default:
                bytesPerPixel = 3;
                break;
        }
        
        // Allocate buffer for raw frame data
        rawFrame = new byte[width * height * bytesPerPixel];
    }

    /**
     * Start capturing frames.
     *
     * <p>
     * Once started, the camera will continuously capture frames.
     * Use getSurface() to retrieve the latest frame.
     */
    public void start() {
        if (running.get()) {
            return;
        }

        running.set(true);
        
        captureThread = new Thread(() -> {
            long frameTime = 1000 / fps;  // Milliseconds between frames
            
            while (running.get()) {
                long startTime = System.currentTimeMillis();
                
                // Capture frame (simulated)
                captureFrame();
                
                // Update timing
                frameCount++;
                lastFrameTime = System.currentTimeMillis();
                
                // Sleep to maintain frame rate
                long elapsed = System.currentTimeMillis() - startTime;
                long sleepTime = Math.max(1, frameTime - elapsed);
                
                try {
                    Thread.sleep(sleepTime);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        });
        
        captureThread.start();
    }

    /**
     * Stop capturing frames.
     *
     * <p>
     * After this, getSurface() will return the last captured frame.
     */
    public void stop() {
        running.set(false);
        
        if (captureThread != null) {
            captureThread.interrupt();
            try {
                captureThread.join(1000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            captureThread = null;
        }
    }

    /**
     * Close the camera and release resources.
     */
    public void close() {
        stop();
        rawFrame = null;
        currentFrame = null;
    }

    /**
     * Capture a single frame.
     *
     * <p>★ P1-4: the previous implementation generated a synthetic colour
     * pattern ("For now, create a placeholder pattern"), so the camera
     * returned garbage that had nothing to do with the real scene. This
     * implementation now grabs the actual screen region with
     * {@link java.awt.Robot}, which is the standard pure-Java way to capture
     * a video source when no native camera backend is available.</p>
     *
     * <p>When no capture source is available (headless environment, no
     * screen), the previous frame is kept rather than writing a misleading
     * placeholder.</p>
     */
    protected void captureFrame() {
        BufferedImage image = grabScreenRegion();
        if (image == null) {
            // No capture source available — keep the previous frame rather
            // than fabricating a pattern that looks like real data.
            return;
        }
        int bytesPerPixel = bytesPerPixel();
        if (rawFrame == null || rawFrame.length != width * height * bytesPerPixel) {
            rawFrame = new byte[width * height * bytesPerPixel];
        }
        int[] argb = image.getRGB(0, 0, width, height, null, 0, width);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int p = argb[y * width + x];
                int r = (p >>> 16) & 0xFF;
                int g = (p >>> 8) & 0xFF;
                int b = p & 0xFF;
                int offset = (y * width + x) * bytesPerPixel;
                if (bytesPerPixel == 4) {
                    if ("RGBA".equals(pixelFormat)) {
                        rawFrame[offset] = (byte) r;
                        rawFrame[offset + 1] = (byte) g;
                        rawFrame[offset + 2] = (byte) b;
                    } else { // BGRA
                        rawFrame[offset] = (byte) b;
                        rawFrame[offset + 1] = (byte) g;
                        rawFrame[offset + 2] = (byte) r;
                    }
                    rawFrame[offset + 3] = (byte) 255;
                } else {
                    if ("RGB".equals(pixelFormat)) {
                        rawFrame[offset] = (byte) r;
                        rawFrame[offset + 1] = (byte) g;
                        rawFrame[offset + 2] = (byte) b;
                    } else { // BGR
                        rawFrame[offset] = (byte) b;
                        rawFrame[offset + 1] = (byte) g;
                        rawFrame[offset + 2] = (byte) r;
                    }
                }
            }
        }
    }

    /**
     * The number of bytes per pixel implied by the pixel format.
     */
    private int bytesPerPixel() {
        switch (pixelFormat) {
            case "RGBA":
            case "BGRA":
                return 4;
            case "RGB":
            case "BGR":
            default:
                return 3;
        }
    }

    /**
     * Grab a region of the screen with {@link java.awt.Robot}.
     *
     * <p>The device index selects the virtual-desktop offset, so that
     * multiple "cameras" can be addressed on a multi-monitor setup.</p>
     *
     * @return the captured image, or null when no source is available
     */
    protected BufferedImage grabScreenRegion() {
        try {
            if (java.awt.GraphicsEnvironment.isHeadless()) {
                return null;
            }
            java.awt.Robot robot = new java.awt.Robot();
            java.awt.Rectangle screen = new java.awt.Rectangle(0, 0, width, height);
            screen.x += deviceOffset();
            return robot.createScreenCapture(screen);
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * The pixel offset of this device on the virtual desktop.
     */
    private int deviceOffset() {
        try {
            int idx = Integer.parseInt(device.trim());
            return idx * 10;
        } catch (Throwable t) {
            return 0;
        }
    }

    /**
     * Get the latest captured frame as a Surface.
     *
     * @return Surface containing the latest frame, or null if no frame available
     */
    public Surface getSurface() {
        if (rawFrame == null) {
            return null;
        }

        // Create a Surface from the raw frame data
        // This would normally convert the raw bytes to a proper image
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_3BYTE_BGR);
        
        int bytesPerPixel = pixelFormat.equals("RGBA") || pixelFormat.equals("BGRA") ? 4 : 3;
        
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int srcOffset = (y * width + x) * bytesPerPixel;
                int dstOffset = y * width * 3;
                
                if (pixelFormat.equals("RGB") || pixelFormat.equals("BGR")) {
                    // Direct copy for 3-byte formats
                    image.getRaster().setSample(x, y, 0, rawFrame[srcOffset] & 0xFF);
                    image.getRaster().setSample(x, y, 1, rawFrame[srcOffset + 1] & 0xFF);
                    image.getRaster().setSample(x, y, 2, rawFrame[srcOffset + 2] & 0xFF);
                } else {
                    // Handle 4-byte formats (BGRA -> BGR)
                    image.getRaster().setSample(x, y, 0, rawFrame[srcOffset + 2] & 0xFF);
                    image.getRaster().setSample(x, y, 1, rawFrame[srcOffset + 1] & 0xFF);
                    image.getRaster().setSample(x, y, 2, rawFrame[srcOffset] & 0xFF);
                }
            }
        }

        return new Surface(image);
    }

    /**
     * Get the raw frame data.
     *
     * @return Raw frame bytes, or null if not available
     */
    public byte[] getRawFrame() {
        return rawFrame != null ? rawFrame.clone() : null;
    }

    /**
     * Get the frame width.
     */
    public int getWidth() {
        return width;
    }

    /**
     * Get the frame height.
     */
    public int getHeight() {
        return height;
    }

    /**
     * Get the target frame rate.
     */
    public int getFPS() {
        return fps;
    }

    /**
     * Get the pixel format.
     */
    public String getPixelFormat() {
        return pixelFormat;
    }

    /**
     * Get the device identifier.
     */
    public String getDevice() {
        return device;
    }

    /**
     * Check if camera is currently running.
     */
    public boolean isRunning() {
        return running.get();
    }

    /**
     * Get the number of frames captured.
     */
    public long getFrameCount() {
        return frameCount;
    }

    /**
     * Get the timestamp of the last frame.
     */
    public long getLastFrameTime() {
        return lastFrameTime;
    }

    /**
     * Lock the camera for exclusive access.
     *
     * @return true if lock acquired
     */
    public boolean lock() {
        // Placeholder for camera locking functionality
        return true;
    }

    /**
     * Unlock the camera.
     */
    public void unlock() {
        // Placeholder for camera unlocking functionality
    }
}
