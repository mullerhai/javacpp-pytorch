/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.examples;

import org.bytedeco.mujoco.MuJoCo;
import org.bytedeco.mujoco.render.MuJoCoRendererBackend;
import org.bytedeco.mujoco.render.MuJoCoRendererFactory;
import org.bytedeco.mujoco.render.MuJoCoStudioViewer;

import javax.imageio.ImageIO;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Runs the real interactive Studio window for a few frames and captures
 * what the window actually shows.
 *
 * <p>★ Why this exists ★  The off-screen {@code renderFrame} path and the
 * interactive window share the drawing code but end up in different GL
 * buffers, so a snapshot can look perfect while the window shows
 * something else entirely.  This example opens the real window, lets it
 * draw, and then reads the window's own framebuffer back — the ground
 * truth.</p>
 *
 * <p>Usage: {@code ExampleSB3_MuJoCo_Go2StudioCapture [renderer] [out.png]}</p>
 */
public final class ExampleSB3_MuJoCo_Go2StudioCapture {

    /** The MJCF asset directory of the Go2 model. */
    private static final String GO2_DIR =
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/unitree_go2/";

    private ExampleSB3_MuJoCo_Go2StudioCapture() {
    }

    /**
     * Run the demo.
     *
     * @param args the renderer name and the output PNG path
     * @throws Exception if the viewer cannot be opened
     */
    public static void main(String[] args) throws Exception {
        MuJoCoRendererBackend backend = null;
        if (args.length > 0 && !args[0].isEmpty()) {
            backend = MuJoCoRendererBackend.parse(args[0]);
        }
        String out = args.length > 1 ? args[1] : "/tmp/go2_studio_window.png";

        System.out.println(MuJoCoRendererFactory.describe());

        Path dir = extractDir();
        Path xml = dir.resolve("scene.xml");
        if (!Files.exists(xml)) {
            xml = dir.resolve("go2.xml");
        }
        System.out.println("[Go2Capture] model: " + xml);

        try (MuJoCo.Model model = MuJoCo.Model.fromXml(xml.toString());
             MuJoCo.Simulation sim = model.makeSimulation()) {

            MuJoCoStudioViewer viewer = MuJoCoStudioViewer.create(
                    "MuJoCo Studio — Unitree Go2 ("
                            + (backend == null
                                    ? MuJoCoRendererFactory.activeBackend()
                                    : backend)
                            + ")",
                    model, sim, backend);

            // Run the real window for a while, then capture it.
            viewer.runFor(120);
            java.awt.image.BufferedImage img = viewer.captureLastFrame();
            if (img != null) {
                ImageIO.write(img, "png", new File(out));
                System.out.println("[Go2Capture] wrote " + out
                        + " (" + img.getWidth() + "x" + img.getHeight() + ")");
            } else {
                System.out.println("[Go2Capture] no frame captured");
            }
        }
    }

    /**
     * Extract the Go2 model directory to a temporary folder.
     *
     * @return the directory that holds {@code go2.xml}
     * @throws Exception if the resources cannot be extracted
     */
    private static Path extractDir() throws Exception {
        Path dir = Files.createTempDirectory("mujoco-go2-");
        dir.toFile().deleteOnExit();
        copyResourceDir(GO2_DIR, dir);
        if (!Files.exists(dir.resolve("go2.xml"))) {
            throw new IllegalStateException("go2.xml was not extracted to " + dir);
        }
        return dir;
    }

    /**
     * Copy a resource directory out of the classpath.
     *
     * @param resourcePath the absolute resource path
     * @param target       the directory to copy into
     * @throws Exception if the resources cannot be copied
     */
    private static void copyResourceDir(String resourcePath, Path target)
            throws Exception {
        java.net.URL url = ExampleSB3_MuJoCo_Go2StudioCapture.class
                .getResource(resourcePath);
        if (url == null) {
            throw new IllegalStateException("resource not found: " + resourcePath);
        }
        Path src = java.nio.file.Paths.get(url.toURI());
        copyDir(src, target);
    }

    /**
     * Recursively copy a directory.
     *
     * @param src the source directory
     * @param dst the destination directory
     * @throws Exception if the copy fails
     */
    private static void copyDir(Path src, Path dst) throws Exception {
        Files.createDirectories(dst);
        try (java.util.stream.Stream<Path> s = Files.walk(src)) {
            s.forEach(p -> {
                try {
                    Path t = dst.resolve(src.relativize(p).toString());
                    if (Files.isDirectory(p)) {
                        Files.createDirectories(t);
                    } else {
                        Files.createDirectories(t.getParent());
                        Files.copy(p, t,
                                java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                    }
                } catch (Exception ignored) {
                    // Best effort.
                }
            });
        }
    }
}
