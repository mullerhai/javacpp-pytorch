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

import java.io.File;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

import org.bytedeco.mujoco.MuJoCo;
import org.bytedeco.mujoco.render.MuJoCoRendererBackend;
import org.bytedeco.mujoco.render.MuJoCoRendererFactory;
import org.bytedeco.mujoco.render.MuJoCoStudioViewer;

/**
 * ★★ Unitree Go2 quadruped — MuJoCo Studio visualizer with a choice of
 * rendering back-ends ★★
 *
 * <p>Shows the <b>Unitree Go2 robot dog</b> (the 12-DOF quadruped from the
 * MuJoCo Menagerie) inside the full MuJoCo Studio interface: a menu bar at
 * the top, a status bar at the bottom, and a control panel on the right
 * with the Physics, Visualization, Camera, Model, Joint and Help
 * sections.</p>
 *
 * <h2>The two renderer options</h2>
 *
 * <dl>
 *   <dt>{@code classic}</dt>
 *   <dd>The classic fixed-function OpenGL renderer.  It is in every MuJoCo
 *       build and is what the public wheel ships.</dd>
 *
 *   <dt>{@code filament}</dt>
 *   <dd>Google's Filament <b>physically-based</b> renderer: per-material
 *       metalness and roughness, image-based lighting, soft shadows, bloom
 *       and tone mapping.  It is only present when MuJoCo was compiled with
 *       {@code -DMUJOCO_USE_FILAMENT=ON}; when it is not available the
 *       program says so and falls back to the classic renderer.</dd>
 * </dl>
 *
 * <h2>Usage</h2>
 *
 * <pre>
 *   java -XstartOnFirstThread -cp ... ExampleSB3_MuJoCo_Go2Studio \
 *        [renderer] [steps]
 *
 *   renderer: classic | filament   (default: the best available)
 *   steps:    how many simulation steps to run (default: 0 = forever)
 * </pre>
 *
 * <p><b>Note:</b> GLFW requires the JVM to be started with
 * {@code -XstartOnFirstThread}.</p>
 */
public final class ExampleSB3_MuJoCo_Go2Studio {

    /** The MJCF asset directory of the Go2 model. */
    private static final String GO2_DIR =
            "/org/bytedeco/pytorch/rl/gymnasium/mujoco/unitree_go2/";

    private ExampleSB3_MuJoCo_Go2Studio() {
    }

    /**
     * Run the demo.
     *
     * @param args the renderer name and the number of steps
     * @throws Exception if the viewer cannot be opened
     */
    public static void main(String[] args) throws Exception {
        // ── which renderer? ──────────────────────────────────────────
        MuJoCoRendererBackend backend = null;
        if (args.length > 0 && !args[0].isEmpty()) {
            backend = MuJoCoRendererBackend.parse(args[0]);
        }

        // How many steps to run before the window closes (0 = run forever).
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 0;

        System.out.println(MuJoCoRendererFactory.describe());

        // ── load the model ───────────────────────────────────────────
        Path dir = extractDir();
        // ★ scene.xml ★
        // The scene file includes go2.xml and adds the checkerboard ground
        // plane, the skybox and the key light.  Loading go2.xml on its own
        // gives a black void with no floor, which is what "画布黑屏" meant.
        Path xml = dir.resolve("scene.xml");
        if (!Files.exists(xml)) {
            xml = dir.resolve("go2.xml");
        }
        System.out.println("[Go2Studio] model: " + xml);

        try (MuJoCo.Model model = MuJoCo.Model.fromXml(xml.toString());
             MuJoCo.Simulation sim = model.makeSimulation()) {

            MuJoCoStudioViewer viewer = MuJoCoStudioViewer.create(
                    "MuJoCo Studio — Unitree Go2 ("
                            + (backend == null
                                    ? MuJoCoRendererFactory.activeBackend()
                                    : backend)
                            + ")",
                    model, sim, backend);

            if (steps > 0) {
                viewer.runFor(steps);
            } else {
                viewer.run();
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
        // The whole model directory is copied in one go: go2.xml, scene.xml
        // and the assets/ sub-directory holding the meshes.  The XML refers
        // to the meshes as "assets/<name>.obj", so the relative layout has
        // to be preserved.
        copyResourceDir(GO2_DIR, dir);
        if (!Files.exists(dir.resolve("go2.xml"))) {
            throw new IllegalStateException(
                    "go2.xml was not extracted to " + dir);
        }
        return dir;
    }

    /**
     * Copy one resource out of the jar.
     *
     * @param resource the resource path
     * @param target   the target file
     * @throws Exception if the copy fails
     */
    private static void copyResource(String resource, Path target) throws Exception {
        try (InputStream in = ExampleSB3_MuJoCo_Go2Studio.class
                .getResourceAsStream(resource)) {
            if (in == null) {
                throw new IllegalStateException("missing resource: " + resource);
            }
            Files.copy(in, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /**
     * Copy a directory of resources out of the jar.
     *
     * @param prefix the resource path prefix
     * @param target the target directory
     * @throws Exception if the copy fails
     */
    private static void copyResourceDir(String prefix, Path target) throws Exception {
        // ClassLoader.getResource() does not accept a leading slash, while
        // Class.getResourceAsStream() does.  Normalise to a relative path
        // for the class loader and keep an absolute one for the probe.
        String rel = prefix.startsWith("/") ? prefix.substring(1) : prefix;
        ClassLoader cl = ExampleSB3_MuJoCo_Go2Studio.class.getClassLoader();
        java.util.Enumeration<java.net.URL> urls = cl.getResources(rel);
        boolean any = false;
        while (urls.hasMoreElements()) {
            java.net.URL url = urls.nextElement();
            if ("file".equals(url.getProtocol())) {
                // Running from a directory of classes rather than a jar:
                // copy the tree straight off the disk.
                Path src = Path.of(url.toURI());
                copyTree(src, target);
                any = true;
                continue;
            }
            if (!"jar".equals(url.getProtocol())) {
                continue;
            }
            String jar = url.toString();
            int bang = jar.indexOf('!');
            if (bang < 0) {
                continue;
            }
            // ★ The URL looks like "jar:file:/path/to.jar!/entry" ★
            // Stripping "file:" from the front of the whole string would
            // leave "ile:/path/to.jar" — the leading "jar:f" has to go
            // first.  Using URLDecoder on the path also takes care of
            // the %20 that a space in a directory name produces.
            String jarPath = jar.substring(0, bang);
            if (jarPath.startsWith("jar:")) {
                jarPath = jarPath.substring("jar:".length());
            }
            if (jarPath.startsWith("file:")) {
                jarPath = jarPath.substring("file:".length());
            }
            jarPath = java.net.URLDecoder.decode(jarPath, "UTF-8");
            try (java.util.zip.ZipFile zf = new java.util.zip.ZipFile(jarPath)) {
                java.util.Enumeration<? extends java.util.zip.ZipEntry> entries =
                        zf.entries();
                while (entries.hasMoreElements()) {
                    java.util.zip.ZipEntry e = entries.nextElement();
                    if (e.isDirectory() || !e.getName().startsWith(rel)) {
                        continue;
                    }
                    String sub = e.getName().substring(rel.length());
                    Path out = target.resolve(sub);
                    Files.createDirectories(out.getParent());
                    try (InputStream in = zf.getInputStream(e)) {
                        Files.copy(in, out, StandardCopyOption.REPLACE_EXISTING);
                    }
                    any = true;
                }
            }
        }
        if (!any) {
            // getResources() does not always list a plain directory; fall
            // back to resolving the directory of a file we know is there.
            java.net.URL probe = cl.getResource(rel + "go2.xml");
            if (probe != null && "file".equals(probe.getProtocol())) {
                Path dir = Path.of(probe.toURI()).getParent();
                copyTree(dir, target);
            }
        }
    }

    /**
     * Recursively copy a directory of assets.
     *
     * @param src the source directory
     * @param dst the destination directory
     * @throws Exception if a file cannot be copied
     */
    private static void copyTree(Path src, Path dst) throws Exception {
        if (!Files.isDirectory(src)) {
            return;
        }
        Files.createDirectories(dst);
        try (java.util.stream.Stream<Path> stream = Files.list(src)) {
            for (Path p : (Iterable<Path>) stream::iterator) {
                Path out = dst.resolve(p.getFileName().toString());
                if (Files.isDirectory(p)) {
                    copyTree(p, out);
                } else {
                    Files.copy(p, out, StandardCopyOption.REPLACE_EXISTING);
                }
            }
        }
    }
}
