/**
 * Relocates the ONNX / ONNX Runtime native libraries inside {@code target/native}
 * from the plain platform directory (e.g. {@code linux-x86_64}) into the
 * platform-extension directory (e.g. {@code linux-x86_64-gpu}).
 *
 * <p>Why this is needed
 * ------------------
 * The {@code org.bytedeco:onnx} and {@code org.bytedeco:onnxruntime} presets ship
 * their native libraries under a path derived from <em>their own</em>
 * {@code javacpp.platform}, which never carries a {@code -gpu} (or any other
 * extension) suffix. This project, however, packages its platform jar with
 *
 * <pre>
 *   &lt;include&gt;org/bytedeco/onnx/${javacpp.platform}${javacpp.platform.extension}/&lt;/include&gt;
 * </pre>
 *
 * so for the GPU build the jar expects
 * {@code org/bytedeco/onnx/linux-x86_64-gpu/}. The two paths never match, which
 * means the ONNX natives ({@code libjnionnx.so}, {@code libonnxruntime.so.1},
 * {@code libjnionnxruntime.so} and the execution-provider plugins) are silently
 * dropped from the GPU platform jar, and ONNX import/export/inference fails at
 * runtime with
 *
 * <pre>
 *   UnsatisfiedLinkError: no jnionnx
 *   error while loading shared libraries: libonnxruntime.so.1
 * </pre>
 *
 * <p>This tool copies the already-unpacked trees to the extension-suffixed
 * location so the packaging rules match. It also mirrors the GraalVM native-image
 * configuration directories.
 *
 * <p>When the extension is empty (plain CPU build) source and destination are
 * identical and the tool exits immediately without touching anything.
 *
 * <p>Usage: {@code RelocateOnnxNatives <target/native> <platform> <extension>}
 */
package org.bytedeco.pytorch.presets;

import java.io.IOException;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.List;

public final class RelocateOnnxNatives {

    /** Sub-trees that hold the ONNX / ONNX Runtime native payloads. */
    private static final List<String> PAYLOAD_ROOTS =
            List.of("org/bytedeco/onnx", "org/bytedeco/onnxruntime");

    /** GraalVM native-image configuration sub-directories to mirror. */
    private static final List<String> IMAGE_CONFIG_ROOTS =
            List.of("META-INF/native-image");

    private RelocateOnnxNatives() {
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 2) {
            System.err.println("usage: RelocateOnnxNatives <target/native> <platform> [extension]");
            System.exit(2);
            return;
        }

        final Path nativeRoot = Paths.get(args[0]).toAbsolutePath().normalize();
        final String platform = args[1];
        final String extension = args.length > 2 ? args[2] : "";

        if (extension == null || extension.isEmpty()) {
            System.out.println("relocate-onnx-natives: no platform extension, nothing to do");
            return;
        }

        final String extensionDir = platform + extension;
        System.out.println("relocate-onnx-natives: " + nativeRoot
                + " : " + platform + " -> " + extensionDir);

        boolean movedAnything = false;

        for (String root : PAYLOAD_ROOTS) {
            final Path source = nativeRoot.resolve(root).resolve(platform);
            final Path target = nativeRoot.resolve(root).resolve(extensionDir);
            if (!Files.isDirectory(source)) {
                System.out.println("  skip (not unpacked): " + source);
                continue;
            }
            copyTree(source, target);
            System.out.println("  relocated: " + source + "  ->  " + target);
            movedAnything = true;
        }

        // Mirror the GraalVM native-image configuration directories.
        for (String root : IMAGE_CONFIG_ROOTS) {
            final Path configRoot = nativeRoot.resolve(root);
            if (!Files.isDirectory(configRoot)) {
                continue;
            }
            final Path source = configRoot.resolve(platform);
            final Path target = configRoot.resolve(extensionDir);
            if (!Files.isDirectory(source)) {
                continue;
            }
            try (var stream = Files.list(source)) {
                final List<Path> children = new ArrayList<>();
                stream.forEach(children::add);
                for (Path child : children) {
                    copyTree(child, target.resolve(child.getFileName().toString()));
                }
            }
            System.out.println("  relocated native-image config: " + source + " -> " + target);
            movedAnything = true;
        }

        System.out.println(movedAnything
                ? "relocate-onnx-natives: done"
                : "relocate-onnx-natives: nothing to relocate (onnx natives not unpacked)");
    }

    /** Recursively copies {@code source} onto {@code target}, merging into existing trees. */
    private static void copyTree(Path source, Path target) throws IOException {
        Files.walkFileTree(source, new SimpleFileVisitor<Path>() {
            @Override
            public FileVisitResult preVisitDirectory(Path dir, BasicFileAttributes attrs)
                    throws IOException {
                Files.createDirectories(target.resolve(source.relativize(dir).toString()));
                return FileVisitResult.CONTINUE;
            }

            @Override
            public FileVisitResult visitFile(Path file, BasicFileAttributes attrs)
                    throws IOException {
                final Path destination =
                        target.resolve(source.relativize(file).toString());
                Files.createDirectories(destination.getParent());
                Files.copy(file, destination,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.COPY_ATTRIBUTES);
                return FileVisitResult.CONTINUE;
            }
        });
    }
}
