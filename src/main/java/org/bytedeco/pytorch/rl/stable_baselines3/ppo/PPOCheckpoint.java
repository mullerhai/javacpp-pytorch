/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.stable_baselines3.ppo;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.numpy.NDArray;
import org.bytedeco.pytorch.data.numpy.NP;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;

/**
 * Persists a PPO policy to disk and reads it back.
 *
 * <h2>★ Why this exists ★</h2>
 *
 * <p>The {@code save()} methods of the SB3 port used to be stubs that
 * only printed a message — a long training run produced nothing that
 * could be loaded again.  This class writes the real thing.</p>
 *
 * <h2>★ The format ★</h2>
 *
 * <p>A <b>directory</b>, not a single file:</p>
 *
 * <pre>
 *   model.ppo/
 *     ├── manifest.json      the metadata and the parameter names
 *     ├── 0000.npy           one .npy per parameter tensor
 *     └── ...
 * </pre>
 *
 * <p>Each parameter is stored with NumPy's own {@code .npy} format
 * through {@link NP#save}, which the project's NumPy module implements
 * natively — no Python involved.  The weights are therefore readable by
 * NumPy, and byte-identical to what Python would have written.</p>
 */
public class PPOCheckpoint {

    /** The name of the metadata file inside the checkpoint directory. */
    private static final String MANIFEST = "manifest.json";

    /** The format version, so a future change can be detected. */
    private static final int VERSION = 1;

    private PPOCheckpoint() {
    }

    /**
     * Save a policy's parameters.
     *
     * @param policy   the policy whose parameters are written
     * @param path     the checkpoint directory
     * @param metadata extra key/value pairs stored in the manifest
     * @throws IOException if the checkpoint cannot be written
     */
    public static void save(ActorCriticPolicy policy, String path,
                            java.util.Map<String, Object> metadata)
            throws IOException {
        if (policy == null) {
            throw new IllegalArgumentException("no policy to save");
        }
        File dir = new File(path);
        // A stale checkpoint must not leave orphaned parameter files
        // behind, or the next load would pick up the wrong ones.
        if (dir.isDirectory()) {
            File[] old = dir.listFiles();
            if (old != null) {
                for (File f : old) {
                    if (!f.delete()) {
                        f.deleteOnExit();
                    }
                }
            }
        }
        if (!dir.isDirectory() && !dir.mkdirs()) {
            throw new IOException("could not create the checkpoint directory " + path);
        }

        StringTensorDict params = policy.named_parameters();
        long n = params.size();
        if (n <= 0) {
            throw new IOException(
                    "the policy reports no parameters — nothing to save");
        }

        StringBuilder manifest = new StringBuilder();
        manifest.append("{\n");
        manifest.append("  \"version\": ").append(VERSION).append(",\n");
        manifest.append("  \"format\": \"numpy-npy\",\n");
        manifest.append("  \"num_parameters\": ").append(n).append(",\n");
        manifest.append("  \"parameters\": [\n");

        List<String> names = new ArrayList<>();
        int index = 0;
        for (long i = 0; i < n; i++) {
            String name;
            Tensor tensor;
            try {
                name = params.get(i).key().getString();
                tensor = params.get(i).value();
            } catch (Throwable t) {
                continue;
            }
            if (tensor == null || tensor.isNull()) {
                continue;
            }
            // The parameters must be on the CPU and contiguous so the
            // bytes can be written out directly.
            Tensor cpu = tensor.cpu().contiguous();

            String file = String.format("%04d.npy", index);
            NDArray array = NDArray.fromTensor(cpu);
            NP.save(array, new File(dir, file).getAbsolutePath());

            names.add(name);
            manifest.append("    {\"name\": \"").append(escape(name))
                    .append("\", \"file\": \"").append(file)
                    .append("\", \"shape\": ").append(shapeOf(cpu))
                    .append("}");
            if (index < n - 1) {
                manifest.append(",");
            }
            manifest.append("\n");
            index++;
        }
        manifest.append("  ]");
        if (metadata != null && !metadata.isEmpty()) {
            manifest.append(",\n  \"metadata\": {");
            boolean first = true;
            for (java.util.Map.Entry<String, Object> e : metadata.entrySet()) {
                if (!first) {
                    manifest.append(",");
                }
                first = false;
                manifest.append("\n    \"").append(escape(e.getKey()))
                        .append("\": ").append(jsonValue(e.getValue()));
            }
            manifest.append("\n  }");
        }
        manifest.append("\n}\n");

        Files.write(new File(dir, MANIFEST).toPath(),
                manifest.toString().getBytes(StandardCharsets.UTF_8));

        System.out.println("PPO checkpoint written to " + dir.getAbsolutePath()
                + "  (" + index + " parameter tensors)");
    }

    /**
     * Read a checkpoint's parameter tensors back.
     *
     * <p>The returned list is in the same order as the manifest, so the
     * caller can copy them into a freshly built policy.</p>
     *
     * @param path the checkpoint directory
     * @return the parameter tensors, in manifest order
     * @throws IOException if the checkpoint cannot be read
     */
    public static List<Tensor> load(String path) throws IOException {
        File dir = new File(path);
        File manifestFile = new File(dir, MANIFEST);
        if (!manifestFile.isFile()) {
            throw new IOException("no checkpoint manifest at " + manifestFile);
        }
        String text = new String(Files.readAllBytes(manifestFile.toPath()),
                StandardCharsets.UTF_8);

        List<Tensor> tensors = new ArrayList<>();
        // The manifest lists the files in order; the names are only
        // needed for the error messages.
        for (String file : extractFiles(text)) {
            File npy = new File(dir, file);
            if (!npy.isFile()) {
                throw new IOException("the checkpoint is missing " + file);
            }
            NDArray array = NP.load(npy.getAbsolutePath());
            tensors.add(array.toTensor());
        }
        if (tensors.isEmpty()) {
            throw new IOException("the checkpoint contains no parameters");
        }
        return tensors;
    }

    /**
     * The parameter names, in manifest order.
     *
     * @param path the checkpoint directory
     * @return the names
     * @throws IOException if the checkpoint cannot be read
     */
    public static List<String> loadNames(String path) throws IOException {
        File manifestFile = new File(new File(path), MANIFEST);
        if (!manifestFile.isFile()) {
            throw new IOException("no checkpoint manifest at " + manifestFile);
        }
        String text = new String(Files.readAllBytes(manifestFile.toPath()),
                StandardCharsets.UTF_8);
        return extractNames(text);
    }

    // ---- the tiny JSON bits the manifest needs ------------------------

    /**
     * Extract the {@code "file"} values from the manifest.
     *
     * <p>The manifest is written by this class, so the format is known
     * and a full JSON parser is not needed.</p>
     */
    private static List<String> extractFiles(String text) {
        List<String> files = new ArrayList<>();
        int i = 0;
        while (true) {
            int at = text.indexOf("\"file\": \"", i);
            if (at < 0) {
                break;
            }
            int start = at + "\"file\": \"".length();
            int end = text.indexOf('"', start);
            if (end < 0) {
                break;
            }
            files.add(text.substring(start, end));
            i = end + 1;
        }
        return files;
    }

    /** Extract the {@code "name"} values from the manifest. */
    private static List<String> extractNames(String text) {
        List<String> names = new ArrayList<>();
        int i = 0;
        while (true) {
            int at = text.indexOf("\"name\": \"", i);
            if (at < 0) {
                break;
            }
            int start = at + "\"name\": \"".length();
            int end = text.indexOf('"', start);
            if (end < 0) {
                break;
            }
            names.add(text.substring(start, end));
            i = end + 1;
        }
        return names;
    }

    /** The shape of a tensor, as a JSON array. */
    private static String shapeOf(Tensor t) {
        long dim = t.dim();
        StringBuilder sb = new StringBuilder("[");
        try {
            org.bytedeco.pytorch.LongArrayRef sizes = t.sizes();
            for (long i = 0; i < dim; i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(sizes.get(i));
            }
        } catch (Throwable e) {
            // fall back to a single dimension
            sb.setLength(0);
            sb.append("[");
            sb.append(t.numel());
            sb.append("]");
            return sb.toString();
        }
        return sb.append("]").toString();
    }

    /** Escape a string for the JSON manifest. */
    private static String escape(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    /** Render a metadata value as JSON. */
    private static String jsonValue(Object v) {
        if (v == null) {
            return "null";
        }
        if (v instanceof Number || v instanceof Boolean) {
            return v.toString();
        }
        return "\"" + escape(v.toString()) + "\"";
    }
}
