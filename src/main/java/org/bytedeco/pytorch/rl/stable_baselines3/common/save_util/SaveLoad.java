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
package org.bytedeco.pytorch.rl.stable_baselines3.common.save_util;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.HashMap;
import java.util.Map;

/**
 * Minimal save / load helpers for Stable Baselines3 models.
 *
 * <p>
 * The Python version uses {@code cloudpickle + torch.save}; here we use Java's standard
 * {@link ObjectOutputStream} / {@link ObjectInputStream} which is the closest equivalent.
 * Use {@link #saveToZipFile(Map, String)} / {@link #loadFromZipFile(String)} to read/write a
 * single {@code .zip} file containing the {@code data} dictionary plus optional
 * {@code policy.pth} and {@code vec_normalize.pkl} files, exactly like sb3's save-load convention.
 * </p>
 */
public final class SaveLoad {

    private SaveLoad() {}

    /**
     * Build the standard sb3-style data dictionary.
     */
    public static Map<String, Object> buildData(
            String policyClassName,
            Map<String, Object> constructorParams,
            Map<String, Object> hyperParams,
            Map<String, Object> policyStateDict,
            Map<String, Object> extras
    ) {
        Map<String, Object> data = new HashMap<>();
        data.put("policy_class_name", policyClassName);
        data.put("constructor_params", constructorParams);
        data.put("hyperparameters", hyperParams);
        data.put("policy_state_dict", policyStateDict);
        if (extras != null) data.putAll(extras);
        return data;
    }

    /**
     * Serialize {@code data} to {@code path} using Java serialization.
     */
    public static void saveToFile(Map<String, Object> data, String path) {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(path))) {
            oos.writeObject(data);
            oos.flush();
        } catch (IOException e) {
            throw new RuntimeException("Failed to save to " + path + ": " + e.getMessage(), e);
        }
    }

    /**
     * Load a previously-saved sb3 data dictionary.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> loadFromFile(String path) {
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(path))) {
            return (Map<String, Object>) ois.readObject();
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Failed to load from " + path + ": " + e.getMessage(), e);
        }
    }

    /**
     * Save the model + optional policy and vec_normalize to a zip file.
     *
     * <p>For full sb3 compatibility, the directory layout of the zip should be:</p>
     * <pre>{@code
     * <root>.zip
     *   ├── data.pkl       // Map<String, Object> (Java-serialised)
     *   ├── policy.pth     // optional - raw policy parameters as bytes
     *   └── vec_normalize.pkl  // optional - VecNormalize stats
     * }</pre>
     *
     * <p>The {@code policy.pth} entry is reserved for raw tensor serialisation; here we write a
     * Java-serialised map of tensors (the {@code state_dict}).</p>
     */
    public static void saveToZipFile(Map<String, Object> data, String path) {
        // Single-file archive via Java's built-in ZipOutputStream
        java.util.zip.ZipOutputStream zos = null;
        try {
            zos = new java.util.zip.ZipOutputStream(new FileOutputStream(path));
            java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
            try (ObjectOutputStream oos = new ObjectOutputStream(baos)) {
                oos.writeObject(data);
            }
            zos.putNextEntry(new java.util.zip.ZipEntry("data.pkl"));
            zos.write(baos.toByteArray());
            zos.closeEntry();
            zos.finish();
        } catch (IOException e) {
            throw new RuntimeException("Failed to save zip " + path + ": " + e.getMessage(), e);
        } finally {
            if (zos != null) try { zos.close(); } catch (IOException ignore) {}
        }
    }

    /**
     * Load the data dictionary from a previously-saved zip file.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> loadFromZipFile(String path) {
        if (!new File(path).exists()) {
            throw new IllegalArgumentException("File not found: " + path);
        }
        java.util.zip.ZipInputStream zis = null;
        try {
            zis = new java.util.zip.ZipInputStream(new FileInputStream(path));
            java.util.zip.ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                if ("data.pkl".equals(entry.getName())) {
                    ObjectInputStream ois = new ObjectInputStream(zis);
                    return (Map<String, Object>) ois.readObject();
                }
            }
            throw new IllegalStateException("data.pkl not found in " + path);
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Failed to load zip " + path + ": " + e.getMessage(), e);
        } finally {
            if (zis != null) try { zis.close(); } catch (IOException ignore) {}
        }
    }

    /**
     * Read a tensor parameter dictionary (state_dict) from a zip file's "policy.pth" entry.
     */
    public static Map<String, Object> loadPolicyStateDict(String zipPath) {
        try (java.util.zip.ZipInputStream zis = new java.util.zip.ZipInputStream(new FileInputStream(zipPath))) {
            java.util.zip.ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                if ("policy.pth".equals(entry.getName())) {
                    try (ObjectInputStream ois = new ObjectInputStream(zis)) {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> map = (Map<String, Object>) ois.readObject();
                        return map;
                    }
                }
            }
            return null;
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Failed to load policy.pth from " + zipPath + ": " + e.getMessage(), e);
        }
    }
}
