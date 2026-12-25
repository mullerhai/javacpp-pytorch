/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.save_util;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;

/**
 * Pickle-based save/load helpers.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/save_util.py}
 * （{@code open_path} / {@code save_to_pkl} / {@code load_from_pkl} / {@code open_path}
 * / {@code data_to_json} / {@code json_to_data} / {@code @classmethod open_with_apply
 * }）。</b></p>
 *
 * <p>Python 用 {@code cloudpickle} 序列化 replay buffer 等 Python 对象。
 * Java 侧用 {@link ObjectOutputStream} / {@link ObjectInputStream} ——
 * 被序列化的类必须实现 {@link java.io.Serializable}。</p>
 */
public class SaveUtil {

    /**
     * Open a path for writing, creating the parent directories if needed.
     *
     * <p><b>对应 Python：{@code common/save_util.py} 的 {@code open_path}。</b></p>
     *
     * @param path    the file path
     * @param suffix  the suffix appended when {@code path} has no extension
     * @param verbose whether to print a message
     * @return the resolved absolute path
     */
    public String openPath(String path, String suffix, boolean verbose) {
        if (path == null) {
            throw new IllegalArgumentException("path must not be null");
        }
        String target = path;
        if (suffix != null && !suffix.isEmpty() && !target.endsWith(suffix)) {
            target = target + suffix;
        }
        File f = new File(target);
        if (f.getParentFile() != null) {
            f.getParentFile().mkdirs();
        }
        if (verbose) {
            System.out.println("Saving to " + f.getAbsolutePath());
        }
        return f.getAbsolutePath();
    }

    /**
     * Save an object to a pickle file.
     *
     * <p><b>对应 Python：{@code common/save_util.py} 的 {@code save_to_pkl}。</b></p>
     *
     * @param path    the destination path
     * @param obj     the object to save
     * @param verbose whether to print a message
     */
    public void saveToPkl(String path, Object obj, boolean verbose) {
        String target = openPath(path, "", verbose);
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(target))) {
            oos.writeObject(obj);
            oos.flush();
        } catch (IOException e) {
            throw new RuntimeException("Failed to save to " + target + ": " + e.getMessage(), e);
        }
    }

    /**
     * Load an object from a pickle file.
     *
     * <p><b>对应 Python：{@code common/save_util.py} 的 {@code load_from_pkl}。</b></p>
     *
     * @param path    the source path
     * @param verbose whether to print a message
     * @return the deserialized object
     */
    public Object loadFromPkl(String path, boolean verbose) {
        if (verbose) {
            System.out.println("Loading from " + path);
        }
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(path))) {
            return ois.readObject();
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Failed to load from " + path + ": " + e.getMessage(), e);
        }
    }

    /**
     * Load an object from a pickle file.
     *
     * @param path the source path
     * @return the deserialized object
     */
    public Object loadFromPkl(String path) {
        return loadFromPkl(path, false);
    }
}
