/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.config.base_config.BaseConfig.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Pure-Java port of robomimic's BaseConfig abstract class. Provides
 * a generic field-enumeration mechanism (replacing Python's
 * {@code vars()} / {@code __dict__}) and the standard set of fields
 * shared by every config.
 */
public abstract class BaseConfig {

    public String name = "robomimic";
    public String description = "Default robomimic config";
    public String algo_type = "bc";
    public int seed = 1234;
    public boolean use_gpu = true;
    public String device = "cuda";

    // Training
    public int epochs = 600;
    public int num_steps = 100;
    public int batch_size = 100;
    public int grad_steps_per_epoch = 1;

    // Optimizer
    public float optim_lr = 1.0e-4f;
    public float optim_weight_decay = 1.0e-5f;
    public float optim_momentum = 0.9f;
    public float optim_eps = 1.0e-8f;

    // LR schedule
    public String lr_schedule = "constant";
    public int warmup_steps = 0;

    // Data
    public String train_data_path = "";
    public String val_data_path = "";
    public int max_train_steps = -1;
    public int num_seeds = 1;

    // Eval
    public int eval_interval = 50;
    public int eval_episodes = 50;
    public boolean save_ckpt = true;
    public int ckpt_interval = 50;

    /** Iterate over all declared fields of this class and its parents. */
    public Iterable<Field> getAllFields() {
        List<Field> out = new ArrayList<>();
        Class<?> cls = getClass();
        while (cls != null && cls != Object.class) {
            for (Field f : cls.getDeclaredFields()) {
                if (java.lang.reflect.Modifier.isStatic(f.getModifiers())) continue;
                f.setAccessible(true);
                out.add(f);
            }
            cls = cls.getSuperclass();
        }
        return out;
    }

    /** Serialise the config to an ordered map of name -> value. */
    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        for (Field f : getAllFields()) {
            try { m.put(f.getName(), f.get(this)); }
            catch (IllegalAccessException e) { /* skip */ }
        }
        return m;
    }

    /** Subclasses list keys that should appear in {@code @relevant}. */
    public abstract List<String> relevant_keys();

    public abstract void validate();

    /** Convenience helper: list of {@code obs_keys} default. */
    public static List<String> defaultObsKeys() {
        return new ArrayList<>(Arrays.asList(
            "robot0_eef_pos", "robot0_eef_quat",
            "robot0_gripper_qpos", "object"));
    }
}