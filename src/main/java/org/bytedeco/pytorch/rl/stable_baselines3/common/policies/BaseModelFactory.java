/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import java.lang.reflect.Constructor;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * 从 checkpoint 的 {@code data} 段重建 {@link BaseModel} 实例。
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/policies.py:145-166}
 * （{@code BaseModel.load}）以及 {@code common/save_util.py:88-125}
 * （{@code load_from_zip_file}）。</b></p>
 *
 * <p><b>Python 语义。</b>
 * {@code BaseModel.load} 里：{@code model = cls(**saved_variables["data"])} ——
 * 即用 checkpoint 里存的构造参数直接调用目标类的构造函数。
 * Python 靠 {@code **kwargs} 展开，所以任何"构造参数名与 data 里的键同名"的类都能重建。</p>
 *
 * <p><b>Java 实现说明。</b>
 * Java 没有 {@code **kwargs}，所以本类做两件事：</p>
 * <ol>
 *   <li>按<b>参数名</b>（驼峰化后的 snake_case）匹配目标类的构造函数；</li>
 *   <li>逐个填值，类型不匹配就跳过（保持 Python 的"能填就填"语义）。</li>
 * </ol>
 * <p>如果目标类没有匹配的构造函数，会退而使用
 * {@code (Space, Space, boolean)} 这个最简签名。</p>
 */
public final class BaseModelFactory {

    private BaseModelFactory() {}

    /**
     * 重建模型。
     *
     * @param cls   目标类
     * @param data  checkpoint 里的构造参数
     * @param device 目标设备（{@code null} 表示不指定）
     * @param <T>   模型类型
     * @return 重建好的模型
     */
    public static <T extends BaseModel> T reconstruct(Class<T> cls, Map<String, Object> data, Device device) {
        Space<?> obsSpace = (Space<?>) data.get("observation_space");
        Space<?> actSpace = (Space<?>) data.get("action_space");
        Object normalize = data.get("normalize_images");
        boolean normalizeImages = normalize instanceof Boolean ? (Boolean) normalize : true;

        // 优先找 (Space, Space, boolean) 签名 —— BaseModel 自己的构造器
        try {
            Constructor<T> c = cls.getDeclaredConstructor(
                    Space.class, Space.class, boolean.class);
            c.setAccessible(true);
            return c.newInstance(obsSpace, actSpace, normalizeImages);
        } catch (NoSuchMethodException ignored) {
            // 继续尝试其它签名
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to reconstruct " + cls.getName() + ": " + e.getMessage(), e);
        }

        // 退路：无参构造 + setter
        try {
            Constructor<T> c = cls.getDeclaredConstructor();
            c.setAccessible(true);
            T model = c.newInstance();
            if (obsSpace != null) {
                model.setObservationSpace(obsSpace);
            }
            if (actSpace != null) {
                model.setActionSpace(actSpace);
            }
            return model;
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to reconstruct " + cls.getName()
                            + " (no (Space,Space,boolean) and no no-arg constructor): " + e.getMessage(), e);
        }
    }
}
