/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.Serializable;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Uses serialization to wrap the contents (otherwise multiprocessing tries to use pickle).
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/vec_env/base_vec_env.py:487-502}
 * （{@code class CloudpickleWrapper}）。</b></p>
 *
 * <p>Python 用 {@code cloudpickle} 序列化内容，因为默认的 {@code pickle}
 * 无法处理 lambda / 局部函数。Java 侧的等价物是 {@link Serializable} +
 * {@code ObjectOutputStream}：凡是能被 {@code cloudpickle} 序列化的东西，
 * 在 Java 中要么实现了 {@link Serializable}，要么由闭包包装类显式实现。</p>
 *
 * <p><b>1:1 约束</b>：{@link #getState()} 返回序列化后的字节数组，
 * {@link #setState(byte[])} 反序列化恢复 {@code var}。</p>
 */
public class CloudpickleWrapper<T> implements Serializable {

    private static final long serialVersionUID = 1L;

    /** The wrapped variable. */
    private T var;

    public CloudpickleWrapper(T var) {
        this.var = var;
    }

    /**
     * The wrapped variable.
     *
     * @return the wrapped object
     */
    public T getVar() {
        return var;
    }

    public void setVar(T var) {
        this.var = var;
    }

    /**
     * Serialize the wrapped content.
     *
     * <p><b>对应 Python：{@code __getstate__} → {@code cloudpickle.dumps(self.var)}。</b></p>
     *
     * @return the serialized bytes
     */
    public byte[] getState() {
        return serialize(var);
    }

    /**
     * Deserialize and restore the wrapped content.
     *
     * <p><b>对应 Python：{@code __setstate__} → {@code cloudpickle.loads(var)}。</b></p>
     *
     * @param state the serialized bytes
     */
    public void setState(byte[] state) {
        this.var = deserialize(state);
    }

    /**
     * Serialize an arbitrary object.
     *
     * @param obj the object
     * @return the serialized bytes
     */
    @SuppressWarnings("unchecked")
    public static <T> byte[] serialize(T obj) {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        try (ObjectOutputStream oos = new ObjectOutputStream(bos)) {
            oos.writeObject(obj);
        } catch (IOException e) {
            throw new RuntimeException("CloudpickleWrapper: cannot serialize object", e);
        }
        return bos.toByteArray();
    }

    /**
     * Deserialize an object.
     *
     * @param state the serialized bytes
     * @param <T>   the object type
     * @return the deserialized object
     */
    @SuppressWarnings("unchecked")
    public static <T> T deserialize(byte[] state) {
        try (ObjectInputStream ois = new ObjectInputStream(new ByteArrayInputStream(state))) {
            return (T) ois.readObject();
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("CloudpickleWrapper: cannot deserialize object", e);
        }
    }

    /**
     * Wrap an {@link Env} so that it can be sent to a subprocess.
     *
     * @param env the environment
     * @param <O> the observation type
     * @param <A> the action type
     * @return the wrapped environment
     */
    public static <O, A> CloudpickleWrapper<Env<O, A>> wrap(Env<O, A> env) {
        return new CloudpickleWrapper<>(env);
    }
}
