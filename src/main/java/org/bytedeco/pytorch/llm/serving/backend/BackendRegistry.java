package org.bytedeco.pytorch.llm.serving.backend;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

/**
 * 后端注册表 / 工厂。
 *
 * <p><b>为什么需要</b></p>
 *
 * <p>五个后端的构造方式各不相同（vllm 需要 {@code LLMEngine} + {@code CacheEngine}，
 * sglang 需要 {@code SGLangConfig}，strata / tensorfold 需要各自的 {@code Config}，
 * native 需要模型 + 设备）。服务层不应该知道这些细节。</p>
 *
 * <p>本注册表把「后端名 → 构造器」解耦：
 * <ul>
 *   <li>{@link #register(String, String, Supplier)} —— 注册一个具名后端；</li>
 *   <li>{@link #create(String)} —— 按名字创建；</li>
 *   <li>{@link #available()} —— 列出所有已注册的后端。</li>
 * </ul>
 *
 * <p>新增后端只要实现 {@link Backend} 并注册即可，
 * HTTP 层会自动拿到 {@code /v1/completions} 等端点。</p>
 */
public final class BackendRegistry {

    private BackendRegistry() { }

    /**
     * 后端描述。
     */
    public static final class Entry {
        /** 后端名。 */
        public final String name;
        /** 人类可读描述。 */
        public final String description;
        /** 构造器。 */
        public final Supplier<Backend> factory;

        Entry(String name, String description, Supplier<Backend> factory) {
            this.name = name;
            this.description = description;
            this.factory = factory;
        }
    }

    private static final Map<String, Entry> REGISTRY = new LinkedHashMap<>();

    /**
     * 注册一个后端。
     *
     * @param name        后端名（不能为空）。
     * @param description 人类可读描述。
     * @param factory     构造器。
     */
    public static synchronized void register(String name, String description,
                                              Supplier<Backend> factory) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("backend name cannot be empty");
        }
        if (factory == null) {
            throw new IllegalArgumentException("factory cannot be null");
        }
        REGISTRY.put(name, new Entry(name, description, factory));
    }

    /**
     * 注册一个后端（描述由工厂创建后读取）。
     */
    public static synchronized void register(String name, Supplier<Backend> factory) {
        if (factory == null) {
            throw new IllegalArgumentException("factory cannot be null");
        }
        // 延迟读取描述：先创建一个探针实例可能浪费资源，
        // 所以这里用调用方给的描述（可以传 null，create 时再补）
        register(name, name, factory);
    }

    /**
     * 按名字创建一个后端。
     *
     * @param name 后端名。
     * @return 后端实例。
     * @throws IllegalArgumentException 后端不存在。
     */
    public static Backend create(String name) {
        Entry e;
        synchronized (BackendRegistry.class) {
            e = REGISTRY.get(name);
        }
        if (e == null) {
            throw new IllegalArgumentException(
                    "unknown backend: " + name + " (available: " + String.join(", ", available()) + ")");
        }
        return e.factory.get();
    }

    /**
     * 后端是否存在。
     */
    public static synchronized boolean contains(String name) {
        return REGISTRY.containsKey(name);
    }

    /**
     * 列出所有已注册的后端名。
     */
    public static synchronized List<String> available() {
        return new ArrayList<>(REGISTRY.keySet());
    }

    /**
     * 列出所有已注册的后端描述。
     */
    public static synchronized List<Entry> entries() {
        return new ArrayList<>(REGISTRY.values());
    }

    /**
     * 打印所有已注册的后端（用于 {@code --help}）。
     */
    public static synchronized void printAll() {
        System.out.println("可用推理后端：");
        for (Entry e : REGISTRY.values()) {
            System.out.printf("  %-12s %s%n", e.name, e.description);
        }
    }
}
