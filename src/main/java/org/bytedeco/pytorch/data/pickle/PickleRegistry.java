package org.bytedeco.pytorch.data.pickle;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Pickle 全局对象构造器注册表。
 *
 * <p><b>为什么需要</b>：Python pickle 的 {@code REDUCE} / {@code NEWOBJ} opcode
 * 会调用「模块 + 类名」指定的工厂函数。PyTorch 的 state_dict 就依赖这一点：
 * <pre>
 *   torch._utils._rebuild_tensor_v2(storage, storage_offset, size, stride, ...)
 *   torch.FloatStorage   →  存储类型
 *   collections.OrderedDict  →  有序字典
 * </pre>
 * 如果没有注册表，反序列化只能得到「占位桩对象」，拿不到真正的张量与结构。</p>
 *
 * <p><b>对标实现</b>：本设计对齐业界最成熟的 Java pickle 库
 * {@code net.razorvine.pickle}（{@code IObjectConstructor} + 静态注册表），
 * 但在此基础上做了三点工业级增强：</p>
 * <ol>
 *   <li><b>线程安全</b>：使用 {@link ConcurrentHashMap}，支持并发反序列化；</li>
 *   <li><b>优先级链</b>：同一个「模块.类名」可以注册多个构造器，按注册顺序匹配，
 *       便于在不改动核心代码的前提下覆盖默认行为；</li>
 *   <li><b>诊断能力</b>：{@link #stats()} 能报告「哪些类被请求过但没有构造器」，
 *       这是排查「反序列化结果不对」的第一手线索。</li>
 * </ol>
 *
 * <p><b>使用示例</b>：</p>
 * <pre>
 *   PickleRegistry.register("collections", "OrderedDict",
 *           (module, name, args) -&gt; new LinkedHashMap&lt;&gt;());
 *
 *   Object obj = Pickle.load(new File("model.pt"));
 * </pre>
 */
public final class PickleRegistry {

    private PickleRegistry() {}

    /**
     * 对象构造器：把 pickle 里的「模块.类名 + 参数」还原成真实对象。
     *
     * <p>实现者可以返回 {@code null} 表示「我不认识，交给下一个构造器」，
     * 这样多个构造器可以形成责任链。</p>
     */
    @FunctionalInterface
    public interface ObjectConstructor {
        /**
         * 构造对象。
         *
         * @param module Python 模块名（如 {@code torch._utils}）
         * @param name   类名或函数名（如 {@code _rebuild_tensor_v2}）
         * @param args   构造参数（位置参数）
         * @return 还原出的对象；返回 {@code null} 表示不处理
         */
        Object construct(String module, String name, Object[] args);
    }

    /** 构造器 + 优先级。 */
    public static final class Entry {
        public final String module;
        public final String name;
        public final ObjectConstructor constructor;
        public final int priority;

        Entry(String module, String name, ObjectConstructor constructor, int priority) {
            this.module = module;
            this.name = name;
            this.constructor = constructor;
            this.priority = priority;
        }
    }

    /** 全局注册表：{@code "module.name"} → 构造器链。 */
    private static final Map<String, List<Entry>> REGISTRY = new ConcurrentHashMap<>();

    /** 记录「被请求但没有可用构造器」的类名，用于诊断。 */
    private static final Map<String, Integer> MISSING = new ConcurrentHashMap<>();

    /** 记录各类构造器的命中次数。 */
    private static final Map<String, Integer> HITS = new ConcurrentHashMap<>();

    // ------------------------------------------------------------------
    // 注册
    // ------------------------------------------------------------------

    /**
     * 注册一个构造器。
     *
     * @param module      Python 模块名
     * @param name        类名或函数名
     * @param constructor 构造器
     */
    public static void register(String module, String name, ObjectConstructor constructor) {
        register(module, name, constructor, 0);
    }

    /**
     * 注册一个构造器（带优先级）。
     *
     * @param priority 数值越小越优先。默认 0。
     *                 想覆盖内置行为请用更小的值（如 -100）。
     */
    public static void register(String module, String name, ObjectConstructor constructor, int priority) {
        if (module == null || name == null) {
            throw new IllegalArgumentException("module 和 name 不能为 null");
        }
        if (constructor == null) {
            throw new IllegalArgumentException("constructor 不能为 null");
        }
        String key = key(module, name);
        REGISTRY.computeIfAbsent(key, k -> Collections.synchronizedList(new ArrayList<>()))
                .add(new Entry(module, name, constructor, priority));
        // 重新排序（优先级小的在前）
        List<Entry> list = REGISTRY.get(key);
        synchronized (list) {
            list.sort((a, b) -> Integer.compare(a.priority, b.priority));
        }
    }

    /** 注销某个构造器。 */
    public static boolean unregister(String module, String name) {
        List<Entry> list = REGISTRY.remove(key(module, name));
        return list != null;
    }

    /** 是否已注册。 */
    public static boolean isRegistered(String module, String name) {
        return REGISTRY.containsKey(key(module, name));
    }

    /** 已注册的类数量。 */
    public static int size() {
        return REGISTRY.size();
    }

    // ------------------------------------------------------------------
    // 使用
    // ------------------------------------------------------------------

    /**
     * 尝试用已注册的构造器还原对象。
     *
     * @return 还原出的对象；没有匹配的构造器时返回 {@code null}
     *         （并记录一次「缺失」，供 {@link #stats()} 报告）
     */
    public static Object construct(String module, String name, Object[] args) {
        List<Entry> list = REGISTRY.get(key(module, name));
        if (list == null || list.isEmpty()) {
            MISSING.merge(key(module, name), 1, Integer::sum);
            return null;
        }
        synchronized (list) {
            for (Entry e : list) {
                Object r;
                try {
                    r = e.constructor.construct(module, name, args);
                } catch (RuntimeException ex) {
                    // 构造器抛异常不应中断整条责任链，交给下一个
                    continue;
                }
                if (r != null) {
                    HITS.merge(key(module, name), 1, Integer::sum);
                    return r;
                }
            }
        }
        MISSING.merge(key(module, name), 1, Integer::sum);
        return null;
    }

    // ------------------------------------------------------------------
    // 诊断
    // ------------------------------------------------------------------

    /** 注册表快照（只读）。 */
    public static Map<String, List<Entry>> snapshot() {
        Map<String, List<Entry>> out = new LinkedHashMap<>();
        REGISTRY.forEach((k, v) -> {
            synchronized (v) {
                out.put(k, Collections.unmodifiableList(new ArrayList<>(v)));
            }
        });
        return Collections.unmodifiableMap(out);
    }

    /**
     * 诊断报告。
     *
     * @return 「被请求过但没有构造器」的类名 → 请求次数
     */
    public static Map<String, Integer> missingConstructors() {
        return Collections.unmodifiableMap(new LinkedHashMap<>(MISSING));
    }

    /** 命中统计：类名 → 命中次数。 */
    public static Map<String, Integer> hitCounts() {
        return Collections.unmodifiableMap(new LinkedHashMap<>(HITS));
    }

    /** 生成人类可读的诊断报告。 */
    public static String report() {
        StringBuilder sb = new StringBuilder();
        sb.append("Pickle 构造器注册表诊断报告\n");
        sb.append("  已注册类数量: ").append(REGISTRY.size()).append('\n');
        Map<String, Integer> hits = hitCounts();
        sb.append("  命中统计:\n");
        if (hits.isEmpty()) {
            sb.append("    (无)\n");
        } else {
            hits.forEach((k, v) -> sb.append("    ").append(k).append(" × ").append(v).append('\n'));
        }
        Map<String, Integer> miss = missingConstructors();
        sb.append("  缺失构造器（被请求但未注册）:\n");
        if (miss.isEmpty()) {
            sb.append("    (无)\n");
        } else {
            miss.forEach((k, v) -> sb.append("    ").append(k).append(" × ").append(v).append('\n'));
        }
        return sb.toString();
    }

    /** 清空所有注册与统计（主要用于测试隔离）。 */
    public static void reset() {
        REGISTRY.clear();
        MISSING.clear();
        HITS.clear();
    }

    private static String key(String module, String name) {
        return module + "." + name;
    }
}
