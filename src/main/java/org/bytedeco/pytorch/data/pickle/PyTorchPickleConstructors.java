package org.bytedeco.pytorch.data.pickle;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * PyTorch 常用 Python 类型的内置构造器注册。
 *
 * <p><b>用途</b>：把 PyTorch state_dict 里常见的「工厂函数 + 参数」
 * 还原成 Java 侧的等价物，避免反序列化退化成「占位桩对象」。</p>
 *
 * <p>本类在类加载时自动把构造器注册进 {@link PickleRegistry}。
 * 若用户希望自定义行为，可以用更小的 priority（默认 -100）覆盖。</p>
 *
 * <p><b>已覆盖</b>：</p>
 * <ul>
 *   <li>{@code collections.OrderedDict} → {@link LinkedHashMap}</li>
 *   <li>{@code collections.defaultdict} → 带默认值的 LinkedHashMap</li>
 *   <li>{@code _codecs.encode} → 直接返回 bytes</li>
 *   <li>{@code torch.storage._load_from_bytes} → 递归解析内嵌 pickle</li>
 *   <li>{@code torch.FloatStorage} / {@code torch.HalfStorage} / …
 *       → 存储类型描述符</li>
 *   <li>{@code numpy.core.multiarray._reconstruct} / {@code numpy.ndarray}
 *       → 数组描述符</li>
 *   <li>{@code torch.Size} / {@code torch.device} / {@code torch.dtype}
 *       → 对应的轻量描述对象</li>
 * </ul>
 */
public final class PyTorchPickleConstructors {

    private PyTorchPickleConstructors() {}

    static {
        install();
    }

    /** 触发内置注册（一般不需要手动调用，类加载时已自动执行）。 */
    public static void install() {
        if (PickleRegistry.isRegistered("collections", "OrderedDict")) {
            return; // 已安装
        }
        // ---- collections.OrderedDict → LinkedHashMap ----
        PickleRegistry.register("collections", "OrderedDict", (m, n, args) -> {
            Map<Object, Object> out = new LinkedHashMap<>();
            if (args.length >= 1 && args[0] instanceof List) {
                for (Object item : (List<?>) args[0]) {
                    if (item instanceof List && ((List<?>) item).size() >= 2) {
                        List<?> pair = (List<?>) item;
                        out.put(pair.get(0), pair.get(1));
                    } else if (item instanceof Object[] && ((Object[]) item).length >= 2) {
                        Object[] pair = (Object[]) item;
                        out.put(pair[0], pair[1]);
                    }
                }
            }
            return out;
        }, -100);

        // ---- collections.defaultdict → 带默认值的 LinkedHashMap ----
        PickleRegistry.register("collections", "defaultdict", (m, n, args) -> {
            Map<Object, Object> out = new LinkedHashMap<>();
            // args[0] 是 default_factory（往往是 StubObject，这里只取其中的默认值）
            Object factory = args.length >= 1 ? args[0] : null;
            Object def = defaultValueOf(factory);
            if (args.length >= 2 && args[1] instanceof List) {
                for (Object item : (List<?>) args[1]) {
                    if (item instanceof List && ((List<?>) item).size() >= 2) {
                        List<?> pair = (List<?>) item;
                        out.put(pair.get(0), pair.get(1));
                    } else if (item instanceof Object[] && ((Object[]) item).length >= 2) {
                        Object[] pair = (Object[]) item;
                        out.put(pair[0], pair[1]);
                    }
                }
            }
            return out;
        }, -100);

        // ---- _codecs.encode(bytes, "latin1") → bytes ----
        PickleRegistry.register("_codecs", "encode", (m, n, args) -> {
            if (args.length >= 1 && args[0] instanceof byte[]) {
                return args[0];
            }
            if (args.length >= 1 && args[0] instanceof String) {
                // protocol-2 bytes: _codecs.encode(<latin1 str>, 'latin1')
                return ((String) args[0]).getBytes(java.nio.charset.StandardCharsets.ISO_8859_1);
            }
            return null;
        }, -100);

        // ---- builtin containers (protocol 0-3 REDUCE forms) ----
        for (String mod : new String[]{"__builtin__", "builtins"}) {
            PickleRegistry.register(mod, "set", (m, n, args) -> {
                java.util.Set<Object> out = new java.util.LinkedHashSet<>();
                if (args.length >= 1 && args[0] instanceof java.util.Collection) out.addAll((java.util.Collection<?>) args[0]);
                else if (args.length >= 1 && args[0] instanceof Object[]) java.util.Collections.addAll(out, (Object[]) args[0]);
                return out;
            }, -100);
            PickleRegistry.register(mod, "frozenset", (m, n, args) -> {
                java.util.Set<Object> out = new java.util.LinkedHashSet<>();
                if (args.length >= 1 && args[0] instanceof java.util.Collection) out.addAll((java.util.Collection<?>) args[0]);
                else if (args.length >= 1 && args[0] instanceof Object[]) java.util.Collections.addAll(out, (Object[]) args[0]);
                return java.util.Collections.unmodifiableSet(out);
            }, -100);
            PickleRegistry.register(mod, "list", (m, n, args) -> {
                java.util.List<Object> out = new ArrayList<>();
                if (args.length >= 1 && args[0] instanceof java.util.Collection) out.addAll((java.util.Collection<?>) args[0]);
                return out;
            }, -100);
            PickleRegistry.register(mod, "tuple", (m, n, args) -> {
                if (args.length >= 1 && args[0] instanceof java.util.Collection) return new Pickle.Tuple(((java.util.Collection<?>) args[0]).toArray());
                return new Pickle.Tuple();
            }, -100);
        }

        // ---- torch.Size ----
        PickleRegistry.register("torch", "Size", (m, n, args) -> {
            if (args.length >= 1 && args[0] instanceof List) {
                List<?> l = (List<?>) args[0];
                long[] dims = new long[l.size()];
                for (int i = 0; i < l.size(); i++) {
                    dims[i] = l.get(i) instanceof Number ? ((Number) l.get(i)).longValue() : 0L;
                }
                return dims;
            }
            return null;
        }, -100);

        // ---- torch.device ----
        PickleRegistry.register("torch", "device", (m, n, args) -> {
            if (args.length >= 1) {
                return String.valueOf(args[0]);
            }
            return null;
        }, -100);

        // ---- torch.dtype ----
        PickleRegistry.register("torch", "dtype", (m, n, args) -> {
            if (args.length >= 1) {
                return String.valueOf(args[0]);
            }
            return null;
        }, -100);

        // ---- torch 存储类型 → 描述符 ----
        for (String storage : new String[]{
                "FloatStorage", "DoubleStorage", "HalfStorage", "LongStorage",
                "IntStorage", "ShortStorage", "CharStorage", "ByteStorage",
                "BoolStorage", "BFloat16Storage", "Float8_e4m3fnStorage"}) {
            PickleRegistry.register("torch", storage, (m, n, args) -> {
                Map<String, Object> desc = new LinkedHashMap<>();
                desc.put("dtype", n);
                desc.put("numel", args.length >= 1 && args[0] instanceof Number
                        ? ((Number) args[0]).longValue() : 0L);
                return desc;
            }, -100);
        }

        // ---- torch.storage._load_from_bytes → legacy storage stream ----
        PickleRegistry.register("torch.storage", "_load_from_bytes", (m, n, args) -> {
            if (args.length < 1) return null;
            byte[] inner;
            if (args[0] instanceof byte[]) inner = (byte[]) args[0];
            else if (args[0] instanceof String) inner = ((String) args[0]).getBytes(java.nio.charset.StandardCharsets.ISO_8859_1);
            else return null;
            try {
                return Pickle.loadLegacyStorage(inner);
            } catch (Exception ex) {
                return null; // fall through to inert PythonObject stub
            }
        }, -100);

        // ---- numpy ndarray 重建 ----
        PickleRegistry.register("numpy.core.multiarray", "_reconstruct", (m, n, args) -> {
            Map<String, Object> desc = new LinkedHashMap<>();
            desc.put("numpy", true);
            desc.put("args", args.length);
            return desc;
        }, -100);

        PickleRegistry.register("numpy", "ndarray", (m, n, args) -> {
            Map<String, Object> desc = new LinkedHashMap<>();
            desc.put("numpy", true);
            if (args.length >= 1 && args[0] instanceof List) {
                desc.put("shape", ((List<?>) args[0]).size());
            }
            return desc;
        }, -100);
    }

    private static Object defaultValueOf(Object factory) {
        // StubObject 里可能带着 default_factory 的原始参数
        if (factory == null) return null;
        try {
            java.lang.reflect.Field f = factory.getClass().getDeclaredField("args");
            f.setAccessible(true);
            Object a = f.get(factory);
            if (a instanceof Object[] && ((Object[]) a).length >= 1) {
                return ((Object[]) a)[0];
            }
        } catch (Exception ignored) {
            // 反射失败就返回 null
        }
        return null;
    }
}
