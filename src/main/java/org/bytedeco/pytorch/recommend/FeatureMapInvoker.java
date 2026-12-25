package org.bytedeco.pytorch.recommend;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

/**
 * 反射调用推荐模型的 {@code forward}。
 *
 * <p>推荐模型的 forward 形态有若干种，签名各不相同：</p>
 *
 * <ul>
 *   <li>{@code forward(Map<String,Tensor>)} —— 绝大多数 CTR / 排序模型；</li>
 *   <li>{@code forward(Map<String,Tensor>, Map<String,Tensor>)} —— DIN / DIEN / NARM
 *       这类把「稀疏特征」和「序列特征」分开传的模型；</li>
 *   <li>{@code forward(Tensor, Tensor)} —— 知识追踪（概念 id + 作答）；</li>
 *   <li>{@code forward(Tensor, Tensor, Tensor)} —— 图模型（节点特征 + 邻接矩阵）。</li>
 * </ul>
 *
 * <p>本类用反射按参数个数与类型匹配出正确的 forward 并调用，
 * 让 {@link FeatureMapAdapter} 能把任意推荐模型包成单张量输入。</p>
 */
final class FeatureMapInvoker {

    private FeatureMapInvoker() { }

    /** 调用 {@code forward(Map)} 形态。 */
    static Tensor forwardSingle(Module m, Map<String, Tensor> feats) {
        Method fwd = findForward(m, Map.class);
        if (fwd != null) {
            try {
                return (Tensor) fwd.invoke(m, feats);
            } catch (InvocationTargetException e) {
                throw rethrow(e);
            } catch (IllegalAccessException e) {
                throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
            }
        }
        throw new NoSuchMethodError("模型 " + m.getClass().getSimpleName()
                + " 没有 forward(Map) 形态");
    }

    /** 调用 {@code forward(Map, Map)} 形态（稀疏 + 序列）。 */
    static Tensor forwardTwo(Module m, Map<String, Tensor> sparse, Map<String, Tensor> seq) {
        Method fwd = findForward(m, Map.class, Map.class);
        if (fwd != null) {
            try {
                return (Tensor) fwd.invoke(m, sparse, seq);
            } catch (InvocationTargetException e) {
                throw rethrow(e);
            } catch (IllegalAccessException e) {
                throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
            }
        }
        throw new NoSuchMethodError("模型 " + m.getClass().getSimpleName()
                + " 没有 forward(Map, Map) 形态");
    }

    /**
     * 调用 {@code forward(Map, Map, Map)} 形态（稀疏 + 序列 + 目标物品）。
     *
     * <p>典型例子是 DIN：{@code forward(sparseFeats, sequenceFeats, targetFeats)}，
     * 第三张 map 是「每个序列字段对应的目标物品 id」。</p>
     *
     * @param m      模型
     * @param sparse 稀疏特征
     * @param seq    序列特征
     * @param target 目标物品特征
     * @return 模型输出；模型没有该形态时返回 {@code null}
     */
    static Tensor forwardThree(Module m, Map<String, Tensor> sparse,
                                Map<String, Tensor> seq, Map<String, Tensor> target) {
        Method fwd = findForward(m, Map.class, Map.class, Map.class);
        if (fwd == null) return null;
        try {
            return (Tensor) fwd.invoke(m, sparse, seq, target);
        } catch (InvocationTargetException e) {
            throw rethrow(e);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
        }
    }

    /**
     * 调用 {@code forward(Map, Map)} 形态，但两张 map 是按<b>特征名前缀</b>拆的
     * （而不是按「稀疏 / 序列」拆）。
     *
     * <p>典型例子是 DSSM（双塔）：{@code forward(userFeats, itemFeats)}，
     * user 侧特征叫 {@code u0,u1,u2}，item 侧叫 {@code i0,i1,i2}。</p>
     *
     * <p>前缀推断规则：</p>
     * <ul>
     *   <li>把特征名按「首个非数字分隔符」切成两段，例如 {@code u0} → {@code u} + {@code 0}；</li>
     *   <li>若能恰好分成两组前缀，且模型有 {@code forward(Map,Map)}，就按前缀分组调用；</li>
     *   <li>分组键用<b>最长的公共字母前缀</b>，保证 {@code u0,u1} 与 {@code i0,i1} 分开。</li>
     * </ul>
     *
     * @param m     模型
     * @param feats 全部特征
     * @return 模型输出；无法按前缀分组时返回 {@code null}
     */
    static Tensor forwardTwoByPrefix(Module m, Map<String, Tensor> feats) {
        Method fwd = findForward(m, Map.class, Map.class);
        if (fwd == null) return null;

        // 收集特征名的「字母前缀」（数字之前的部分）。
        LinkedHashMap<String, List<String>> groups = new LinkedHashMap<>();
        for (String name : feats.keySet()) {
            String prefix = alphaPrefix(name);
            groups.computeIfAbsent(prefix, k -> new ArrayList<>()).add(name);
        }
        if (groups.size() != 2) return null;

        List<Map.Entry<String, List<String>>> entries = new ArrayList<>(groups.entrySet());
        Map<String, Tensor> g0 = new LinkedHashMap<>();
        Map<String, Tensor> g1 = new LinkedHashMap<>();
        for (Map.Entry<String, List<String>> e : entries) {
            Map<String, Tensor> target = e == entries.get(0) ? g0 : g1;
            for (String n : e.getValue()) {
                target.put(n, feats.get(n));
            }
        }
        // 两侧都非空才算分组成功。
        if (g0.isEmpty() || g1.isEmpty()) return null;

        try {
            return (Tensor) fwd.invoke(m, g0, g1);
        } catch (InvocationTargetException e) {
            throw rethrow(e);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
        }
    }

    /**
     * 调用 {@code forward(Map, Tensor)} 形态。
     *
     * <p>典型例子是 MIND / SINE（特征 map + 序列索引张量）、
     * MultiDomainCTR / D2Q / PEPNet（特征 map + 场景 / 桶 id 张量）。
     * 这些模型的 forward 第一个参数是特征字典、第二个是<b>单个张量</b>，
     * 和 {@code forward(Map, Map)} 有本质区别。</p>
     *
     * @param m      模型
     * @param sparse 稀疏特征 map（序列特征不在其中）
     * @param seq    序列特征 map（备用）
     * @param extra  额外的单个张量
     * @return 模型输出；模型没有该形态时返回 {@code null}
     */
    static Tensor forwardMapTensor(Module m, Map<String, Tensor> sparse,
                                    Map<String, Tensor> seq, Tensor extra) {
        Method fwd = findForward(m, Map.class, Tensor.class);
        if (fwd == null) return null;
        if (extra == null || extra.isNull()) return null;
        try {
            return (Tensor) fwd.invoke(m, sparse, extra);
        } catch (InvocationTargetException e) {
            throw rethrow(e);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
        }
    }

    /**
     * 调用 {@code forward(Map, Map, Map, Map, Map)} 形态。
     *
     * <p>典型例子是 SIM：{@code forward(sparse, seq, cate, time, target)}，
     * 它把特征按「稀疏 / 序列 / 类目 / 时间 / 目标」五类分开传。</p>
     *
     * @param m      模型
     * @param maps   五张 map，顺序与 forward 形参一致
     * @return 模型输出；模型没有该形态时返回 {@code null}
     */
    static Tensor forwardFiveMaps(Module m, Map<String, Tensor>[] maps) {
        Method fwd = findForward(m, Map.class, Map.class, Map.class, Map.class, Map.class);
        if (fwd == null) return null;
        try {
            return (Tensor) fwd.invoke(m, (Object[]) maps);
        } catch (InvocationTargetException e) {
            throw rethrow(e);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
        }
    }

    /**
     * 调用 {@code forward(Map, Map, Tensor)} 形态。
     *
     * <p>典型例子是 MEMBA：{@code forward(sparse, seq, targetIdx)}，
     * 第三个参数是目标物品 id 张量（不是 map）。</p>
     *
     * @param m      模型
     * @param sparse 稀疏特征 map
     * @param seq    序列特征 map
     * @param extra  额外的单个张量（目标物品 id）
     * @return 模型输出；模型没有该形态时返回 {@code null}
     */
    static Tensor forwardTwoMapsTensor(Module m, Map<String, Tensor> sparse,
                                        Map<String, Tensor> seq, Tensor extra) {
        Method fwd = findForward(m, Map.class, Map.class, Tensor.class);
        if (fwd == null) return null;
        if (extra == null || extra.isNull()) return null;
        try {
            return (Tensor) fwd.invoke(m, sparse, seq, extra);
        } catch (InvocationTargetException e) {
            throw rethrow(e);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
        }
    }

    /**
     * 调用 {@code forward(Tensor, Map)} 形态。
     *
     * <p>典型例子是 SearchConversion：{@code forward(queryTokenIds, itemFeatures)}，
     * 第一个参数是查询词 id 张量，第二个参数是物品特征 map。</p>
     *
     * @param m    模型
     * @param t    第一个张量参数
     * @param map  第二个参数（特征 map）
     * @return 模型输出；模型没有该形态时返回 {@code null}
     */
    static Tensor forwardTensorMap(Module m, Tensor t, Map<String, Tensor> map) {
        Method fwd = findForward(m, Tensor.class, Map.class);
        if (fwd == null) return null;
        if (t == null || t.isNull()) return null;
        try {
            return (Tensor) fwd.invoke(m, t, map);
        } catch (InvocationTargetException e) {
            throw rethrow(e);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("无法调用 forward: " + e.getMessage(), e);
        }
    }

    /**
     * 取特征名中数字之前的字母前缀（{@code u0} → {@code u}，{@code seq_feat} → {@code seq_feat}）。 */
    private static String alphaPrefix(String name) {
        int i = 0;
        while (i < name.length() && !Character.isDigit(name.charAt(i))) i++;
        return name.substring(0, i);
    }

    private static RuntimeException rethrow(InvocationTargetException e) {
        Throwable cause = e.getCause();
        if (cause instanceof RuntimeException) return (RuntimeException) cause;
        if (cause instanceof Error) throw (Error) cause;
        return new IllegalStateException("forward 调用失败: " + cause, cause);
    }

    /**
     * 找到参数类型匹配的 forward 方法。
     *
     * @param m    模型
     * @param types 形参类型（按顺序）
     * @return 找到的方法；没找到返回 null
     */
    /**
     * 调用 {@code forwardPair(Map)} 形态（FaceBookDSSM 这类双塔模型）。
     *
     * <p>返回 {@code Tensor[]}，取第 0 个作为输出。</p>
     */
    static Tensor forwardPair(Module m, Map<String, Tensor> feats) {
        Method fwd = findMethod(m, "forwardPair", Map.class);
        if (fwd != null) {
            try {
                Object r = fwd.invoke(m, feats);
                if (r instanceof Tensor[] arr) {
                    return arr.length > 0 ? arr[0] : null;
                }
                if (r instanceof Tensor t) return t;
                throw new IllegalStateException("forwardPair 返回类型不是 Tensor[]");
            } catch (InvocationTargetException e) {
                throw rethrow(e);
            } catch (IllegalAccessException e) {
                throw new IllegalStateException("无法调用 forwardPair: " + e.getMessage(), e);
            }
        }
        throw new NoSuchMethodError("模型 " + m.getClass().getSimpleName()
                + " 没有 forwardPair(Map) 形态");
    }

    /**
     * 调用 {@code forward(Map, Tensor)} 形态（MetaHeac 这类带任务索引的模型）。
     *
     * <p>返回 {@code Map<String, Tensor>}，取第 0 个 value 作为输出。
     * 任务索��用 batch 内第一行。</p>
     */
    static Tensor forwardMapTensorIndex(Module m, Map<String, Tensor> feats,
                                        Tensor taskIdx) {
        Method fwd = findMethod(m, "forward", Map.class, Tensor.class);
        if (fwd != null) {
            try {
                Object r = fwd.invoke(m, feats, taskIdx);
                if (r instanceof Map<?, ?> map) {
                    for (Object v : map.values()) {
                        if (v instanceof Tensor t) return t;
                    }
                    throw new IllegalStateException("forward(Map, Tensor) 返回空 map");
                }
                if (r instanceof Tensor t) return t;
                throw new IllegalStateException("forward(Map, Tensor) 返回类型不支持");
            } catch (InvocationTargetException e) {
                throw rethrow(e);
            } catch (IllegalAccessException e) {
                throw new IllegalStateException("无法调用 forward(Map, Tensor): " + e.getMessage(), e);
            }
        }
        throw new NoSuchMethodError("模型 " + m.getClass().getSimpleName()
                + " 没有 forward(Map, Tensor) 形态");
    }

    /** 按名字 + 参数类型查找方法（不限于 "forward"）。 */
    private static Method findMethod(Module m, String name, Class<?>... types) {
        try {
            Method fwd = m.getClass().getMethod(name, types);
            if (fwd.getDeclaringClass() == Module.class) return null;
            return fwd;
        } catch (NoSuchMethodException e) {
            return null;
        }
    }

    private static Method findForward(Module m, Class<?>... types) {
        try {
            Method fwd = m.getClass().getMethod("forward", types);
            // 基类的 forward 是通用 shim，优先用子类的重载。
            if (fwd.getDeclaringClass() == Module.class) return null;
            return fwd;
        } catch (NoSuchMethodException e) {
            return null;
        }
    }
}
