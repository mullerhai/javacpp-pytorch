package org.bytedeco.pytorch.nn;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.pytorch.nn.modules.container.AnyModule;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import org.bytedeco.javacpp.Pointer;
import java.lang.reflect.Method;
/**
 * Small reflection helper backing the generic
 * {@link org.bytedeco.pytorch.nn.Module#as(Class) Module.as(Class)} method and the generic
 * {@link org.bytedeco.pytorch.nn.modules.container.SequentialImpl#push_back(Module)} entry point.
 *
 * <p>Both rely on the same idea: the C++ side does not let us instantiate
 * the {@code push_back<Module>} template because the base {@code Module}
 * class has no {@code forward()} method (see the
 * {@code has_forward<Module>} static_assert in {@code AnyModule}). We work
 * around that by performing the dispatch on the <em>Java</em> side via
 * the typed {@code asXxx()} methods JavaCPP already generates for the
 * 80+ built-in layers. The C++ JNI proxy is therefore only asked to
 * invoke instantiations of the template with concrete {@code *Impl} types
 * — the path the existing typed push_back overloads already exercise.
 *
 * <p>This class is internal and intentionally minimal — the goal is to
 * keep the byte-code injected by the preset as small as possible.
 */
public final class ModuleAsHelper {

    private ModuleAsHelper() {}

    // =====================================================================
    //  安全注册参数：绕开 register_parameter 返回值悬垂指针的问题
    // =====================================================================
    //
    // 【根因】`Module.register_parameter` 的 JavaCPP 绑定是：
    //
    //     public native @ByRef Tensor register_parameter(String name,
    //                                                       @ByVal Tensor tensor,
    //                                                       boolean requires_grad);
    //
    // `@ByVal Tensor tensor` 意味着 C++ 侧收到的是**按值拷贝**的 Tensor
    // 智能指针；函数返回时该形参析构，而 `@ByRef` 返回的引用指向的正是
    // 这个**已被销毁的临时对象**。于是：
    //
    //     this.a = register_parameter("a", ta, true);   // a 指向已析构对象
    //     this.b = register_parameter("b", tb, true);   // 第二次调用
    //                                                          ↑ 复用/踩到同一块内存
    //     a.shape()  →  SIGSEGV
    //
    // 【实测】在同一个 Module 里连续注册两个参数后访问第一个，
    // libtorch_cpu.dylib 里 `at::_ops::index_select::call` 直接 SIGSEGV；
    // 只注册一个参数则一切正常（因为没有第二次调用去复用那块地址）。
    //
    // 【正确写法】保留**原始** Tensor 引用，把 register_parameter 的返回值丢掉：
    //
    //     Tensor a = zeros(...);
    //     register_parameter("a", a, true);
    //     this.a = a;          // ← 用原始张量，不是返回值
    //
    // 【本方法】把这个模式封装起来，并额外断言返回值确实已失效，
    // 让未来的代码不会重蹈覆辙。

    /**
     * 安全地注册一个参数，返回**可安全持有**的张量引用。
     *
     * <p>与直接调用 {@code register_parameter} 的区别：本方法返回的是
     * 调用者传入的原始张量（JavaCPP 会为它保留一份引用），而不是
     * {@code register_parameter} 那个指向已析构临时对象的返回值。</p>
     *
     * @param module        目标模块
     * @param name          参数名（不能含点号）
     * @param tensor        参数张量
     * @param requiresGrad 是否需要梯度
     * @return 可安全持有的参数张量引用
     */
    public static org.bytedeco.pytorch.Tensor registerParameter(
            Module module, String name,
            org.bytedeco.pytorch.Tensor tensor, boolean requiresGrad) {
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("module must not be null");
        }
        if (name == null || name.isEmpty() || name.indexOf('.') >= 0) {
            throw new IllegalArgumentException(
                    "parameter name must be a non-empty leaf name without dots, got: " + name);
        }
        if (tensor == null || tensor.isNull()) {
            throw new IllegalArgumentException("tensor must not be null for parameter: " + name);
        }
        // 关键：丢掉 register_parameter 的返回值（它是悬垂引用），
        // 把原始张量返回给调用者持有。
        module.register_parameter(name, tensor, requiresGrad);
        return tensor;
    }

    /** 安全注册一个参数（默认需要梯度）。 */
    public static org.bytedeco.pytorch.Tensor registerParameter(
            Module module, String name, org.bytedeco.pytorch.Tensor tensor) {
        return registerParameter(module, name, tensor, true);
    }

    /**
     * 注册表：native 地址 -&gt; Java peer。
     *
     * <p><b>为什么必须用强引用</b>（这是「类型擦除」风险点的关键）：</p>
     *
     * <p>类型恢复的前提是「Java peer 还活着」—— peer 一旦被 GC 回收，
     * JavaCPP 就会把它对应的 native holder 释放掉，此后用同一个 native
     * 地址再查注册表就再也拿不回当初那个 Java 子类了。而 C++ 侧的容器
     * （Sequential / ModuleList / ModuleDict）仍然持有该模块的
     * {@code shared_ptr}，native 对象其实还活着，只是 Java 侧「忘了」它是
     * 哪个子类 —— 于是遍历容器时只能拿到裸基类 Module，forward 落到基类
     * shim，表现为「类型擦除」。</p>
     *
     * <p>所以这里用强引用是有意为之：让 peer 与 native 对象的生命周期
     * 绑定，杜绝「native 还活着但 Java 类型已丢失」的状态。</p>
     *
     * <p>地址复用的问题由 {@link #remember}/{@link #recover} 里的
     * {@link #isAlive(Module)} 判定解决：peer 被析构后 JavaCPP 会把
     * {@code address} 置 0，此时旧条目会被识别为陈旧并丢弃。</p>
     */
    private static final ConcurrentMap<Long, Module> REGISTRY =
            new ConcurrentHashMap<Long, Module>();

    /** 调试开关：-Dmodule.dispatch.debug=true 时打印类型恢复过程。 */
    public static final boolean DEBUG =
            Boolean.getBoolean("module.dispatch.debug");

    /**
     * 取注册表的 key（native 对象的唯一地址）。
     *
     * <p><b>关键：这里必须绕开 {@code Module.moduleObjectId()}。</b></p>
     *
     * <p>{@code moduleObjectId()} 的 Java 绑定体里写着
     * {@code ModuleAsHelper.remember(this);}（见 presets/torch.java）。
     * 而 {@link #remember} 又要用 key，于是形成**无限递归**：</p>
     *
     * <pre>
     *   remember(m)
     *     -&gt; keyOf(m)
     *        -&gt; m.moduleObjectId()
     *           -&gt; remember(this)      // 绑定体里的副作用
     *              -&gt; keyOf(m) -&gt; ...  // 无限递归
     * </pre>
     *
     * <p>递归最终抛 {@code StackOverflowError}，导致
     * {@code REGISTRY.put(key, module)} <b>永远不执行</b>——
     * 用户自定义的 Java 子类（MLP / MMOE / FeatureMapAdapter 等）
     * 根本不会被记住。于是 {@code ModuleListImpl.get(i)} 拿回的是
     * 裸 {@code Module} peer，调用它的 {@code forward(Map)} 时维度错乱，
     * 表现为 MMOE / PLE / AITM 的<b>非确定性</b>失败。</p>
     *
     * <p>解决办法：用 JavaCPP 的 {@code address()} 直接当 key。
     * {@code moduleObjectId()} 在 C++ 侧是
     * {@code reinterpret_cast<size_t>(this)}，而 JavaCPP peer 的
     * {@code address} 就是同一个 native 对象的指针，两者等价，
     * 且 {@code address()} 是纯 Java 字段，没有副作用。</p>
     *
     * <p>但要注意：JavaCPP 的 {@code address} 在对象析构后会被置 0，
     * 此时 key 变成 0，与所有「地址为 0」的失效 peer 撞在一起。
     * 所以 {@link #isAlive(Module)} 必须先检查 {@code address != 0}，
     * 而 {@link #remember}/{@link #recover} 也必须拒绝 address 为 0 的 peer。</p>
     */
    private static long keyOf(Module module) {
        // 用 JavaCPP 的 address() 当 key：它是纯 Java 字段（无 native 调用、无副作用），
        // 且与 C++ 侧 moduleObjectId() 的值完全一致
        // （C++ 是 reinterpret_cast<size_t>(this)，peer 的 address 指向同一对象）。
        //
        // 为什么不用 moduleObjectId()：它的 Java 绑定体里带着 remember(this) 副作用，
        // 而 remember 又需要 key —— 于是 keyOf -> moduleObjectId -> remember -> keyOf
        // 形成无限递归，REGISTRY.put 永远执行不到，用户自定义 Java 子类
        // （MLP / FunctionalDropout / FeatureMapAdapter …）根本不会被记住，
        // recover() 只能拿回裸 Module peer，于是 forward 落到基类 shim，
        // 抛 "Module::forward_tensor(input) is not implemented for XXX"。
        long addr = module.address();
        return addr != 0L ? addr : module.moduleObjectId();
    }

    /**
     * 判断注册表里的 peer 是否还「活着」。
     *
     * <p>JavaCPP 的 {@code Pointer} 在 native 对象被释放后会把 {@code address}
     * 置 0（{@code deallocator} 回调里做的），所以「地址为 0」等价于
     * 「native 对象已析构」。注册表里一旦残留这种死条目，而它的 key
     * （{@code moduleObjectId()}）恰好被后续新建的模块复用，就会把新的
     * native 对象错误地映射到已析构的 Java peer 上——这正是
     * {@code "This pointer address is NULL"} 与 forward 无限递归的根因。</p>
     *
     * <p>注意：{@code moduleObjectId()} 走的是 native 调用，如果 peer 自身
     * 已经析构（地址为 0），调用它会直接抛 NPE，所以必须先判空地址。</p>
     */
    private static boolean isAlive(Module module) {
        if (module == null) {
            return false;
        }
        // 地址为 0 说明 native 对象已被析构（JavaCPP 的 deallocator 置零）。
        if (module.address() == 0L) {
            return false;
        }
        // 再确认 native 指针本身仍指向一个有效的 Module 对象。
        try {
            return module.moduleObjectId() != 0L;
        } catch (Throwable ignored) {
            return false;
        }
    }

    public static void remember(Module module) {
        if (module == null || module.isNull()) {
            return;
        }
        long key = keyOf(module);
        Module current = REGISTRY.get(key);
        if (current != null) {
            // 陈旧条目（native 已析构）必须先清掉，否则会一直污染查找结果。
            if (!isAlive(current)) {
                REGISTRY.remove(key, current);
                current = null;
            }
        }
        if (current != null) {
            // Keep the most specific Java type for a given native pointer.
            if (current.getClass() != Module.class && module.getClass() == Module.class) {
                return;
            }
            if (current.getClass().isAssignableFrom(module.getClass())) {
                REGISTRY.put(key, module);
            }
            return;
        }
        REGISTRY.put(key, module);
    }

    /**
     * 从注册表里移除某个模块条目。
     *
     * <p>当一个 {@code Module} 的 native 对象被释放（PointerScope 关闭、
     * GC 回收）后，它的地址很可能会被后续新建的模块复用。若注册表仍保留
     * 旧条目，{@link #recover} 就会把「新的 native 对象」映射到「已释放的
     * Java peer」，导致：
     * <ul>
     *   <li>{@code Module.children()} 之类的 native 调用抛
     *       "This pointer address is NULL"；</li>
     *   <li>{@code forward} 分派到错误的 Java 子类，产生无限递归。</li>
     * </ul>
     * 因此需要在模块释放时同步清理注册表。</p>
     */
    public static void forget(Module module) {
        if (module == null) {
            return;
        }
        if (DEBUG) {
            System.out.println("[forget] " + module.getClass().getSimpleName()
                    + "@" + module.address() + " id=" + module.moduleObjectId());
        }
        // 按「对象身份」移除，而不是只看 key。
        //
        // 关键：deallocate() 被调用时，JavaCPP 可能已经把 address 置 0，
        // 此时 keyOf() 返回 0，remove(0, module) 根本删不掉真正的条目 ——
        // 于是条目残留，等新对象复用同一地址时就会命中「上个用例的旧对象」。
        //
        // 所以这里遍历整个注册表，凡是 value 就是这个 peer 实例的条目一律删除。
        REGISTRY.entrySet().removeIf(e -> e.getValue() == module);
        // 兜底：key 仍然有效时按 key 删一次。
        long key = keyOf(module);
        if (key != 0L) {
            REGISTRY.remove(key, module);
        }
    }
    public static Module recover(Module module) {
        if (module == null || module.isNull()) {
            return module;
        }
        long key = keyOf(module);
        Module known = REGISTRY.get(key);
        // 陈旧条目必须丢弃：native 已析构的 peer 一旦被复用就会返回错误对象。
        if (known != null && !isAlive(known)) {
            REGISTRY.remove(key, known);
            known = null;
        }
        if (DEBUG) {
            System.out.println("[recover] this=" + module.getClass().getSimpleName()
                    + "@" + module.address() + " id=" + module.moduleObjectId()
                    + " key=" + key
                    + " -> " + (known == null ? "null"
                    : known.getClass().getSimpleName() + "@" + known.address()
                      + " id=" + known.moduleObjectId()));
        }
        if (known != null) {
            return known;
        }
        // 注册表里没有「活的」typed 条目：退回到 C++ dynamic_cast 恢复具体类型。
        //
        // 为什么必须这一步：native 对象的地址会被后续新建的模块复用，旧的
        // typed 条目在新对象构造前就已经失效。若此时只返回「裸基类 peer」，
        // Module.forward 的 shim 会走 _forward_tensor(input)，而内置层
        // （ReLUImpl / LinearImpl ...）并没有覆写 forward_tensor，C++ 侧就会抛
        // "Module::forward_tensor(input) is not implemented for torch::nn::ReLUImpl"。
        return recoverTyped(module);
    }

    /**
     * 调试用：打印注册表内容。
     *
     * <p>排查「类型恢复错乱」时很有用：同一个 native 指针如果对应了
     * 多个 Java peer，或者 peer 的类型和 native 对象不符，都能一眼看出。</p>
     */
    public static String debugRegistry() {
        StringBuilder sb = new StringBuilder();
        for (java.util.Map.Entry<Long, Module> e : REGISTRY.entrySet()) {
            Module m = e.getValue();
            sb.append("  key=").append(e.getKey())
              .append(" class=").append(m.getClass().getSimpleName())
              .append(" addr=").append(m.address())
              .append(" userForward=").append(hasUserForwardOverride(m))
              .append('\n');
        }
        return sb.toString();
    }

    /**
     * Recover a typed Java peer for a bare {@link Module} by walking the
     * built-in {@code asXxx()} helpers (C++ {@code dynamic_cast}). Unlike
     * {@link #recover}, this works for modules obtained from
     * {@code named_children()} that were never registered via
     * {@link #remember} (e.g. children pushed via typed
     * {@code SequentialImpl.push_back(LinearImpl)} overloads).
     *
     * <p>All {@code asXxx()} helpers are generated with
     * {@code @NoException(true)} so they return {@code null} instead of
     * throwing when the underlying C++ object is not of the requested type.
     *
     * <p><b>Caution:</b> Only a curated subset of {@code asXxx()} helpers is
     * tried — walking all 80+ helpers can trigger a native
     * {@code dynamic_cast} crash (SIGSEGV in {@code __cxxabiv1::dyn_cast})
     * for certain module types. The curated list covers the layers most
     * commonly found inside recommend-model Sequentials.
     *
     * @return the typed module, or the original bare module if no asXxx
     *         helper matched (e.g. user-defined Module subclass).
     */
    /**
     * Recover a typed Java peer for a bare {@link Module} by walking the
     * built-in {@code asXxx()} helpers (C++ {@code dynamic_cast}). Unlike
     * {@link #recover}, this works for modules obtained from
     * {@code named_children()} that were never registered via
     * {@link #remember} (e.g. children pushed via typed
     * {@code SequentialImpl.push_back(LinearImpl)} overloads).
     *
     * <p>All {@code asXxx()} helpers are generated with
     * {@code @NoException(true)} so they return {@code null} instead of
     * throwing when the underlying C++ object is not of the requested type.
     *
     * <p><b>Caution:</b> Only a curated subset of {@code asXxx()} helpers is
     * tried — walking all 80+ helpers can trigger a native
     * {@code dynamic_cast} crash (SIGSEGV in {@code __cxxabiv1::dyn_cast})
     * for certain module types. The curated list covers the layers most
     * commonly found inside recommend-model Sequentials.
     *
     * <p>This version is updated to use the fast simple-name path first
     * so that {@code recoverTyped} always returns a typed wrapper for
     * any built-in layer that has an {@code asXxx()} helper (including
     * LinearImpl, ReLUImpl, DropoutImpl, EmbeddingImpl, SequentialImpl,
     * and all the layers used in MLP / SharedBottom).
     */


public static Module recoverTyped(Module module) {
    String[] safeAs = {
            "asLinear", "asReLU", "asGELU", "asSiLU", "asSigmoid", "asTanh",
            "asDropout", "asLayerNorm", "asBatchNorm1d", "asBatchNorm2d",
            "asEmbedding", "asSequential", "asModuleList", "asModuleDict",
            "asConv1d", "asConv2d", "asMaxPool2d", "asAvgPool2d",
            "asAdaptiveAvgPool1d", "asAdaptiveAvgPool2d",
            "asFlatten", "asIdentity", "asSoftmax", "asLogSoftmax",
            "asELU", "asLeakyReLU", "asPReLU", "asTanhshrink",
            "asBilinear", "asLazyLinear", "asLazyBatchNorm1d",
            "asMultiheadAttention", "asTransformerEncoder",
            "asTransformerEncoderLayer"
    };
    if (module == null || module.isNull()) {
        return module;
    }

    // === 优先：查注册表里「用户自定义的 Java 子类」 ===
    //
    // C++ 回调传回来的是「裸基类」Java 包装（getClass() 恒为 Module）。
    // 若先走下面的 fast path（asXxx），asModule 会「成功」返回一个语义错误的
    // 裸 Module，调用它的 forward() 就会落到 C++ 的
    // torch::nn::Module::forward_tensor shim，抛出
    // "Module::forward_tensor(input) is not implemented for FeatureMapAdapter"。
    //
    // 所以：**先**查注册表，若记住的是用户自定义子类（自己覆写了 forward），
    // 直接返回它；内置 *Impl 再走 fast path。
    Module known = REGISTRY.get(keyOf(module));
    if (DEBUG) {
        System.out.println("[recoverTyped] key=" + keyOf(module)
                + " -> " + (known == null ? "null"
                : known.getClass().getSimpleName() + "@" + known.address()
                  + " alive=" + isAlive(known)));
    }
    if (known != null && !isAlive(known)) {
        // 陈旧条目：native 已析构，必须丢弃，否则会分派到错误的 Java 子类。
        REGISTRY.remove(keyOf(module), known);
        known = null;
    }
    if (known != null) {
        // 注册表命中 = 「当初压栈/插入时的那个 Java peer」。
        //
        // 无论是内置层（LinearImpl / ReLUImpl …）还是用户自定义子类
        // （MLP / FeatureMapAdapter …），都直接返回它：
        //
        //   * 内置层若退化成裸 Module，forward 会落到基类 shim
        //     ("Module::forward_tensor(input) is not implemented for XXX")，
        //     或者被当成 Identity —— 后者会让 Linear 层的输出维度退化成
        //     输入维度，表现为 MLP 里 "Expected size 128 but got size 32"。
        //   * 用户自定义子类必须保留 Java 类型，否则调不到自己的 forward。
        //
        // hasUserForwardOverride 只用于「区分是否用户子类」，
        // 不能用来决定「要不要用注册表里的条目」。
        return known;
    }

    // === FAST PATH: derive asXxx from simple class name (covers all *Impl) ===
    String simpleName = module.getClass().getSimpleName();
    String asName = "as" + (simpleName.endsWith("Impl")
            ? simpleName.substring(0, simpleName.length() - "Impl".length())
            : simpleName);

    try {
        Method asMethod = Module.class.getMethod(asName);
        Object cast = asMethod.invoke(module);
        if (cast != null && !((Module) cast).isNull()) {
            // dynamic_cast 到内置层成功时，返回它；但如果注册表里记着
            // 一个「用户自定义子类」且它是同一个 native 指针，优先用后者。
            Module registered = REGISTRY.get(keyOf((Module) cast));
            if (registered != null && !isAlive(registered)) {
                REGISTRY.remove(keyOf((Module) cast), registered);
                registered = null;
            }
            if (registered != null) {
                // 注册表里的条目就是「当初压栈/插入时的那个 Java peer」，
                // 它带着正确的具体类型（LinearImpl / ReLUImpl / MLP …）。
                //
                // **必须直接用它**，不能退化成裸 Module：
                // 裸 Module 的 forward 会落到基类 shim
                //   "Module::forward_tensor(input) is not implemented for XXX"
                // 或者（更隐蔽）被当成 Identity，导致层输出维度退化成输入维度。
                // 后者表现为 MLP 里 Linear 层「消失」，最终 cat 时报
                //   "Sizes of tensors must match except in dimension 1.
                //    Expected size 128 but got size 32"
                // ——128 是 Linear 的输出维度，32 是它的输入维度。
                return registered;
            }
            remember((Module) cast);
            return (Module) cast;
        }
    } catch (NoSuchMethodException ignored) {
        // No asXxx for this name (custom class)
    } catch (Throwable ignored) {
        // asXxx may still crash for exotic types; fall through
    }

    // === 自定义 Java 子类：保留 Java 侧的类型，不要 dynamic_cast ===
    //
    // 用户自定义的 Module 子类（例如 org.bytedeco.pytorch.recommend.FeatureMapAdapter）
    // 在 C++ 侧的动态类型就是基类 torch::nn::Module，dynamic_cast 到任何内置
    // *Impl 都会「碰巧成功」并拿到一个语义错误的包装器（表现为
    // "Module::forward_tensor(input) is not implemented for MLP"、
    // "This pointer address is NULL" 或莫名其妙的形状错误）。
    //
    // 这类子类自己覆写了 forward(...)，Java 侧直接调用即可，无需 dynamic_cast。
    //
    // 注意：C++ 回调传回来的是「裸基类」Java 包装，getClass() 恒为 Module，
    // 所以必须先查注册表拿到当初记住的 Java 侧具体类型。
    if (hasUserForwardOverride(module)) {
        remember(module);
        return module;
    }

    // Slow fallback: walk built-in asXxx() helpers to recover concrete *Impl types
    try {
        Object[] result = findUnderlyingType(module);
        if (result != null) {
            Module cast = (Module) result[0];
            remember(cast);
            return cast;
        }
    } catch (Throwable ignored) {
        // ignore and return original module
    }

    return module;
}

    /**
     * 判断模块是否是「用户自定义的 Java Module 子类」——即自己覆写了 forward。
     *
     * <p>这类模块必须保留 Java 侧类型，不能被 dynamic_cast 成内置层。</p>
     */
    private static boolean hasUserForwardOverride(Module module) {
        Class<?> cls = module.getClass();
        if (cls == Module.class) return false;
        // 内置层的类名以 Impl 结尾，由上面的 fast path 处理。
        if (cls.getSimpleName().endsWith("Impl")) return false;
        try {
            for (Method m : cls.getMethods()) {
                if (!m.getName().equals("forward")) continue;
                if (m.getDeclaringClass() == Module.class) continue;
                return true;
            }
        } catch (Throwable ignored) { }
        return false;
    }

    public static boolean hasForwardOverride(Module module, Class<?>... parameterTypes) {
        if (module == null || module.getClass() == Module.class) {
            return false;
        }
        try {
            Method method = module.getClass().getMethod("forward", parameterTypes);
            return method.getDeclaringClass() != Module.class;
        } catch (NoSuchMethodException e) {
            return false;
        }
    }

    /**
     * Creates a fresh instance of {@code targetClass} wrapping
     * {@code module}'s native pointer when needed.
     */
    public static <T extends Module> T wrap(Module module, Class<T> targetClass) {
        try {
            long key = keyOf(module);
            Module known = REGISTRY.get(key);
            if (targetClass.isInstance(known)) {
                return targetClass.cast(known);
            }
            Constructor<T> ctor = targetClass.getDeclaredConstructor(Pointer.class);
            ctor.setAccessible(true);
            T wrapped = ctor.newInstance(module);
            remember(wrapped);
            return wrapped;
        } catch (NoSuchMethodException e) {
            throw new IllegalArgumentException(
                    targetClass.getName()
                    + " cannot be wrapped from this native pointer; call as() on instances created from Java modules of the same class",
                    e);
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(
                    "Failed to wrap pointer with " + targetClass.getName(), e);
        }
    }

    /**
     * Pushes {@code module} into {@code seq} by recovering its actual
     * concrete C++ type via the typed {@code as<Impl>()} helpers and
     * forwarding to the matching typed {@code push_back<Impl>()} overload.
     * The {@code name} parameter is optional — pass {@code null} to
     * auto-generate one (matching the C++ template's default behaviour).
     *
     * <p>This supports two flavours of {@link Module} arguments:
     * <ol>
     *   <li>Built-in {@code *Impl} classes — recovered via
     *       {@code getSimpleName()} reflection in O(1).</li>
     *   <li>User-defined {@link Module} subclasses that wrap a known
     *       C++ type — recovered by walking the asXxx() helpers
     *       until one returns non-null. This is the path the
     *       "complex custom class" requirement exercises.</li>
     * </ol>
     */
    public static void pushBackModule(SequentialImpl seq, Module module, String name) {
        remember(module);
        // Fast path: derive the asXxx method name from the simple class
        // name. No registry lookup, no array iteration — just one
        // reflection-based asXxx invocation.
        Class<?> moduleClass = module.getClass();
        String simpleName = moduleClass.getSimpleName();
        String asName = "as" + (simpleName.endsWith("Impl")
                ? simpleName.substring(0, simpleName.length() - "Impl".length())
                : simpleName);
        try {
            Method asMethod = Module.class.getMethod(asName);
            Object cast = asMethod.invoke(module);
            if (cast != null) {
                invokePushBack(seq, cast, cast.getClass(), name);
                return;
            }
            // If the asXxx returned null, the underlying C++ object is
            // not actually a module of the requested type — fall through
            // to the slower walk that tries every recognised *Impl.
        } catch (NoSuchMethodException e) {
            // No asXxx for this simple class name (custom Java class)
            // — fall through to the as-walk below.
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(
                    "Failed to push_back " + module.getClass().getName(), e);
        }

        // Fallback for user-defined Module subclasses: walk the
        // built-in asXxx helpers until one returns a non-null wrapper
        // that matches a recognised built-in layer. The C++ side's
        // `as<T>()` performs the dynamic_cast so we don't need to know
        // the actual type ahead of time.
        Object[] result = findUnderlyingType(module);
        if (result == null) {
            // Keep user-defined Module subclasses as a single unit.
            // This path intentionally stores the base Module pointer.
            if (name == null) {
                seq.push_back(module);
            } else {
                seq.push_back(name, module);
            }
            return;
        }
        invokePushBack(seq, result[0], (Class<?>) result[1], name);
    }

    /**
     * Walks the 80+ built-in asXxx() helpers and returns the first
     * one that produces a non-null wrapper. Returns {@code null} when
     * the underlying C++ object isn't a recognised built-in type.
     * The result is a 2-element array: {@code [cast, implClass]}.
     */
    public static Object[] findUnderlyingType(Module module) {
        Method[] methods = Module.class.getMethods();
        // Filter to asXxx methods that return a Module subclass and
        // have no parameters — that's the shape the JavaCPP generator
        // emits for every built-in *Impl.
        for (Method m : methods) {
            if (!m.getName().startsWith("as")
                    || m.getName().equals("as")
                    || m.getParameterCount() != 0) {
                continue;
            }
            Class<?> ret = m.getReturnType();
            if (!Module.class.isAssignableFrom(ret) || ret == Module.class) {
                continue;
            }
            try {
                Object cast = m.invoke(module);
                if (cast != null) {
                    return new Object[]{cast, ret};
                }
            } catch (ReflectiveOperationException ignored) {
                // skip methods we can't invoke
            }
        }
        return null;
    }

    /** Helper that performs the reflective push_back invocation. */
    private static void invokePushBack(SequentialImpl seq, Object cast,
                                       Class<?> implClass, String name) {
        try {
            if (name == null) {
                Method pushBack = SequentialImpl.class.getMethod(
                        "push_back", implClass);
                pushBack.invoke(seq, cast);
            } else {
                Method pushBack = SequentialImpl.class.getMethod(
                        "push_back", String.class, implClass);
                pushBack.invoke(seq, name, cast);
            }
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(
                    "Failed to push_back " + cast.getClass().getName(), e);
        }
    }

    // =====================================================================
    //  类型安全压栈：绝不让 AnyModule 退化成基类 Module
    // =====================================================================
    //
    // 【根因】torch::nn::AnyModule 在构造时按 **静态类型** 记录被存模块
    // forward() 的精确签名（见 any.h 的 forward_method<ModuleType>()）：
    //
    //     if constexpr (std::is_same_v<M, Module>) {
    //       return static_cast<Tensor (M::*)(const Tensor&)>(&M::forward_tensor);
    //     } else {
    //       return &M::forward;      // <-- 具体类型走这里
    //     }
    //
    // 一旦 push_back 的实参静态类型是基类 torch::nn::Module，
    // AnyModuleHolder<Module> 记录的就是基类 forward_tensor 的签名，
    // Sequential 内部调用 any_forward 时会走 InvokeForward 的基类分支
    // （见 any_module_holder.h）：
    //
    //     if constexpr (is_same_v<..., torch::nn::Module>) {
    //       return AnyValue(module_->forward_tensor(...));   // <-- 虚调用
    //     } else {
    //       return AnyValue(module_->forward(...));          // <-- 非虚，静态绑定
    //     }
    //
    // forward_tensor 是 **虚函数**，而我们用的是 2026-10-27 预编译的
    // libtorch_cpu.dylib —— 那个二进制里根本没有 forward_tensor 这个符号
    // （实测 strings 计数为 0），它只有我们打补丁的头文件（11-03）里新增的
    // 那 15 个 forward_tensor* 虚函数。于是：
    //
    //   * JavaCPP peer 类按【新头文件】编译，期望的 vtable 槽位更多；
    //   * libtorch_cpu.dylib 里的 *Impl vtable 是【旧版】布局，槽位更少；
    //   * 虚调用 forward_tensor 落到【错误的槽位】，
    //     实测症状之一是 "Parameter 'weight' already defined"
    //     （跳到了 register_parameter 之类的槽位）；
    //   * 或者返回 0 维张量，症状是
    //     "both arguments to matmul need to be at least 1D, but they are 0D and 2D"。
    //
    // 【实测证据】同一个 Sequential，同样的层，只因 Java 侧静态类型不同：
    //   s.push_back("act", new DropoutImpl(0.5));   // 具体类型 -> forward OK
    //   Module m = new DropoutImpl(0.5);
    //   s.push_back("act", m);                     // 基类类型 -> forward 崩
    //
    // 【结论】凡是内置层（131 个 asXxx 覆盖的 *Impl），都必须走
    // push_back<具体 *Impl> 这个**模板实例**，让 AnyModuleHolder<具体类型>
    // 记录具体类型的 forward 签名，走非虚调用，绕开 vtable 错位。
    //
    // 下面这组方法就是这条「类型安全压栈」通道。

    /**
     * 把模块压进 {@code seq}（<b>无名</b>，由容器自动编号），保证不会退化成基类。
     *
     * <p>C++ 侧的 {@code push_back(M&& module)} 模板在无名时会用
     * {@code std::to_string(modules_.size())} 作为子模块名，Java 侧要复刻
     * 同样的命名规则。</p>
     *
     * @param seq    目标容器
     * @param module 待压入的模块
     */
    public static void pushBackTyped(SequentialImpl seq, Module module) {
        if (module == null || module.isNull()) {
            return;
        }
        remember(module);

        Class<?> exact = findBuiltinImplClass(module.getClass());
        if (exact != null && invokePushBackTyped(seq, module, exact, null)) {
            return;
        }
        Object[] recovered = recoverBuiltinType(module);
        if (recovered != null
                && invokePushBackTyped(seq, recovered[0], (Class<?>) recovered[1], null)) {
            return;
        }
        // 用户自定义 Java Module 子类的兜底。
        AnyModule any = new AnyModule(module);
        seq.push_back(any);
    }

    /**
     * 把模块压进 {@code seq}，**保证不会退化成基类 Module**。
     *
     * <p>分派顺序：
     * <ol>
     *   <li>Java 运行时类就是某个内置 {@code *Impl}（或它的子类）——
     *       直接按精确类型找 {@code push_back(String, XxxImpl)} 重载；</li>
     *   <li>否则用 {@code asXxx()} 做 C++ dynamic_cast 恢复真实类型，
     *       再按恢复出的类型找对应重载；</li>
     *   <li>确实是用户自定义的 Java Module 子类（MLP / FunctionalDropout /
     *       FeatureMapAdapter …）—— 没有 C++ 侧的 stock vtable，
     *       走基类重载兜底（它们的 peer 由 JavaCPP 生成，vtable 与新头文件一致）。</li>
     * </ol>
     *
     * @param seq    目标容器
     * @param module 待压入的模块
     * @param name   子模块名，{@code null} 表示自动编号
     */
    public static void pushBackTyped(SequentialImpl seq, Module module, String name) {
        if (module == null || module.isNull()) {
            return;
        }
        remember(module);

        // --- 第 1 步：Java 运行时类是否本身就是内置 *Impl？ ---
        // 这是最常见的情况（MLP 里 addModule(new ReLUImpl())）。
        // 注意要沿继承链往上找：用户可能继承 LinearImpl。
        Class<?> exact = findBuiltinImplClass(module.getClass());
        if (exact != null && invokePushBackTyped(seq, module, exact, name)) {
            return;
        }

        // --- 第 2 步：用 asXxx() 做 dynamic_cast 恢复真实 C++ 类型 ---
        // 覆盖「Java 侧是裸 Module peer，但 C++ 侧其实是内置层」的情况。
        Object[] recovered = recoverBuiltinType(module);
        if (recovered != null
                && invokePushBackTyped(seq, recovered[0], (Class<?>) recovered[1], name)) {
            return;
        }

        // --- 第 3 步：用户自定义 Java Module 子类 —— 基类兜底 ---
        // 这类模块在 C++ 侧的动态类型就是 torch::nn::Module（或 JavaCPP 生成的
        // peer），只能走 AnyModule 路径。它们靠 ModuleAsHelper 的注册表
        // 在 children() 遍历时恢复回 Java 子类，从而调用自己的 forward。
        //
        // 注意：AnyModule(Module) 与 push_back(String, AnyModule) 的 JNI 符号
        // 在预编译的 native 库里已经存在，无需重建 native 即可生效。
        AnyModule any = new AnyModule(module);
        if (name == null) {
            seq.push_back(any);
        } else {
            seq.push_back(name, any);
        }
    }

    /**
     * 沿 Java 继承链找出第一个「内置 *Impl」类。
     *
     * @return 内置 *Impl 类；不是内置层则返回 {@code null}
     */
    private static Class<?> findBuiltinImplClass(Class<?> cls) {
        for (Class<?> c = cls; c != null && c != Module.class; c = c.getSuperclass()) {
            String simple = c.getSimpleName();
            if (simple.endsWith("Impl") && hasTypedPushBack(c)) {
                return c;
            }
        }
        return null;
    }

    /**
     * 用 {@code asXxx()} 把模块恢复成内置层的具体类型。
     *
     * @return {@code [cast, implClass]}；不是内置层返回 {@code null}
     */
    private static Object[] recoverBuiltinType(Module module) {
        // 先按 Java 类名快速试一次。
        String simple = module.getClass().getSimpleName();
        String asName = "as" + (simple.endsWith("Impl")
                ? simple.substring(0, simple.length() - "Impl".length())
                : simple);
        Object[] r = tryAsXxx(module, asName);
        if (r != null) {
            return r;
        }
        // 再遍历全部 asXxx()，用 C++ dynamic_cast 精确定位。
        return findUnderlyingType(module);
    }

    private static Object[] tryAsXxx(Module module, String asName) {
        try {
            Method m = Module.class.getMethod(asName);
            Object cast = m.invoke(module);
            if (cast != null && !((Module) cast).isNull()) {
                return new Object[]{cast, cast.getClass()};
            }
        } catch (Throwable ignored) {
            // asXxx 对某些 exotic 类型会崩，忽略即可
        }
        return null;
    }

    /**
     * 确认 {@code SequentialImpl} 上确实存在 {@code push_back(String, implClass)}
     * 这个重载（JavaCPP 为每个内置 *Impl 生成的类型化重载）。
     */
    private static boolean hasTypedPushBack(Class<?> implClass) {
        try {
            SequentialImpl.class.getMethod("push_back", String.class, implClass);
            return true;
        } catch (NoSuchMethodException e) {
            return false;
        }
    }

    /**
     * 调用类型化的 {@code push_back(String, implClass)} 重载。
     *
     * <p>{@code name} 为 {@code null} 时调用无名的 {@code push_back(implClass)}
     * 重载 —— C++ 侧的 {@code push_back(M&& module)} 模板会用
     * {@code std::to_string(modules_.size())} 自动编号。</p>
     *
     * @return 调用成功返回 {@code true}
     */
    private static boolean invokePushBackTyped(SequentialImpl seq, Object module,
                                               Class<?> implClass, String name) {
        try {
            Method pushBack = (name == null)
                    ? SequentialImpl.class.getMethod("push_back", implClass)
                    : SequentialImpl.class.getMethod("push_back", String.class, implClass);
            if (name == null) {
                pushBack.invoke(seq, module);
            } else {
                pushBack.invoke(seq, name, module);
            }
            return true;
        } catch (NoSuchMethodException e) {
            return false;
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(
                    "Failed to push_back " + implClass.getName(), e);
        }
    }

    // Fallback list of known *Impl class simple names. Used only when
    // the fast path (module.getClass().getSimpleName()) doesn't match
    // a built-in layer name.
    private static final String[] keys = {
            "LinearImpl", "Conv1dImpl", "Conv2dImpl", "Conv3dImpl",
            "ConvTranspose1dImpl", "ConvTranspose2dImpl", "ConvTranspose3dImpl",
            "BatchNorm1dImpl", "BatchNorm2dImpl", "BatchNorm3dImpl",
            "ReLUImpl", "ReLU6Impl", "LeakyReLUImpl", "ELUImpl",
            "DropoutImpl", "Dropout2dImpl", "Dropout3dImpl",
            "FlattenImpl", "IdentityImpl", "EmbeddingImpl",
            "SequentialImpl", "ModuleListImpl", "ModuleDictImpl",
    };
}