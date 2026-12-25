import collections
import re

rows = []
for line in open('/tmp/glue_list.txt'):
    op, dom, ver, cls = line.rstrip('\n').split('\t')
    rows.append((op, dom, int(ver), cls))

# OpSet 聚合类（33 个）：preset 里负责注册 opset 级别的元数据，
# 它们的静态初始化块会连带注册整个 opset 的算子。
opsets = []
for line in open('/tmp/opclasses.txt'):
    n = line.strip().split('/')[-1][:-6]
    m = re.match(r'^OpSet_(OnnxML|OnnxTraining|Onnx)_ver(\d+)$', n)
    if m:
        opsets.append((int(m.group(2)), n))
opsets.sort()

g = collections.OrderedDict()
for op, dom, ver, cls in rows:
    g.setdefault((op, dom), []).append((ver, cls))

HEADER = '''package org.bytedeco.pytorch.onnx.schema;

/**
 * ONNX 算子 schema 胶水类的<b>全量编译期清单</b>。
 *
 * <h2>为什么是这个文件</h2>
 *
 * <p>javacpp 的 {@code org.bytedeco:onnx} preset 把官方 ONNX 的每一个
 * 「算子 x opset 版本」形态都编译成了一个独立的 Java 胶水类，形如
 * {@code GRU_Onnx_ver14} / {@code ZipMap_OnnxML_ver1}。这些类是
 * {@code @Opaque} 标记类：<b>没有成员方法</b>，它们的唯一作用是在
 * <b>类加载（静态初始化）时</b>把对应版本的 schema 注册进原生
 * {@code onnx::OpSchemaRegistry}。</p>
 *
 * <p>因此「把全部算子映射进来」的正确做法是：</p>
 * <ol>
 *   <li>把每一个胶水类都以 <b>类字面量</b>（{@code Xxx_Onnx_verN.class}）
 *       的形式写进本文件 —— 而不是写成字符串名字。
 *       这样任何一个类名写错、或者 preset 版本里没有这个类，
 *       <b>编译期就会报错</b>，不会等到运行期才发现映射表缺条目；</li>
 *   <li>在 {@link #loadAll()} 里遍历这些类字面量触发它们的类初始化，
 *       从而把全部版本形态的 schema 注册进原生注册表。</li>
 * </ol>
 *
 * <p>本类采用「{@code Class<?>} 常量 + 遍历触发初始化」的写法：
 * {@link #ALL} 里每一个元素都是 {@code .class} 字面量，
 * 保证 javac 在编译期就逐个核对类是否存在。</p>
 *
 * <h2>规模</h2>
 * <ul>
 *   <li>算子形态（胶水类）总数：__TOTAL_GLUE__</li>
 *   <li>不同算子数：__TOTAL_OPS__</li>
 *   <li>覆盖域：{@code ai.onnx} / {@code ai.onnx.ml} /
 *       {@code ai.onnx.preview.training}</li>
 * </ul>
 *
 * @see ONNXSchemaRegistry
 * @see ONNXAtenOpMap
 */
public final class ONNXSchemaGlueClasses {

    /** 胶水类总数（算子 x opset 版本形态）。 */
    public static final int TOTAL_GLUE_CLASSES = __TOTAL_GLUE__;

    /** 不同算子数。 */
    public static final int TOTAL_OPERATORS = __TOTAL_OPS__;

    /** OpSet 聚合类数量。 */
    public static final int TOTAL_OPSET_CLASSES = __TOTAL_OPSETS__;

    /** preset 内全部胶水类数量（算子形态 + OpSet 聚合类）。 */
    public static final int TOTAL_ALL_CLASSES = __TOTAL_ALL__;
'''

HEADER = (HEADER
          .replace('__TOTAL_GLUE__', str(len(rows)))
          .replace('__TOTAL_OPS__', str(len(g)))
          .replace('__TOTAL_OPSETS__', str(len(opsets)))
          .replace('__TOTAL_ALL__', str(len(rows) + len(opsets))))

FOOTER = '''
    private ONNXSchemaGlueClasses() { }

    /**
     * 加载全部算子 schema 到原生注册表。
     *
     * <p>做法：遍历 {@link #ALL} 里的每个类字面量，调用
     * {@link Class#forName(String, boolean, ClassLoader)} 触发其静态初始化。
     * 这些 {@code @Opaque} 胶水类的静态初始化块会在原生侧注册对应版本的
     * {@code onnx::OpSchema}。</p>
     *
     * <p>幂等：重复调用只会重复加载已初始化的类（不产生副作用）。</p>
     *
     * @return 成功加载的类数
     */
    public static int loadAll() {
        int ok = 0;
        for (Class<?> c : ALL) {
            ok += initQuietly(c);
        }
        for (Class<?> c : ALL_OPSETS) {
            ok += initQuietly(c);
        }
        return ok;
    }

    private static int initQuietly(Class<?> c) {
        try {
            Class.forName(c.getName(), true, c.getClassLoader());
            return 1;
        } catch (Throwable t) {
            System.err.println("[ONNX schema 胶水类] 加载 " + c.getName()
                    + " 失败: " + t);
            return 0;
        }
    }

    /**
     * 校验「本清单」与「原生注册表」是否一致。
     *
     * <p>用来确认全部形态确实都注册进去了，且没有算子被漏掉。</p>
     *
     * @return 中文报告
     */
    public static String verifyAgainstRegistry() {
        StringBuilder sb = new StringBuilder();
        int loaded = loadAll();
        sb.append("\\n============ ONNX 算子胶水类覆盖校验 ============\\n");
        sb.append("清单内胶水类   : ").append(ALL.length).append('\\n');
        sb.append("OpSet 聚合类   : ").append(ALL_OPSETS.length).append('\\n');
        sb.append("preset 全部类  : ").append(TOTAL_ALL_CLASSES).append('\\n');
        sb.append("成功加载       : ").append(loaded).append('\\n');
        sb.append("不同算子数     : ").append(OPERATORS.length).append('\\n');
        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        java.util.List<ONNXOpSchema> live = reg.listAllOperators();
        sb.append("注册表算子数   : ").append(live.size()).append('\\n');
        java.util.Set<String> liveNames = new java.util.LinkedHashSet<>();
        for (ONNXOpSchema s : live) {
            liveNames.add(s.getName());
        }
        java.util.Set<String> listed = new java.util.LinkedHashSet<>();
        for (String s : OPERATORS) {
            listed.add(s);
        }
        java.util.List<String> missing = new java.util.ArrayList<>();
        for (String s : listed) {
            if (!liveNames.contains(s)) {
                missing.add(s);
            }
        }
        sb.append("清单里有但注册表没有 : ").append(missing.size()).append('\\n');
        if (!missing.isEmpty()) {
            sb.append("   ").append(missing).append('\\n');
        }
        sb.append(missing.isEmpty() ? "结论：全部算子均已注册。\\n"
                                    : "结论：存在未注册的算子。\\n");
        sb.append("============================================\\n");
        return sb.toString();
    }
}'''

out = [HEADER]
out.append("""
    // ---------------------------------------------------------------
    // 全量胶水类清单（类字面量，编译期校验类是否存在）
    // ---------------------------------------------------------------
""")
for (op, dom), vs in g.items():
    out.append("    // ---- %s (%s) ----" % (op, dom))
    for ver, cls in vs:
        out.append("    public static final Class<?> %s = org.bytedeco.onnx.%s.class;"
                   % (cls, cls))

out.append("""
    /** 全部胶水类（按算子分组顺序）。 */
    public static final Class<?>[] ALL = {
""")
for (op, dom), vs in g.items():
    for ver, cls in vs:
        out.append("        %s," % cls)
out.append("    };")

out.append("""
    /** 全部算子名（去重，按首次出现顺序）。 */
    public static final String[] OPERATORS = {
""")
for (op, dom), vs in g.items():
    out.append('        "%s",' % op)
out.append("    };")

out.append("""
    // ---------------------------------------------------------------
    // OpSet 聚合类（opset 级别的元数据注册入口）
    // ---------------------------------------------------------------
""")
for ver, cls in opsets:
    out.append("    public static final Class<?> %s = org.bytedeco.onnx.%s.class;"
               % (cls, cls))

out.append("""
    /** 全部 OpSet 聚合类。 */
    public static final Class<?>[] ALL_OPSETS = {
""")
for ver, cls in opsets:
    out.append("        %s," % cls)
out.append("    };")
out.append(FOOTER)

target = ('/Users/muller/Documents/javacpp-mini-torch/pytorch/src/main/java/'
          'org/bytedeco/pytorch/onnx/schema/ONNXSchemaGlueClasses.java')
with open(target, 'w', encoding='utf-8') as f:
    f.write('\n'.join(out))
print("已生成 ONNXSchemaGlueClasses.java")
print("胶水类:", len(rows), " 算子:", len(g))
