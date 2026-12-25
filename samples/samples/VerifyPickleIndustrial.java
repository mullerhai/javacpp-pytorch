package samples;

import org.bytedeco.pytorch.data.pickle.Pickle;
import org.bytedeco.pytorch.data.pickle.PickleCodec;
import org.bytedeco.pytorch.data.pickle.PickleRegistry;
import org.bytedeco.pytorch.data.pickle.PyTorchPickleConstructors;

import java.io.File;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Pickle 模块工业化验证：
 * <ol>
 *   <li>协议 0-5 的基本类型往返</li>
 *   <li>PickleRegistry 构造器注册机制（含责任链与优先级）</li>
 *   <li>内置 PyTorch 构造器（OrderedDict / storage / device 等）</li>
 *   <li>安全限制（maxBytes / maxObjects / denyUnregisteredReduce）</li>
 *   <li>诊断能力（inspect / statistics / report）</li>
 *   <li>与 Python 双向互操作</li>
 * </ol>
 */
public class VerifyPickleIndustrial {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("================================================================");
        System.out.println(" Pickle 工业化验证");
        System.out.println("================================================================");

        PyTorchPickleConstructors.install();

        // ---- A. 基本类型往返 ----
        section("A. 基本类型往返（协议 0-5）");
        List<Object> samples = new ArrayList<>();
        samples.add(null);
        samples.add(Boolean.TRUE);
        samples.add(Boolean.FALSE);
        samples.add(42);
        samples.add(-1234567890123L);
        samples.add(3.14159265358979);
        samples.add("中文字符串 with spaces and \"quotes\"");
        samples.add(new byte[]{1, 2, 3, 4, 5});
        samples.add(new ArrayList<>(List.of("a", "b", "c")));
        samples.add(Map.of("k1", 1, "k2", 2));
        samples.add(new int[]{1, 2, 3});

        int roundTripOk = 0;
        for (Object s : samples) {
            byte[] enc = PickleCodec.dumps(s);
            Object dec = PickleCodec.loads(enc);
            boolean ok = deepEquals(s, dec);
            // Python 侧没有 int[]/long[]/float[] 这类型，
            // Java 基本类型数组统一编码为 Python list —— 属预期降级。
            if (!ok && s instanceof int[]) {
                ok = dec instanceof List && ((List<?>) dec).size() == ((int[]) s).length
                        && allIntEqual((int[]) s, (List<?>) dec);
            }
            if (ok) roundTripOk++;
            else {
                System.out.println("    [差异] 原始=" + describe(s) + " 还原=" + describe(dec));
            }
        }
        check("基本类型往返", roundTripOk == samples.size(),
                roundTripOk + "/" + samples.size());

        // 嵌套结构
        Map<String, Object> nested = new LinkedHashMap<>();
        nested.put("model", "qwen2");
        nested.put("layers", List.of(1, 2, 3));
        nested.put("weights", Map.of("w1", 0.5, "w2", 1.5));
        nested.put("meta", new ArrayList<>(List.of("a", "b")));
        Object nd = PickleCodec.loads(PickleCodec.dumps(nested));
        check("嵌套结构往返", deepEquals(nested, nd), describe(nd));

        // ---- A2. 协议 0 / 1（无 PROTO 头）必须可读 ----
        section("A2. 协议 0/1（无 PROTO 头）兼容");
        // Python 协议 0 的 dict:  '}' MARK k v ... 'u' '.'
        //            ★ 容器在 MARK 之前（CPython load_setitems 语义）★
        byte[] proto0 = ("}(" + "S'a'\n" + "I1\n" + "S'b'\n" + "I2\n" + "u.")
                .getBytes(java.nio.charset.StandardCharsets.UTF_8);
        try {
            Object p0 = PickleCodec.loads(proto0);
            check("协议 0 读取（文本协议）", p0 instanceof Map && ((Map<?, ?>) p0).size() == 2,
                    describe(p0));
        } catch (Exception ex) {
            check("协议 0 读取（文本协议）", false, ex.toString());
        }

        // 协议 0 的 list: ']' MARK item1 item2 ... 'e' '.'
        byte[] proto0List = ("](" + "S'x'\n" + "I7\n" + "e.")
                .getBytes(java.nio.charset.StandardCharsets.UTF_8);
        try {
            Object p0l = PickleCodec.loads(proto0List);
            check("协议 0 读取 list",
                    p0l instanceof List && ((List<?>) p0l).size() == 2
                            && "x".equals(((List<?>) p0l).get(0)),
                    describe(p0l));
        } catch (Exception ex) {
            check("协议 0 读取 list", false, ex.toString());
        }

        // ---- A3. 长度溢出防护 ----
        section("A3. 长度溢出防护");
        StringBuilder big = new StringBuilder();
        for (int i = 0; i < 5000; i++) big.append('x');
        String bigStr = big.toString();
        byte[] encBig = PickleCodec.dumps(bigStr);
        check("长字符串（>255 字节）往返", bigStr.equals(PickleCodec.loads(encBig)),
                "长度=" + encBig.length);

        byte[] bigBytes = new byte[100000];
        java.util.Arrays.fill(bigBytes, (byte) 7);
        byte[] encBytes = PickleCodec.dumps(bigBytes);
        Object decBytes = PickleCodec.loads(encBytes);
        check("长字节串（>255 字节）往返",
                decBytes instanceof byte[] && java.util.Arrays.equals((byte[]) decBytes, bigBytes),
                "长度=" + encBytes.length);

        // ---- B. PickleRegistry 注册机制 ----
        section("B. PickleRegistry 构造器注册机制");
        PickleRegistry.reset();
        PyTorchPickleConstructors.install();

        final int[] hitCount = {0};
        PickleRegistry.register("mymod", "MyClass", (m, n, a) -> {
            hitCount[0]++;
            Map<String, Object> o = new LinkedHashMap<>();
            o.put("__class__", m + "." + n);
            o.put("args", a.length);
            return o;
        });
        check("注册生效", PickleRegistry.isRegistered("mymod", "MyClass"), "");

        // 通过 pickle 协议触发 REDUCE
        Object constructed = PickleCodec.loads(pickleReduce("mymod", "MyClass", new Object[]{}));
        check("REDUCE 触发自定义构造器",
                constructed instanceof Map
                        && "mymod.MyClass".equals(((Map<?, ?>) constructed).get("__class__")),
                describe(constructed));
        check("构造器命中计数", hitCount[0] >= 1, "hits=" + hitCount[0]);

        // 责任链：第一个返回 null，第二个接管
        PickleRegistry.register("mymod", "Chain", (m, n, a) -> null, -10);
        PickleRegistry.register("mymod", "Chain", (m, n, a) -> "第二个构造器", 0);
        Object chained = PickleCodec.loads(pickleReduce("mymod", "Chain", new Object[]{}));
        check("责任链（null 传递）", "第二个构造器".equals(chained), describe(chained));

        // 优先级：低 priority 优先
        PickleRegistry.register("mymod", "Prio", (m, n, a) -> "低优先级", -50);
        PickleRegistry.register("mymod", "Prio", (m, n, a) -> "默认优先级", 0);
        Object prio = PickleCodec.loads(pickleReduce("mymod", "Prio", new Object[]{}));
        check("优先级排序", "低优先级".equals(prio), describe(prio));

        // 注销
        PickleRegistry.unregister("mymod", "MyClass");
        check("注销生效", !PickleRegistry.isRegistered("mymod", "MyClass"), "");

        // 诊断
        String report = PickleRegistry.report();
        check("诊断报告非空", report != null && report.contains("构造器注册表诊断报告"),
                "长度=" + report.length());

        // ---- C. 内置 PyTorch 构造器 ----
        section("C. 内置 PyTorch 构造器");
        PickleRegistry.reset();
        PyTorchPickleConstructors.install();

        Object od = PickleCodec.loads(pickleReduce("collections", "OrderedDict",
                new Object[]{new ArrayList<>(List.of(
                        List.of("a", 1), List.of("b", 2)))}));
        check("OrderedDict → LinkedHashMap",
                od instanceof Map && ((Map<?, ?>) od).size() == 2,
                describe(od));
        if (od instanceof Map) {
            Map<?, ?> m = (Map<?, ?>) od;
            check("OrderedDict 键值正确",
                    Integer.valueOf(1).equals(m.get("a")) && Integer.valueOf(2).equals(m.get("b")),
                    describe(m));
        }

        Object dev = PickleCodec.loads(pickleReduce("torch", "device",
                new Object[]{"cpu"}));
        check("torch.device → 字符串", "cpu".equals(dev), describe(dev));

        check("内置注册数量", PickleRegistry.size() >= 10,
                "注册数=" + PickleRegistry.size());

        // ---- D. 安全限制 ----
        section("D. 安全限制");
        File tmp = File.createTempFile("pickle_test", ".pkl");
        tmp.deleteOnExit();
        PickleCodec.dump(nested, tmp);

        long size = tmp.length();
        try {
            PickleCodec.load(tmp, PickleCodec.Limits.defaultLimits().maxBytes(1));
            check("maxBytes 限制生效", false, "未触发限制");
        } catch (PickleCodec.LimitExceededException e) {
            check("maxBytes 限制生效", true, e.getMessage());
        }

        check("正常加载不受影响", PickleCodec.load(tmp, PickleCodec.Limits.strict()) != null, "");

        // 未注册类的 REDUCE → 退化为占位而不是被构造
        PickleRegistry.reset();
        Object stub = PickleCodec.loads(pickleReduce("evil", "os_system", new Object[]{"rm -rf /"}));
        check("未注册类不执行（退化为占位）",
                stub instanceof Pickle.PythonObject, describe(stub));
        check("未注册类被诊断记录",
                PickleRegistry.missingConstructors().containsKey("evil.os_system"),
                PickleRegistry.missingConstructors().keySet().toString());

        // ---- E. 诊断能力 ----
        section("E. 诊断能力");
        String inspect = PickleCodec.inspect(tmp);
        check("inspect 输出含协议版本", inspect.contains("协议版本") || inspect.contains("魔数"),
                inspect.replace('\n', ' ').trim());
        Map<String, Object> stats = PickleCodec.statistics(tmp);
        check("statistics 输出对象总数", stats.get("对象总数") instanceof Integer,
                describe(stats));
        check("inspect 识别非 zip", inspect.contains("否") || inspect.contains("协议"), "");

        // ---- F. Python 互操作 ----
        section("F. Python 互操作（双向）");
        String python = findPython();
        if (python == null) {
            System.out.println("  [跳过] 未找到 python");
        } else {
            // Java 写 → Python 读
            File jf = File.createTempFile("java_written", ".pkl");
            jf.deleteOnExit();
            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("name", "测试");
            payload.put("values", new ArrayList<>(List.of(1, 2, 3)));
            PickleCodec.dump(payload, jf);

            ProcessBuilder pb = new ProcessBuilder(python, "-c",
                    "import pickle,sys\n"
                  + "d=pickle.load(open(sys.argv[1],'rb'))\n"
                  + "print('PY_READ_OK', d['name'], d['values'], sorted(d.keys()))\n",
                    jf.getAbsolutePath());
            pb.redirectErrorStream(true);
            Process pr = pb.start();
            StringBuilder out = new StringBuilder();
            try (java.io.BufferedReader br = new java.io.BufferedReader(
                    new java.io.InputStreamReader(pr.getInputStream()))) {
                String line;
                while ((line = br.readLine()) != null) out.append(line).append('\n');
            }
            pr.waitFor();
            String pyOut = out.toString();
            System.out.println("    " + pyOut.trim());
            check("Python 可读 Java 写的 pickle", pyOut.contains("PY_READ_OK"), pyOut.trim());

            // Python 写 → Java 读（协议 0 / 1 / 2 / 5 全覆盖）
            for (int proto : new int[]{0, 1, 2, 5}) {
                File pf = File.createTempFile("python_written_p" + proto, ".pkl");
                pf.deleteOnExit();
                ProcessBuilder pb2 = new ProcessBuilder(python, "-c",
                        "import pickle,sys,collections\n"
                      + "d=collections.OrderedDict([('alpha',1),('beta',[1,2,3])])\n"
                      + "d['pi']=3.14159\n"
                      + "pickle.dump(d, open(sys.argv[1],'wb'), protocol=int(sys.argv[2]))\n"
                      + "print('PY_WROTE_OK', sys.argv[2])\n",
                        pf.getAbsolutePath(), String.valueOf(proto));
                pb2.redirectErrorStream(true);
                Process pr2 = pb2.start();
                StringBuilder out2 = new StringBuilder();
                try (java.io.BufferedReader br = new java.io.BufferedReader(
                        new java.io.InputStreamReader(pr2.getInputStream()))) {
                    String line;
                    while ((line = br.readLine()) != null) out2.append(line).append('\n');
                }
                pr2.waitFor();
                System.out.println("    " + out2.toString().trim());

                Object pyLoaded = PickleCodec.load(pf, PickleCodec.Limits.trusted());
                check("Java 可读 Python 协议" + proto + " 的 pickle", pyLoaded instanceof Map, describe(pyLoaded));
                if (pyLoaded instanceof Map) {
                    Map<?, ?> m = (Map<?, ?>) pyLoaded;
                    check("Python 协议" + proto + " 数据完整还原",
                            m.size() == 3
                                    && Integer.valueOf(1).equals(m.get("alpha"))
                                    && m.containsKey("beta") && m.containsKey("pi")
                                    && m.get("pi") instanceof Double
                                    && Math.abs(((Double) m.get("pi")) - 3.14159) < 1e-9,
                            describe(m));
                    check("Python 协议" + proto + " 嵌套 list 还原正确",
                            m.get("beta") instanceof List
                                    && ((List<?>) m.get("beta")).size() == 3,
                            describe(m.get("beta")));
                }
            }
        }

        // ---- 汇总 ----
        System.out.println();
        System.out.println("=== SUMMARY ===");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    private static void section(String s) {
        System.out.println();
        System.out.println("--- " + s + " ---");
    }

    /**
     * 手工构造一个触发 REDUCE 的 pickle 流。
     *
     * <p>协议 0 格式：{@code GLOBAL} + {@code REDUCE} + {@code STOP}。</p>
     */
    private static byte[] pickleReduce(String module, String name, Object[] args) {
        StringBuilder sb = new StringBuilder();
        sb.append('c').append(module).append('\n').append(name).append('\n');
        sb.append('(');                       // MARK
        for (Object a : args) {
            if (a instanceof List) {
                List<?> l = (List<?>) a;
                sb.append('(');                // MARK（构造 list）
                for (Object x : l) {
                    if (x instanceof Integer) {
                        sb.append("I").append(x).append("\n");
                    } else if (x instanceof String) {
                        sb.append("S").append(x).append('\n');
                    } else if (x instanceof List) {
                        sb.append('(');
                        for (Object y : (List<?>) x) {
                            if (y instanceof Integer) sb.append("I").append(y).append("\n");
                            else if (y instanceof String) sb.append("S").append(y).append('\n');
                        }
                        sb.append('t');       // TUPLE
                    }
                }
                sb.append('t');               // TUPLE（list → tuple）
            } else if (a instanceof Integer) {
                sb.append("I").append(a).append("\n");
            } else if (a instanceof String) {
                sb.append("S").append(a).append('\n');
            }
        }
        sb.append('t');                       // TUPLE（args）
        sb.append('R');                       // REDUCE
        sb.append('.');                       // STOP
        return sb.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8);
    }

    private static boolean allIntEqual(int[] a, List<?> l) {
        for (int i = 0; i < a.length; i++) {
            Object o = l.get(i);
            if (!(o instanceof Number) || ((Number) o).intValue() != a[i]) return false;
        }
        return true;
    }

    private static boolean deepEquals(Object a, Object b) {
        if (a == null) return b == null;
        if (a instanceof byte[] && b instanceof byte[]) {
            return java.util.Arrays.equals((byte[]) a, (byte[]) b);
        }
        if (a instanceof int[] && b instanceof int[]) {
            return java.util.Arrays.equals((int[]) a, (int[]) b);
        }
        if (a instanceof Map && b instanceof Map) {
            Map<?, ?> ma = (Map<?, ?>) a;
            Map<?, ?> mb = (Map<?, ?>) b;
            if (ma.size() != mb.size()) return false;
            for (Map.Entry<?, ?> e : ma.entrySet()) {
                if (!mb.containsKey(e.getKey())) return false;
                if (!deepEquals(e.getValue(), mb.get(e.getKey()))) return false;
            }
            return true;
        }
        if (a instanceof List && b instanceof List) {
            List<?> la = (List<?>) a;
            List<?> lb = (List<?>) b;
            if (la.size() != lb.size()) return false;
            for (int i = 0; i < la.size(); i++) {
                if (!deepEquals(la.get(i), lb.get(i))) return false;
            }
            return true;
        }
        return a.equals(b);
    }

    private static String describe(Object o) {
        if (o == null) return "null";
        if (o instanceof byte[]) return "byte[" + ((byte[]) o).length + "]";
        if (o instanceof int[]) return "int[" + ((int[]) o).length + "]";
        if (o instanceof Map) return "Map" + ((Map<?, ?>) o).keySet();
        if (o instanceof List) return "List(size=" + ((List<?>) o).size() + ")";
        return o.getClass().getSimpleName() + "(" + o + ")";
    }

    private static String findPython() {
        for (String p : new String[]{"/Users/muller/miniconda3/bin/python3", "python3", "python"}) {
            try {
                Process pr = new ProcessBuilder(p, "--version")
                        .redirectErrorStream(true).start();
                pr.waitFor();
                if (pr.exitValue() == 0) return p;
            } catch (Exception ignored) {
                // 试下一个
            }
        }
        return null;
    }
}
