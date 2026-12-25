package samples;

import org.bytedeco.pytorch.data.json.JsonException;
import org.bytedeco.pytorch.data.json.JsonParser;
import org.bytedeco.pytorch.data.json.JsonValue;
import org.bytedeco.pytorch.data.safetensors.SafeTensorsCore;
import org.bytedeco.pytorch.data.safetensors.format.SafeTensorDType;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * safetensors 工业化验证：
 * <ol>
 *   <li>官方 Rust 实现的关键约束逐条验证</li>
 *   <li>JSON 解析器严格性（嵌套 / 转义 / Unicode / 代理对）</li>
 *   <li>dtype 覆盖度（对齐官方 21 种）</li>
 *   <li>异常文件必须被拒绝（防恶意文件）</li>
 *   <li>与 Python 官方 safetensors 双向互操作</li>
 * </ol>
 */
public class VerifySafeTensorsIndustrial {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail == null || detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("================================================================");
        System.out.println(" safetensors 工业化验证（对齐官方 Rust 实现）");
        System.out.println("================================================================");

        // ---- A. 官方约束 ----
        section("A. 官方 read_metadata / validate 约束");

        // A1. 头部太小
        try {
            SafeTensorsCore.readMetadata(new byte[4]);
            check("HeaderTooSmall 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("HeaderTooSmall 被拒绝", "HeaderTooSmall".equals(e.code()), e.code());
        }

        // A2. 头部长度为 0
        try {
            SafeTensorsCore.readMetadata(new byte[8]);
            check("InvalidHeaderLength(0) 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("InvalidHeaderLength(0) 被拒绝", "InvalidHeaderLength".equals(e.code()), e.code());
        }

        // A3. 头部长度超过上限（用超大声明值，不实际分配）
        byte[] hugeHeader = new byte[8];
        java.nio.ByteBuffer.wrap(hugeHeader).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                .putLong(SafeTensorsCore.MAX_HEADER_SIZE + 1);
        try {
            SafeTensorsCore.readMetadata(hugeHeader);
            check("HeaderTooLarge 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("HeaderTooLarge 被拒绝", "HeaderTooLarge".equals(e.code()), e.code());
        }

        // A4. 头部长度超出文件范围
        byte[] truncated = new byte[8];
        java.nio.ByteBuffer.wrap(truncated).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(1000);
        try {
            SafeTensorsCore.readMetadata(truncated);
            check("InvalidHeaderLength(越界) 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("InvalidHeaderLength(越界) 被拒绝", "InvalidHeaderLength".equals(e.code()), e.code());
        }

        // A5. 非法 UTF-8
        byte[] badUtf8 = new byte[8 + 3];
        java.nio.ByteBuffer.wrap(badUtf8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(3);
        badUtf8[8] = (byte) 0xC3;  // 非法 UTF-8 起始字节
        badUtf8[9] = (byte) 0x28;
        badUtf8[10] = (byte) 0xA0;
        try {
            SafeTensorsCore.readMetadata(badUtf8);
            check("InvalidHeader(非法 UTF-8) 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("InvalidHeader(非法 UTF-8) 被拒绝", "InvalidHeader".equals(e.code()), e.code());
        }

        // A6. 非法 JSON
        byte[] badJson = buildFile("这不是 JSON", new byte[0]);
        try {
            SafeTensorsCore.readMetadata(badJson);
            check("InvalidHeaderDeserialization 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("InvalidHeaderDeserialization 被拒绝",
                    "InvalidHeaderDeserialization".equals(e.code()), e.code());
        }

        // A7. 偏移不连续
        String badOffset = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
                + "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[32,48]}}";
        try {
            SafeTensorsCore.readMetadata(buildFile(badOffset, new byte[48]));
            check("InvalidOffset 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("InvalidOffset 被拒绝", "InvalidOffset".equals(e.code()), e.code());
        }

        // A8. 字节数与 shape 不匹配
        String badSize = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}";
        try {
            SafeTensorsCore.readMetadata(buildFile(badSize, new byte[8]));
            check("TensorInvalidInfo 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("TensorInvalidInfo 被拒绝", "TensorInvalidInfo".equals(e.code()), e.code());
        }

        // A9. 文件尾部有未覆盖字节
        String good = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
        try {
            SafeTensorsCore.readMetadata(buildFile(good, new byte[20]));  // 多 4 字节
            check("MetadataIncompleteBuffer 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("MetadataIncompleteBuffer 被拒绝",
                    "MetadataIncompleteBuffer".equals(e.code()), e.code());
        }

        // A10. 形状乘法溢出
        String overflow = "{\"a\":{\"dtype\":\"F64\",\"shape\":[9223372036854775807,9223372036854775807],"
                + "\"data_offsets\":[0,8]}}";
        try {
            SafeTensorsCore.readMetadata(buildFile(overflow, new byte[8]));
            check("ValidationOverflow 被拒绝", false, "未抛异常");
        } catch (SafeTensorsCore.SafeTensorException e) {
            check("ValidationOverflow 被拒绝", "ValidationOverflow".equals(e.code()), e.code());
        }

        // A11. 正常文件必须能解析
        try {
            SafeTensorsCore.Metadata md = SafeTensorsCore.readMetadata(buildFile(good, new byte[16]));
            check("正常文件解析成功", md.tensors().size() == 1
                    && md.tensors().get("a").dtype() == SafeTensorDType.F32
                    && md.tensors().get("a").byteLength() == 16,
                    md.tensors().get("a").toString());
        } catch (Exception e) {
            check("正常文件解析成功", false, e.toString());
        }

        // ---- B. JSON 解析器严格性 ----
        section("B. JSON 解析器严格性");

        JsonValue v = JsonParser.parse(
                "{\"a\":[1,2,3],\"b\":{\"c\":\"x\\\"y\"},\"d\":\"\\u4f60\\u597d\"}");
        check("嵌套对象解析",
                v.get("b").get("c").asString().equals("x\"y"),
                "b.c=" + v.get("b").get("c").asString());
        check("Unicode 转义解析",
                v.get("d").asString().equals("你好"),
                "d=" + v.get("d").asString());

        JsonValue v2 = JsonParser.parse("{\"e\":\"\\ud83d\\ude00\"}");
        check("UTF-16 代理对解析",
                v2.get("e").asString().equals("😀"),
                "e=" + v2.get("e").asString());

        // 嵌套数组（正则会失败）
        JsonValue v3 = JsonParser.parse("{\"m\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}");
        check("官方风格嵌套解析",
                v3.get("m").get("dtype").asString().equals("F32"),
                "");

        // 非法输入必须报错（通用 JSON 层）
        check("非法 JSON 报错", throwsJson("{\"a\":}"), "");
        check("尾随内容报错", throwsJson("{} extra"), "");
        check("未闭合报错", throwsJson("{\"a\":1"), "");

        // 非法转义 / 裸控制字符 —— 官方 serde_json 严格模式必须拒绝。
        // 由 safetensors 层的 strictScan 兜底（通用 JSON 库为宽容场景做了放宽）。
        check("非法转义被 safetensors 层拒绝",
                throwsSafeTensors("{\"a\":{\"dtype\":\"F3\\x2\",\"shape\":[1],\"data_offsets\":[0,4]}}"),
                "");
        check("裸控制字符被 safetensors 层拒绝",
                throwsSafeTensors("{\"a\":{\"dtype\":\"F3\\u00022\",\"shape\":[1],\"data_offsets\":[0,4]}}"),
                "");

        // ---- C. dtype 覆盖度 ----
        section("C. dtype 覆盖度（对齐官方 21 种）");
        String[] official = {"BOOL", "F4", "F6_E2M3", "F6_E3M2", "U8", "I8",
                "F8_E5M2", "F8_E4M3", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ",
                "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "C64", "F64", "I64", "U64"};
        int covered = 0;
        List<String> missing = new ArrayList<>();
        for (String name : official) {
            SafeTensorDType d = SafeTensorDType.fromJsonName(name);
            if (d != null && d.jsonName().equals(name)) covered++;
            else missing.add(name);
        }
        check("官方 dtype 全覆盖", covered == official.length,
                covered + "/" + official.length + (missing.isEmpty() ? "" : " 缺失=" + missing));

        check("枚举总数一致", SafeTensorDType.values().length == official.length,
                "本实现=" + SafeTensorDType.values().length + " 官方=" + official.length);

        // 位宽校验
        check("位宽正确（F32=32）", SafeTensorDType.F32.bits() == 32, "");
        check("位宽正确（F4=4）", SafeTensorDType.F4.bits() == 4, "");
        check("位宽正确（C64=32）", SafeTensorDType.C64.bits() == 32, "");
        check("位宽正确（F64=64）", SafeTensorDType.F64.bits() == 64, "");

        // 字节数计算 + 溢出
        check("字节数计算 F32[2,3]", SafeTensorDType.F32.byteSizeOf(new long[]{2, 3}) == 24, "");
        check("字节数计算 F16[10]", SafeTensorDType.F16.byteSizeOf(new long[]{10}) == 20, "");
        try {
            SafeTensorDType.F64.byteSizeOf(new long[]{Long.MAX_VALUE, Long.MAX_VALUE});
            check("字节数溢出被检测", false, "未抛异常");
        } catch (ArithmeticException e) {
            check("字节数溢出被检测", true, e.getMessage());
        }

        // ---- D. 头部构造 ----
        section("D. 头部 JSON 构造");
        List<String> names = new ArrayList<>(Arrays.asList("w1", "w2"));
        List<SafeTensorsCore.TensorInfo> infos = new ArrayList<>();
        infos.add(new SafeTensorsCore.TensorInfo("w1", SafeTensorDType.F32, new long[]{2, 3}, 0, 24));
        infos.add(new SafeTensorsCore.TensorInfo("w2", SafeTensorDType.I64, new long[]{5}, 24, 64));
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("format", "pt");
        meta.put("note", "含\"引号\"和\\反斜杠");
        String headerJson = SafeTensorsCore.buildHeaderJson(names, infos, meta);
        System.out.println("    头部: " + headerJson);
        check("头部含 __metadata__", headerJson.startsWith("{\"__metadata__\":"), "");
        check("头部转义引号", headerJson.contains("\\\"引号\\\""), "");
        check("头部转义反斜杠", headerJson.contains("\\\\反斜杠"), "");

        // 构造出来的头部必须能被自己解析
        try {
            SafeTensorsCore.Metadata md = SafeTensorsCore.readMetadata(
                    buildFile(headerJson, new byte[64]));
            check("自造头部可解析", md.tensors().size() == 2
                    && md.metadata().get("note") != null,
                    "张量数=" + md.tensors().size());
        } catch (Exception e) {
            check("自造头部可解析", false, e.toString());
        }

        // ---- E. Python 官方 safetensors 互操作 ----
        section("E. Python 官方 safetensors 互操作（双向）");
        String python = findPython();
        if (python == null) {
            System.out.println("  [跳过] 未找到 python");
        } else {
            File pyFile = File.createTempFile("py_written", ".safetensors");
            pyFile.deleteOnExit();
            ProcessBuilder pb = new ProcessBuilder(python, "-c",
                    "import sys\n"
                  + "try:\n"
                  + "    from safetensors.torch import save_file\n"
                  + "    import torch\n"
                  + "    save_file({'a': torch.arange(6, dtype=torch.float32).reshape(2,3),\n"
                  + "               'b': torch.tensor([1,2,3], dtype=torch.int64)}, sys.argv[1])\n"
                  + "    print('PY_SAVE_OK')\n"
                  + "except Exception as e:\n"
                  + "    print('PY_SAVE_FAIL', e)\n",
                    pyFile.getAbsolutePath());
            pb.redirectErrorStream(true);
            Process pr = pb.start();
            String out = readAll(pr);
            pr.waitFor();
            System.out.println("    " + out.trim());

            if (out.contains("PY_SAVE_OK")) {
                byte[] bytes = java.nio.file.Files.readAllBytes(pyFile.toPath());
                try {
                    SafeTensorsCore.Metadata md = SafeTensorsCore.readMetadata(bytes);
                    check("Java 可读 Python 官方 safetensors",
                            md.tensors().size() == 2
                                    && md.tensors().get("a").dtype() == SafeTensorDType.F32
                                    && Arrays.equals(md.tensors().get("a").shape(), new long[]{2, 3})
                                    && md.tensors().get("b").dtype() == SafeTensorDType.I64,
                            "a=" + md.tensors().get("a") + " b=" + md.tensors().get("b"));
                } catch (Exception e) {
                    check("Java 可读 Python 官方 safetensors", false, e.toString());
                }

                // Java 写 → Python 读
                File javaFile = File.createTempFile("java_written", ".safetensors");
                javaFile.deleteOnExit();
                writeJavaFile(javaFile);
                ProcessBuilder pb2 = new ProcessBuilder(python, "-c",
                        "import sys\n"
                      + "from safetensors.torch import load_file\n"
                      + "d = load_file(sys.argv[1])\n"
                      + "print('PY_READ_OK', sorted(d.keys()), d['x'].shape, d['x'].dtype,\n"
                      + "      float(d['x'].flatten()[0]))\n",
                        javaFile.getAbsolutePath());
                pb2.redirectErrorStream(true);
                Process pr2 = pb2.start();
                String out2 = readAll(pr2);
                pr2.waitFor();
                System.out.println("    " + out2.trim());
                check("Python 可读 Java 写的 safetensors", out2.contains("PY_READ_OK"), out2.trim());
            } else {
                System.out.println("  [跳过] Python 环境未安装 safetensors");
            }
        }

        // ---- 汇总 ----
        System.out.println();
        System.out.println("=== SUMMARY ===");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 工具
    // ==================================================================

    private static void section(String s) {
        System.out.println();
        System.out.println("--- " + s + " ---");
    }

    /** 构造一个完整的 safetensors 文件字节。 */
    private static byte[] buildFile(String headerJson, byte[] data) {
        byte[] hb = headerJson.getBytes(StandardCharsets.UTF_8);
        byte[] out = new byte[8 + hb.length + data.length];
        java.nio.ByteBuffer.wrap(out).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(hb.length);
        System.arraycopy(hb, 0, out, 8, hb.length);
        System.arraycopy(data, 0, out, 8 + hb.length, data.length);
        return out;
    }

    /** 写一个合法的 safetensors 文件（x: F32[4], y: I64[2]）。 */
    private static void writeJavaFile(File f) throws IOException {
        String header = "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
                + "\"y\":{\"dtype\":\"I64\",\"shape\":[2],\"data_offsets\":[16,32]}}";
        byte[] hb = header.getBytes(StandardCharsets.UTF_8);
        try (OutputStream out = new FileOutputStream(f)) {
            out.write(SafeTensorsCore.u64LE(hb.length));
            out.write(hb);
            // x = [1.0, 2.0, 3.0, 4.0]
            java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(16).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            buf.putFloat(1.0f).putFloat(2.0f).putFloat(3.0f).putFloat(4.0f);
            out.write(buf.array());
            // y = [100, 200]
            java.nio.ByteBuffer buf2 = java.nio.ByteBuffer.allocate(16).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            buf2.putLong(100L).putLong(200L);
            out.write(buf2.array());
        }
    }

    private static boolean throwsJson(String text) {
        try {
            JsonParser.parse(text);
            return false;
        } catch (JsonException e) {
            return true;
        }
    }

    /** safetensors 层是否拒绝了该头部（非法转义 / 裸控制字符）。 */
    private static boolean throwsSafeTensors(String headerJson) {
        try {
            SafeTensorsCore.readMetadata(buildFile(headerJson, new byte[4]));
            return false;
        } catch (SafeTensorsCore.SafeTensorException e) {
            return true;
        }
    }

    private static String readAll(Process pr) throws IOException {
        StringBuilder sb = new StringBuilder();
        try (java.io.BufferedReader br = new java.io.BufferedReader(
                new java.io.InputStreamReader(pr.getInputStream()))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line).append('\n');
        }
        return sb.toString();
    }

    private static String findPython() {
        for (String p : new String[]{"/Users/muller/miniconda3/bin/python3", "python3", "python"}) {
            try {
                Process pr = new ProcessBuilder(p, "--version").redirectErrorStream(true).start();
                pr.waitFor();
                if (pr.exitValue() == 0) return p;
            } catch (Exception ignored) { }
        }
        return null;
    }
}
