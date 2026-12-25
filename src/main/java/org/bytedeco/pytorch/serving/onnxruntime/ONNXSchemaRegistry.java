package org.bytedeco.pytorch.serving.onnxruntime;
import org.bytedeco.pytorch.jit.*;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.OpSchema;
import org.bytedeco.onnx.OpSchemaVector;
import org.bytedeco.onnx.OpSchemaRegistry;

/**
 * 原生 ONNX 全套算子 Schema 注册表（<b>门面</b>）。
 *
 * <h2>已迁移</h2>
 *
 * <p>本类的实现已迁移到
 * {@link org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry} ——
 * 那是 Java 侧 ONNX 导入 / 导出 / 加载 / 推理四条通路<b>唯一</b>的算子
 * schema 来源，直接绑定 javacpp {@code org.bytedeco:onnx} 的官方
 * {@code OpSchemaRegistry}。</p>
 *
 * <p>本类保留下来是为了<b>兼容已有的调用方</b>，内部全部委托给新注册表，
 * 保证两边看到的是同一份 schema，不会打架。</p>
 *
 * @see org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry
 * @see ONNXSession
 */
public final class ONNXSchemaRegistry {

    /** 单个算子的 schema 描述（从原生 OpSchema 拷贝出来的不可变快照）。 */
    public static final class ONNXOperatorSchema {
        private final String name;
        private final String domain;
        private final int sinceVersion;
        private final List<String> inputs;
        private final List<String> outputs;

        ONNXOperatorSchema(String name, String domain, int sinceVersion,
                           List<String> inputs, List<String> outputs) {
            this.name = name;
            this.domain = domain;
            this.sinceVersion = sinceVersion;
            this.inputs = Collections.unmodifiableList(inputs);
            this.outputs = Collections.unmodifiableList(outputs);
        }

        public String getName() { return name; }

        public String getDomain() { return domain; }

        public int getSinceVersion() { return sinceVersion; }

        public List<String> getInputs() { return inputs; }

        public List<String> getOutputs() { return outputs; }

        @Override
        public String toString() {
            return name + "(域=" + domain + ", since=" + sinceVersion
                    + ", 输入=" + inputs + ", 输出=" + outputs + ")";
        }
    }

    private static volatile ONNXSchemaRegistry instance;

    /** 底层的新注册表（Java 侧 ONNX schema 映射层）。 */
    private final org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry delegate;

    private ONNXSchemaRegistry() {
        this.delegate = org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry.getInstance();
    }

    /** 获取全局单例（首次调用会加载原生 schema）。 */
    public static ONNXSchemaRegistry getInstance() {
        if (instance == null) {
            synchronized (ONNXSchemaRegistry.class) {
                if (instance == null) {
                    instance = new ONNXSchemaRegistry();
                }
            }
        }
        return instance;
    }

    /** 底层的新注册表（推荐新代码直接用它）。 */
    public org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry getDelegate() {
        return delegate;
    }

    // -----------------------------------------------------------------
    // 查询接口
    // -----------------------------------------------------------------

    /** 指定域下的全部算子（按注册顺序）。 */
    public List<ONNXOperatorSchema> listOperators(String domain) {
        List<ONNXOperatorSchema> out = new ArrayList<>();
        for (org.bytedeco.pytorch.onnx.schema.ONNXOpSchema s
                : delegate.listOperators(domain)) {
            out.add(convert(s));
        }
        return out;
    }

    /** 全部域的算子。 */
    public List<ONNXOperatorSchema> listAllOperators() {
        List<ONNXOperatorSchema> out = new ArrayList<>();
        for (org.bytedeco.pytorch.onnx.schema.ONNXOpSchema s
                : delegate.listAllOperators()) {
            out.add(convert(s));
        }
        return out;
    }

    /** 查找某个算子（任意域，同名取标准域优先）。 */
    public ONNXOperatorSchema findOperator(String name) {
        org.bytedeco.pytorch.onnx.schema.ONNXOpSchema s = delegate.find(name);
        return s == null ? null : convert(s);
    }

    /** 某个算子的全部历史版本（按 since 升序）。 */
    public List<ONNXOperatorSchema> listVersions(String name) {
        List<ONNXOperatorSchema> out = new ArrayList<>();
        for (org.bytedeco.pytorch.onnx.schema.ONNXOpSchema s
                : delegate.listVersions(name, org.bytedeco.pytorch.onnx.schema
                        .ONNXSchemaRegistry.DOMAIN_ONNX)) {
            out.add(convert(s));
        }
        return out;
    }

    /** 判断某个算子在指定 opset 下是否存在（原生 schema 判定）。 */
    public boolean supports(String opType, int opset, String domain) {
        return delegate.supports(opType, opset, domain);
    }

    /** 原生 schema 已加载的版本号（-1 表示未加载）。 */
    public static int getLoadedSchemaVersion() {
        return org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry
                .getLoadedSchemaVersion();
    }

    /** 覆盖度摘要（中文日志）。 */
    public String summary() {
        return delegate.summary();
    }

    private static ONNXOperatorSchema convert(
            org.bytedeco.pytorch.onnx.schema.ONNXOpSchema s) {
        return new ONNXOperatorSchema(s.getName(), s.getDomain(),
                s.getSinceVersion(), s.getInputs(), s.getOutputs());
    }
}
