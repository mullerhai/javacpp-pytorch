import org.bytedeco.onnx.FormalParameterVector;
import org.bytedeco.onnx.OpSchema;
import org.bytedeco.onnx.OpSchemaRegistry;
import org.bytedeco.onnx.OpSchemaVector;
import org.bytedeco.onnx.StringAttributeMap;

import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;

/**
 * 探针：把 javacpp onnx preset 的全量算子 schema 导出成 TSV，
 * 供 {@code ONNXAtenOpMap} 生成 / 校验使用。
 *
 * <p>输出列：domain / name / sinceVersion / minIn / maxIn / minOut / maxOut /
 * inputs / outputs / attributes</p>
 */
public class OnnxSchemaDumpProbe {

    public static void main(String[] args) throws Exception {
        for (int v = 1; v <= 27; v++) {
            try { Class.forName("org.bytedeco.onnx.OpSet_Onnx_ver" + v); } catch (Throwable t) { }
        }
        for (int v = 1; v <= 5; v++) {
            try { Class.forName("org.bytedeco.onnx.OpSet_OnnxML_ver" + v); } catch (Throwable t) { }
        }
        try { Class.forName("org.bytedeco.onnx.OpSet_OnnxTraining_ver1"); } catch (Throwable t) { }

        OpSchemaVector hist = OpSchemaRegistry.get_all_schemas_with_history();
        try (PrintWriter w = new PrintWriter(args.length > 0 ? args[0]
                : "/tmp/onnx_schemas.tsv", "UTF-8")) {
            w.println("domain\tname\tsince\tminIn\tmaxIn\tminOut\tmaxOut\tinputs\toutputs\tattrs");
            for (long i = 0; i < hist.size(); i++) {
                OpSchema s = hist.get(i);
                if (s == null || s.isNull()) continue;
                String dom = s.domain() == null || s.domain().isNull()
                        ? "" : s.domain().getString();
                if (dom.isEmpty()) dom = "ai.onnx";
                StringBuilder ins = new StringBuilder();
                FormalParameterVector fv = s.inputs();
                if (fv != null && !fv.isNull()) {
                    for (long j = 0; j < fv.size(); j++) {
                        if (j > 0) ins.append(',');
                        ins.append(fv.get(j).GetName().getString());
                    }
                }
                StringBuilder outs = new StringBuilder();
                FormalParameterVector fo = s.outputs();
                if (fo != null && !fo.isNull()) {
                    for (long j = 0; j < fo.size(); j++) {
                        if (j > 0) outs.append(',');
                        outs.append(fo.get(j).GetName().getString());
                    }
                }
                StringBuilder at = new StringBuilder();
                StringAttributeMap am = s.attributes();
                if (am != null && !am.isNull()) {
                    for (StringAttributeMap.Iterator it = am.begin();
                            it != null && !it.equals(am.end()); it = it.increment()) {
                        if (at.length() > 0) at.append(',');
                        at.append(it.second().name().getString());
                    }
                }
                w.println(dom + "\t" + s.Name().getString() + "\t" + s.SinceVersion()
                        + "\t" + s.min_input() + "\t" + s.max_input()
                        + "\t" + s.min_output() + "\t" + s.max_output()
                        + "\t" + ins + "\t" + outs + "\t" + at);
            }
        }
        System.out.println("[导出] 完成 -> " + (args.length > 0 ? args[0] : "/tmp/onnx_schemas.tsv"));
    }
}
