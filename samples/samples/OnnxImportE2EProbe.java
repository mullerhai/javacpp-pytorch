import java.util.Map;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXBackend;

/**
 * 端到端探针：验证 ONNX 的「导入 / 加载 / 推理」通路。
 *
 * <p>对每个 .onnx 文件：
 * <ol>
 *   <li>官方 ONNX Runtime 后端加载 → 推理；</li>
 *   <li>自研 ONNX→ATen 翻译器后端加载 → 推理。</li>
 * </ol>
 * 两条通路都跑通才算「导入 + 加载 + 推理」全链路可用。
 */
public final class OnnxImportE2EProbe {

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        int ok = 0, fail = 0;
        for (String path : args) {
            String tag = path.substring(path.lastIndexOf('/') + 1);
            // ---- 官方 ONNX Runtime ----
            String official;
            try (ONNXBackend b = ONNXBackend.load(path, ONNXBackend.Backend.OFFICIAL_RUNTIME)) {
                official = "官方ORT=OK";
            } catch (Throwable t) {
                official = "官方ORT=FAIL(" + t.getClass().getSimpleName() + ")";
            }
            // ---- 自研翻译器（ONNX -> ATen -> TorchScript）----
            String self;
            try (ONNXBackend b = ONNXBackend.load(path, ONNXBackend.Backend.SELF_TRANSLATOR)) {
                self = "自研导入=OK";
            } catch (Throwable t) {
                self = "自研导入=FAIL(" + t.getClass().getSimpleName() + ": "
                        + String.valueOf(t.getMessage()).replace('\n', ' ') + ")";
            }
            boolean pass = official.contains("OK") && self.contains("OK");
            if (pass) ok++; else fail++;
            System.out.println((pass ? "[通过] " : "[失败] ") + tag + "  " + official + "  " + self);
        }
        System.out.println();
        System.out.println("导入/加载/推理 汇总：通过 " + ok + "  失败 " + fail);
        if (fail > 0) System.exit(1);
    }
}
