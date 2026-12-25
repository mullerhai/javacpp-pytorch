import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.global.torch;

import org.bytedeco.pytorch.jit.*;

/**
 * 探针：验证自研 ONNX→ATen 翻译器的真实入口（torch.load_onnx_module）。
 *
 * <p>{@code OnnxImporterBridge} 这个独立 Java 类没有对应的 native 实现，
 * 所以要直接调全局 {@code torch::onnx::load_onnx_module}。</p>
 */
public final class OnnxSelfImportProbe {

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        int ok = 0, fail = 0;
        for (String path : args) {
            String tag = path.substring(path.lastIndexOf('/') + 1);
            try {
                JitModule m = torch.load_onnx_module(path);
                StringBuilder sb = new StringBuilder();
                if (m == null || m.isNull()) {
                    System.out.println("[失败] " + tag + "  翻译器返回空模块");
                    fail++;
                    continue;
                }
                System.out.println("[通过] " + tag + "  自研翻译器加载成功  模块=" + m);
                ok++;
            } catch (Throwable t) {
                System.out.println("[失败] " + tag + "  " + t.getClass().getSimpleName() + ": "
                        + String.valueOf(t.getMessage()).replace('\n', ' '));
                fail++;
            }
        }
        System.out.println();
        System.out.println("自研 ONNX→ATen 导入：成功 " + ok + "  失败 " + fail);
    }
}
