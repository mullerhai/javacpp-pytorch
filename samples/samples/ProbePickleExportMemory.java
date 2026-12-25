package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.loader.ModelLoader;

import java.io.File;
import java.util.Map;

/**
 * 定位 pickle 流式导出阶段的内存峰值。
 */
public class ProbePickleExportMemory {

    static long heapMb() {
        Runtime rt = Runtime.getRuntime();
        System.gc();
        return (rt.totalMemory() - rt.freeMemory()) / 1024 / 1024;
    }

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct";
        File out = new File(args.length > 1 ? args[1]
                : dir + "/export/pt/_probe_pickle.pt");

        System.out.println("=== 内存探针 ===");
        System.out.println("初始堆 = " + heapMb() + " MB");

        QwenTextExportSupport.Loaded l =
                QwenTextExportSupport.load(java.nio.file.Path.of(dir), "mps");
        System.out.println("加载后堆 = " + heapMb() + " MB");

        // 单独看 state_dict 的代价
        org.bytedeco.pytorch.StringTensorUMap sd = l.model.state_dict();
        System.out.println("state_dict 后堆 = " + heapMb() + " MB  条目数 = " + sd.size());

        int cnt = 0;
        for (org.bytedeco.pytorch.StringTensorUMap.Iterator it = sd.begin();
             !it.equals(sd.end()); it.increment()) {
            Tensor t = it.second();
            if (t == null) continue;
            cnt++;
            if (cnt <= 3 || cnt % 100 == 0) {
                System.out.println("  [" + cnt + "] " + it.first().getString()
                        + " numel=" + t.numel()
                        + " dtype=" + (t.scalar_type() == null ? "?" : t.scalar_type().intern().name())
                        + " 堆=" + heapMb() + " MB");
            }
        }
        System.out.println("遍历完 state_dict，堆 = " + heapMb() + " MB");

        // 逐个导出，观察峰值
        System.out.println("开始导出 …");
        ModelLoader.saveNativePtStreaming(l.model, out);
        System.out.println("导出完成，堆 = " + heapMb() + " MB  文件 = "
                + (out.length() / 1024 / 1024) + " MB");
    }
}
