package org.bytedeco.pytorch.llm.transformers.modeling;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import java.nio.file.Path; import java.util.List;
public final class StageProfile {
  public static void main(String[] a) throws Exception {
    Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
    Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
    var model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
    var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
    var proc = Qwen2_5_VLProcessor.qwen2_5_vl();
    int[] ids = tok.encodeToIds("<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n", false);
    var e = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
    var s = e.createSession(ids, List.of());
    // 预热
    for (int i=0;i<5;i++) e.decodeNext(s);
    // ---- 分层计时：只跑 1 层、4 层、12 层、36 层 ----
    for (int nl : new int[]{1, 4, 12, 36}) {
      var e2 = new Qwen25VLCachedEngine(model, proc, dev, nl, 16, 128, 16, 8192, 128);
      var s2 = e2.createSession(ids, List.of());
      for (int i=0;i<5;i++) e2.decodeNext(s2);
      long ta=System.nanoTime();
      for (int i=0;i<20;i++) e2.decodeNext(s2);
      long tb=System.nanoTime();
      System.out.printf("layers=%2d : %.2f ms/token%n", nl, (tb-ta)/1e6/20);
      e2.close();
    }
    // 强制同步，测量真实 GPU 时间
    long t0=System.nanoTime();
    for (int i=0;i<40;i++) e.decodeNext(s);
    long t1=System.nanoTime();
    System.out.printf("40 tokens (no sync): %.1f ms  => %.2f ms/token%n",(t1-t0)/1e6,(t1-t0)/1e6/40);
    // 显式同步
    org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
    long t2=System.nanoTime();
    System.out.printf("sync after: %.1f ms pending%n",(t2-t1)/1e6);
    // 纯 gather 成本
    long t3=System.nanoTime();
    for (int i=0;i<40;i++) for (int l=0;l<36;l++) e.kvCache().gather(s.seqId(), l);
    long t4=System.nanoTime();
    System.out.printf("40x36 gathers: %.1f ms => %.3f ms/gather%n",(t4-t3)/1e6,(t4-t3)/1e6/1440);
    org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
    System.out.println("DONE");
  }
}
