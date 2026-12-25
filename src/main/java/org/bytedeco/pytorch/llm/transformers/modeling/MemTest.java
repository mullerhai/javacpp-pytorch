package org.bytedeco.pytorch.llm.transformers.modeling;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import java.nio.file.Path; import java.util.List;
public final class MemTest {
  public static void main(String[] a) throws Exception {
    Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
    Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
    var model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
    var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
    var proc = Qwen2_5_VLProcessor.qwen2_5_vl();
    int[] ids = tok.encodeToIds("<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n", false);
    var e = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
    var s = e.createSession(ids, List.of());
    for (int i=1;i<=120;i++) {
      e.decodeNext(s);
      if (i%10==0) {
        long rss = 0;
        try { Process p = new ProcessBuilder("ps","-o","rss=","-p",String.valueOf(ProcessHandle.current().pid())).start();
          java.io.BufferedReader br=new java.io.BufferedReader(new java.io.InputStreamReader(p.getInputStream()));
          rss=Long.parseLong(br.readLine().trim())/1024; } catch(Exception e2){}
        System.out.println("tok="+i+" rss="+rss+"MB heap="+(Runtime.getRuntime().totalMemory()-Runtime.getRuntime().freeMemory())/1048576+"MB");
        System.out.flush();
      }
    }
    System.out.println("DONE");
  }
}
