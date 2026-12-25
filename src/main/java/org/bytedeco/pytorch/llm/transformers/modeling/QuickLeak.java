package org.bytedeco.pytorch.llm.transformers.modeling;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import java.nio.file.Path; import java.util.List;
public final class QuickLeak {
  public static void main(String[] a) throws Exception {
    Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
    Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
    var model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
    var tok = FastTokenizer.fromDirectory(dir);
    var proc = Qwen2_5_VLProcessor.qwen2_5_vl();
    var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 2048, 256);
    for (int c=0;c<4;c++) {
      StringBuilder chat=new StringBuilder("<|im_start|>user\n主题"+c+"<|im_end|>\n<|im_start|>assistant\n");
      for (int t=0;t<3;t++) {
        chat.append("<|im_start|>user\n问题"+t+"<|im_end|>\n<|im_start|>assistant\n");
        int[] ids = tok.encodeToIds(chat.toString(), false);
        long t0=System.currentTimeMillis();
        var s = engine.createSession(ids, List.of());
        long t1=System.currentTimeMillis();
        for (int k=0;k<12;k++) engine.decodeNext(s);
        long t2=System.currentTimeMillis();
        System.out.printf("conv%d turn%d: prompt=%d tok  create=%dms decode=%dms (%d tok) live=%d free=%d%n",
          c,t,ids.length,t1-t0,t2-t1,12,engine.kvCache().liveSequences(),engine.kvCache().freeBlocks());
        System.out.flush();
        chat.append("<|im_end|>\n");
      }
    }
    System.out.println("OK");
  }
}
