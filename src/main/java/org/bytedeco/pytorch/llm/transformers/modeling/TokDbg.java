package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;

import java.nio.file.Path;
import java.util.List;

/** Dumps the raw tokens the engine produces, to debug the EOS handling. */
public final class TokDbg {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        System.out.println("eosId=" + tok.eosId() + " eosToken='" + tok.eosToken() + "'");
        for (int id : new int[]{151643, 151644, 151645}) {
            System.out.println("  id " + id + " -> '" + tok.decode(new int[]{id}) + "'");
        }
        System.out.println("encode test:");
        int[] enc = tok.encodeToIds("<|im_start|>user\nhi<|im_end|>", false);
        StringBuilder sb = new StringBuilder();
        for (int id : enc) sb.append(id).append("('").append(tok.decode(new int[]{id})).append("') ");
        System.out.println("  " + sb);

        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        var model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var proc = Qwen2_5_VLProcessor.qwen2_5_vl();
        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 2048, 256);

        String[] prompts = {
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                        + "<|im_start|>user\n简单介绍一下这个主题。<|im_end|>\n<|im_start|>assistant\n",
                "user\n中国的首都是哪里？\nassistant\n",
        };
        for (String chat : prompts) {
            int[] ids = tok.encodeToIds(chat, false);
            System.out.println("\n=== prompt ids=" + ids.length + " ===");
            var s = engine.createSession(ids, List.of());
            StringBuilder out = new StringBuilder();
            for (int i = 0; i < 14; i++) {
                int t = engine.decodeNext(s);
                out.append(t).append("('").append(tok.decode(new int[]{t})).append("') ");
                if (Qwen25VLCachedEngine.isEos(t)) { out.append("<EOS>"); break; }
            }
            System.out.println(out);
        }
        engine.close();
    }
}
