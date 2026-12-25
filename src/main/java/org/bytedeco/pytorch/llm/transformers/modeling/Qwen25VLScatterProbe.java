package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Verify index_copy scatter semantics on MPS. */
public class Qwen25VLScatterProbe {
    public static void main(String[] args) throws Exception {
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        System.out.println("device=" + dev.type());

        // base = 8 rows x 4 cols, all zeros
        Tensor base = org.bytedeco.pytorch.llm.transformers.DeviceTensors.zerosOn(dev, 8, 4);
        // source = 2 rows of distinctive values
        Tensor src = T.to(org.bytedeco.pytorch.global.torch.tensor(
                new float[][]{{1, 2, 3, 4}, {5, 6, 7, 8}}), dev);
        Tensor idx = T.to(T.tensor(new long[]{2, 5}), dev);

        Tensor out = org.bytedeco.pytorch.global.torch.index_copy(base, 0, idx, src);
        System.out.println("out shape=" + java.util.Arrays.toString(out.shape())
                + " dev=" + out.device().type());
        float[] o = T.toFloatArray(out.cpu());
        for (int i = 0; i < 8; i++) {
            System.out.print("row" + i + "=[");
            for (int j = 0; j < 4; j++) System.out.print(o[i*4+j] + " ");
            System.out.println("]");
        }
    }
}
