/*
 * Ported from torch-rechub-scala: torchrec/basic/layers/InnerProductNetwork.scala
 *
 * Inner Product Network — pairwise inner products of field embeddings.
 * Reference: "Product-based Neural Networks for User Response Prediction" (SJTU, 2016)
 *
 * Input:  (batch, num_fields, embed_dim)
 * Output: (batch, num_pairs)
 */
package org.bytedeco.pytorch.recommend.basic.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import java.util.ArrayList;
import java.util.List;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class InnerProductNetwork extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final String device;

    public InnerProductNetwork() {
        this(DeviceSupport.backend());
    }

    public InnerProductNetwork(String device) {
        super("InnerProductNetwork");
        this.device = device;
    
        ConstructorArgs.record(this, "device", device);
}

    @Override
    public Tensor forward(Tensor embeddings) {
        // embeddings: (batch, num_fields, embed_dim)
        long numFields = embeddings.size(1);
        List<Tensor> outputs = new ArrayList<>();

        for (long i = 0; i < numFields; i++) {
            for (long j = i + 1; j < numFields; j++) {
                Tensor vi = embeddings.narrow(1, i, 1).squeeze(1);  // (batch, embed_dim)
                Tensor vj = embeddings.narrow(1, j, 1).squeeze(1);  // (batch, embed_dim)
                Tensor ip = vi.mul(vj).sum(1).unsqueeze(1);  // (batch, 1)
                outputs.add(ip);
            }
        }

        if (outputs.isEmpty()) {
            TensorOptions opts = new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));
            return torch.zeros(new long[]{embeddings.size(0), 1}, opts)
                    .to(embeddings.device(), ScalarType.Float);
        } else if (outputs.size() == 1) {
            return outputs.get(0);
        } else {
            //
            // 用 torch.cat 拼接，**不要**用「torch.zeros + narrow().copy_()」。
            //
            // 原因：tracer（导出 ONNX / TorchScript 时）会把 torch.zeros 的
            // 结果当成**常量**节点，随后的 in-place copy_ 改的是那个常量，
            // 拼接这一步在导出的图里就丢了，导致数值与 eager 前向不一致。
            // torch.cat 是纯函数式操作，tracer 会正确记录成 Concat 节点。
            TensorVector vec = new TensorVector();
            for (Tensor o : outputs) vec.push_back(o);
            return torch.cat(vec, 1L);
        }
    }
}
