/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/LNN.scala
 *
 * Logarithmic Neural Network (LNN) for recommendation.
 * y = exp(W * log(|x| + eps) + b) - 1  (via log1p / expm1)
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class LNN extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int numFields;
    private final int embedDim;
    private final int lnnDim;
    private final long lnnOutputDim;
    private final Tensor lnnWeight;
    private final Tensor lnnBias;

    public LNN(int numFields, int embedDim) {
        this(numFields, embedDim, 8, new long[]{256L, 128L}, 0.2f, DeviceSupport.backend());
    }

    public LNN(int numFields, int embedDim, int lnnDim, long[] mlpDims,
               float dropout, String device) {
        super("LNN");
        // mlpDims/dropout kept for API parity with Scala ctor (unused in LNN forward alone).
        if (numFields < 2) {
            throw new IllegalArgumentException("numFields must be >= 2, got " + numFields);
        }
        if (embedDim <= 0) {
            throw new IllegalArgumentException("embedDim must be positive, got " + embedDim);
        }
        if (lnnDim < 1) {
            throw new IllegalArgumentException("lnnDim must be >= 1, got " + lnnDim);
        }
        this.numFields = numFields;
        this.embedDim = embedDim;
        this.lnnDim = lnnDim;
        this.lnnOutputDim = (long) lnnDim * embedDim;

        // LNN weight: (lnn_dim, num_fields)
        //
        // 注意：**不能**用 `new Tensor()` + `copy_(w)` 的写法。
        // `new Tensor()` 创建的是**没有任何 storage 的空张量**，
        // `copy_` 会报
        //   "Expected a proper Tensor but got None (or an undefined Tensor in C++)
        //    for argument #0 'self'"
        // （autograd 的 copy_ 要求 self 已经是合法的 Tensor）。
        // 正确做法是直接把算好的张量注册成参数。
        Tensor w = torch.randn(new long[]{lnnDim, numFields})
                .mul(new Scalar((float) Math.sqrt(2.0 / numFields)));
        register_parameter("lnn_weight", w);
        this.lnnWeight = w;

        // LNN bias: (lnn_dim, embed_dim)
        TensorOptions opts = new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));
        Tensor b = torch.zeros(new long[]{lnnDim, embedDim}, opts);
        register_parameter("lnn_bias", b);
        this.lnnBias = b;

        if (device != null && !"cpu".equals(device)) {
            Device dev = new Device(device);
            // ★ 用 Module.to(dev) 把注册参数（含子模块）一次性搬到目标设备 ★
            // 注意：Tensor.to() 是 out-of-place 的，
            // `lnnWeight.to(dev, ...)` 会丢弃返回值 → 参数仍留在 CPU。
            to(dev, false);
        }
    
        ConstructorArgs.record(this, "numFields", numFields, "embedDim", embedDim, "lnnDim", lnnDim, "mlpDims", mlpDims, "dropout", dropout, "device", device);
}

    @Override
    public Tensor forward(Tensor x) {
        // x: (batch, num_fields, embed_dim) = (B, F, E)
        int batchSize = (int) x.size(0);

        Tensor absX = x.abs();
        Tensor logX = torch.log1p(absX);

        Tensor w = lnnWeight.to(x.device(), ScalarType.Float);
        // logX: (B, F, E) → (B, E, F)
        Tensor logXT = logX.transpose(1, 2);
        Tensor wT = w.t(); // (F, L)
        // preAct: (B, E, L)
        //
        // ★ 必须用 matmul，不能用 bmm ★
        // bmm 要求**两侧都是 3D**，而 wT 是 2D (F, L)，
        // 直接报 "batch2 must be a 3D tensor"。
        // matmul 支持 (B,E,F) @ (F,L) -> (B,E,L)，语义与 bmm 一致。
        Tensor preAct = torch.matmul(logXT, wT);
        // preActT: (B, L, E)
        Tensor preActT = preAct.transpose(1, 2);

        Tensor b = lnnBias.to(x.device(), ScalarType.Float);
        Tensor bBcast = b.unsqueeze(0).expand(batchSize, lnnDim, embedDim);
        Tensor out = preActT.add(bBcast);

        out = torch.expm1(out);
        out = out.relu();
        // ★ 必须用 reshape，不能用 view ★
        // out 是 transpose 的结果（非连续），view 要求内存布局兼容，
        // 直接报 "view size is not compatible with input tensor's size and stride
        //        (at least one dimension spans across two contiguous subspaces)".
        return out.reshape(batchSize, lnnOutputDim);
    }
}
