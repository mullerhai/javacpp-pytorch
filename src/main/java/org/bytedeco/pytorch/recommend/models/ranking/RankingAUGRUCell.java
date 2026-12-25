/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/DIEN.scala
 * (AUGRUCell + AUGRU ranking-local variants — different from basic.layers.AUGRU)
 *
 * Parameter-matrix AUGRU cell with xavier-uniform init (Python AUGRU_Cell mirror).
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;

/**
 * AUGRU gate cell. Mirrors Python's AUGRU_Cell with xavier-uniform parameters.
 * Named RankingAUGRUCell to avoid clash with basic.layers.AUGRU_Cell.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class RankingAUGRUCell extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    // ★ 非 final：Tensor.to(Device, ...) 返回新张量，必须回写字段 ★
    private Tensor Wu, Uu, bu, Wr, Ur, br, Wh, Uh, bh;

    public RankingAUGRUCell(int embedDim) {
        this(embedDim, org.bytedeco.pytorch.recommend.DeviceSupport.backend());
    }

    public RankingAUGRUCell(int embedDim, String device) {
        super("AUGRUCell");

        // ★ 先把权重搬到目标设备，再注册为 parameter ★
        // register_parameter 会把「当前这个张量句柄」登记进 C++ 侧的
        // _parameters；如果先注册再搬运，Tensor.to(Device, ...) 返回的是
        // 一个**新张量**，C++ 侧仍然指向旧的 CPU 张量 ——
        // 结果是「导出的权重」与「前向用的权重」彻底脱钩，
        // 回读校验会出现 1e+00 量级的数值偏差。
        org.bytedeco.pytorch.Device dev = null;
        if (device != null && !"cpu".equals(device)) {
            try {
                dev = new org.bytedeco.pytorch.Device(device);
            } catch (Throwable ignored) {
                dev = null;
            }
        }
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            this.Wu = onDevice(initXavier(new long[]{embedDim, embedDim}), dev);
            this.Uu = onDevice(initXavier(new long[]{embedDim, embedDim}), dev);
            this.bu = onDevice(initXavier(new long[]{1L, embedDim}), dev);
            this.Wr = onDevice(initXavier(new long[]{embedDim, embedDim}), dev);
            this.Ur = onDevice(initXavier(new long[]{embedDim, embedDim}), dev);
            this.br = onDevice(initXavier(new long[]{1L, embedDim}), dev);
            this.Wh = onDevice(initXavier(new long[]{embedDim, embedDim}), dev);
            this.Uh = onDevice(initXavier(new long[]{embedDim, embedDim}), dev);
            this.bh = onDevice(initXavier(new long[]{1L, embedDim}), dev);
        }

        register_parameter("Wu", Wu);
        register_parameter("Uu", Uu);
        register_parameter("bu", bu);
        register_parameter("Wr", Wr);
        register_parameter("Ur", Ur);
        register_parameter("br", br);
        register_parameter("Wh", Wh);
        register_parameter("Uh", Uh);
        register_parameter("bh", bh);

        ConstructorArgs.record(this, "embedDim", embedDim, "device", device);
    }

    /** 把张量搬到指定设备；dev 为 null 时原样返回。 */
    private static Tensor onDevice(Tensor t, org.bytedeco.pytorch.Device dev) {
        if (dev == null || t == null || t.isNull()) return t;
        try {
            return t.to(dev, t.scalar_type());
        } catch (Throwable ignored) {
            return t;
        }
    }

    private static Tensor initXavier(long[] shape) {
        Tensor t = torch.zeros(shape,
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        torch.xavier_uniform_(t);
        return t;
    }

    public Tensor forward(Tensor x, Tensor h1, Tensor a) {
        Tensor u = torch.sigmoid(x.matmul(Wu).add(h1.matmul(Uu)).add(bu));
        Tensor r = torch.sigmoid(x.matmul(Wr).add(h1.matmul(Ur)).add(br));
        Tensor hHat = torch.tanh(x.matmul(Wh).add(r.mul(h1.matmul(Uh))).add(bh));
        Tensor uHat = a.mul(u);
        return uHat.neg().add(new Scalar(1.0f)).mul(h1).add(uHat.mul(hHat));
    }
}
