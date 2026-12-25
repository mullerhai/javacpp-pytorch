/*
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distributed.ShardLayout;
import org.bytedeco.pytorch.distributed.TrainerOps;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.List;

/** Probe for ShardLayout / pad1D / empty1D semantics. */
public final class ProbeShardLayout {

    public static void main(String[] args) {
        Device dev = new Device(org.bytedeco.pytorch.global.torch.DeviceType.CPU, (byte) 0);

        Tensor a = torch.zeros(new long[]{4, 8});   // 32 elems
        Tensor b = torch.zeros(new long[]{8});       // 8 elems
        List<Tensor> ps = java.util.Arrays.asList(a, b);
        ShardLayout layout = ShardLayout.of(ps);
        System.out.println("paramCount=" + layout.paramCount()
                + " totalNumel=" + layout.totalNumel()
                + " numel0=" + layout.numel(0)
                + " numel1=" + layout.numel(1));

        for (int r = 0; r < 2; r++) {
            System.out.println("  rank " + r
                    + " paramShardRange0=" + java.util.Arrays.toString(layout.paramShardRange(0, r, 2))
                    + " paramShardSize0=" + layout.paramShardSize(0, 2));
        }

        Tensor shard = layout.buildParamShard(0, 0, 2, dev, ScalarType.Float);
        System.out.println("buildParamShard(0,rank0) numel=" + shard.numel());

        Tensor padded = TrainerOps.pad1D(shard, 512, dev, ScalarType.Float);
        System.out.println("pad1D(256 -> 512) numel=" + padded.numel());

        Tensor empty = TrainerOps.empty1D(512, dev, ScalarType.Float);
        System.out.println("empty1D(512) numel=" + empty.numel());

        Tensor flat = layout.flattenTo(dev, ScalarType.Float);
        System.out.println("flattenTo numel=" + flat.numel());

        Tensor local = layout.buildLocalShard(dev, ScalarType.Float, 0, 2);
        System.out.println("buildLocalShard numel=" + local.numel());

        // zero padding sanity
        Tensor z = torch.zeros(new long[]{3});
        System.out.println("torch.zeros({3}) numel=" + z.numel());
        Tensor e = torch.empty(new long[]{5});
        System.out.println("torch.empty({5}) numel=" + e.numel());
    }
}
