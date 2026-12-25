/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * Reproduces the SIGSEGV in FSDPv2 inside a single process (worldSize = 1).
 */
public final class ProbeSegv {

    private ProbeSegv() {}

    public static void main(String[] args) throws Exception {
        Path storePath = Paths.get(System.getProperty("java.io.tmpdir"), "probe-segv-store");
        Files.createDirectories(storePath);

        try (org.bytedeco.pytorch.distributed.DistributedStore store =
                     org.bytedeco.pytorch.distributed.DistributedStore.create(
                             new org.bytedeco.pytorch.distributed.DistributedStore.Options()
                                     .type(org.bytedeco.pytorch.distributed.enums.StoreType.FILE)
                                     .fileStorePath(storePath.toString())
                                     .timeout(30_000), 0, 1);
             ProcessGroupWrapper pg = ProcessGroupWrapper.create(
                     new ProcessGroupWrapper.Options()
                             .backend(org.bytedeco.pytorch.distributed.enums.BackendType.GLOO)
                             .forceCpuDevice(true)
                             .timeout(30_000), 0, 1, store)) {

            SequentialImpl m = new SequentialImpl();
            m.push_back("fc1", new LinearImpl(16, 32));
            m.push_back("fc2", new LinearImpl(32, 8));

            org.bytedeco.pytorch.distributed.trainer.FullyShardedDataParallelV2Trainer fsdp =
                    org.bytedeco.pytorch.distributed.trainer.FullyShardedDataParallelV2Trainer.builder()
                            .module(m)
                            .processGroup(pg)
                            .build();

            System.out.println("trainer built OK");

            Tensor x = torch.zeros(new long[]{4, 16});
            Tensor target = torch.tensor(new long[]{0, 1, 2, 3});
            System.out.println("calling step...");
            Tensor loss = fsdp.step(x, target, new AdamW(m.parameters(), new AdamWOptions(1e-3)));
            System.out.println("loss=" + loss.item_double());
        }
        System.out.println("DONE");
    }
}
