package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;

/** Probe: can we bring up a real Gloo collective backend on this host? */
public final class DbgGloo {

    public static void main(String[] args) throws Exception {
        String iface = System.getenv("GLOO_SOCKET_IFNAME");
        System.out.println("GLOO_SOCKET_IFNAME=" + iface);
        String storePath = args.length > 0 ? args[0] : "/tmp/gloo-probe-store";
        java.nio.file.Path p = java.nio.file.Paths.get(storePath);
        java.nio.file.Files.deleteIfExists(p);
        try (org.bytedeco.pytorch.distributed.DistributedStore store =
                     org.bytedeco.pytorch.distributed.DistributedStore.create(
                             new org.bytedeco.pytorch.distributed.DistributedStore.Options()
                                     .type(org.bytedeco.pytorch.distributed.enums.StoreType.FILE)
                                     .fileStorePath(storePath)
                                     .timeout(60_000),
                             0, 1);
             ProcessGroupWrapper pg = ProcessGroupWrapper.create(
                     new ProcessGroupWrapper.Options()
                             .backend(org.bytedeco.pytorch.distributed.enums.BackendType.GLOO)
                             .timeout(60_000),
                     0, 1, store)) {
            System.out.println("backend=" + pg.getBackendName() + " localOnly=" + pg.isLocalOnly());
            Tensor t = org.bytedeco.pytorch.global.torch.ones(new long[]{4});
            org.bytedeco.pytorch.distributed.Work w = pg.allreduce(t);
            if (w != null && !w.isNull()) w._wait();
            System.out.println("allreduce result=" + t);
        }
    }
}
