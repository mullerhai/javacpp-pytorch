/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.List;

/**
 * Confirms that keeping the owning {@link TensorVector} alive keeps the
 * borrowed {@code Tensor} pointers valid.
 */
public final class ProbeLifetime {

    private ProbeLifetime() {}

    /** The list keeps the vector alive -> the borrowed tensors stay valid. */
    static final class OwnedList extends ArrayList<Tensor> {
        private final TensorVector owner;
        OwnedList(TensorVector owner) { this.owner = owner; }
        @SuppressWarnings("unused") TensorVector owner() { return owner; }
    }

    public static void main(String[] args) throws Exception {
        SequentialImpl m = new SequentialImpl();
        m.push_back("fc1", new LinearImpl(16, 32));
        m.push_back("fc2", new LinearImpl(32, 8));

        TensorVector params = m.parameters();
        List<Tensor> owned = new OwnedList(params);
        for (long i = 0, n = params.size(); i < n; i++) owned.add(params.get(i));

        Tensor p0 = owned.get(0);
        System.out.println("collected p0 numel=" + p0.numel());

        for (int i = 0; i < 5; i++) {
            System.gc();
            Thread.sleep(50);
        }
        byte[] sink = new byte[16 * 1024 * 1024];
        sink[0] = 1;
        if (sink[0] == 2) System.out.println(sink.length);

        System.out.println("after GC, p0.sizes() = "
                + java.util.Arrays.toString(p0.sizes().vec().get()));
        System.out.println("DONE");
    }
}
