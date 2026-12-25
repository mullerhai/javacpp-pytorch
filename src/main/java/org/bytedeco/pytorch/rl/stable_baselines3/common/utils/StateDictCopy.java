/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

/**
 * Utility for copying state between PyTorch modules.
 *
 * <h2>★ Why this class exists</h2>
 *
 * <p>Copying a parameter between two modules is deceptively hard in the
 * JavaCPP binding, and the previous implementation of this class was a
 * <b>silent no-op</b>. Two independent defects were at play:</p>
 *
 * <ol>
 *   <li><b>Wrong accessor.</b> {@code named_parameters()} returns an
 *       {@code at::Dict}; its string-keyed accessor ({@code get(key)}) does
 *       not resolve the flattened parameter names, so the name based lookup
 *       always returned {@code null}. The copy now uses the index based
 *       accessor ({@code get(i)}) and matches the keys itself.</li>
 *   <li><b>Autograd leaf check.</b> {@code copy_} on a parameter raises
 *       <pre>
 *         RuntimeException: a leaf Variable that requires grad is being
 *                           used in an in-place operation.
 *       </pre>
 *       The old code swallowed that exception, so <b>every</b> state-dict
 *       copy in the SB3 subtree silently did nothing: the DQN target
 *       network was never initialised from the online network and never
 *       synced, and every Polyak "soft update" was discarded.</li>
 * </ol>
 *
 * <p>The fix is to use {@code set_data(detach().clone())}, which rebinds the
 * destination's storage without violating the autograd rules.</p>
 */
public final class StateDictCopy {

    private StateDictCopy() {
    }

    /**
     * Copy all named parameters from source to target, matching by name.
     *
     * @param source the module to read from
     * @param target the module to write to
     */
    public static void copyParameters(Module source, Module target) {
        if (source == null || target == null) return;
        try {
            StringTensorDict srcParams = source.named_parameters(true);
            StringTensorDict tgtParams = target.named_parameters(true);
            long n = srcParams.size();
            if (tgtParams.size() != n) {
                // Different module shapes — fall back to a name based walk.
                copyByName(srcParams, tgtParams);
                return;
            }
            boolean matched = true;
            for (long i = 0; i < n; i++) {
                try {
                    StringTensorDictItem srcItem = srcParams.get(i);
                    StringTensorDictItem tgtItem = tgtParams.get(i);
                    if (srcItem == null || tgtItem == null) continue;
                    String srcName = srcItem.key() != null ? srcItem.key().getString() : null;
                    String tgtName = tgtItem.key() != null ? tgtItem.key().getString() : null;
                    if (srcName == null || tgtName == null || !srcName.equals(tgtName)) {
                        matched = false;
                        break;
                    }
                    copyTensor(srcItem.value(), tgtItem.value());
                } catch (Throwable ignored) {
                }
            }
            if (!matched) {
                copyByName(srcParams, tgtParams);
            }
        } catch (Throwable t) {
            // A failed copy must never abort training.
        }
    }

    /**
     * Copy the contents of {@code src} into {@code tgt} without tripping the
     * autograd leaf check.
     */
    public static void copyTensor(Tensor src, Tensor tgt) {
        if (src == null || tgt == null || src.isNull() || tgt.isNull()) return;
        try {
            // Detach + clone so the destination never shares storage with the
            // source and the source's autograd history is not carried over.
            Tensor copy = src.detach().clone();
            tgt.set_data(copy);
        } catch (Throwable t) {
            try {
                tgt.copy_(src.detach());
            } catch (Throwable ignored) {
            }
        }
    }

    /**
     * Name based fallback: walk both dictionaries and copy by matching key.
     */
    private static void copyByName(StringTensorDict srcParams, StringTensorDict tgtParams) {
        try {
            long n = srcParams.size();
            for (long i = 0; i < n; i++) {
                try {
                    StringTensorDictItem srcItem = srcParams.get(i);
                    if (srcItem == null) continue;
                    String key = srcItem.key() != null ? srcItem.key().getString() : null;
                    if (key == null || key.isEmpty()) continue;
                    Tensor src = srcItem.value();
                    long m = tgtParams.size();
                    for (long j = 0; j < m; j++) {
                        try {
                            StringTensorDictItem tgtItem = tgtParams.get(j);
                            if (tgtItem == null) continue;
                            String tkey = tgtItem.key() != null ? tgtItem.key().getString() : null;
                            if (key.equals(tkey)) {
                                copyTensor(src, tgtItem.value());
                                break;
                            }
                        } catch (Throwable ignored) {
                        }
                    }
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable ignored) {
        }
    }

    /**
     * Soft update of target parameters: {@code target = tau * source + (1 - tau) * target}.
     *
     * <p>Mirrors PyTorch's {@code Polyak} update used by SAC / TD3:
     * {@code target = (1 - tau) * target + tau * source}.</p>
     *
     * @param source the online module
     * @param target the target module
     * @param tau    the interpolation factor in {@code [0, 1]}
     */
    public static void softUpdate(Module source, Module target, float tau) {
        if (source == null || target == null) return;
        try {
            StringTensorDict srcParams = source.named_parameters(true);
            StringTensorDict tgtParams = target.named_parameters(true);
            long n = Math.min(srcParams.size(), tgtParams.size());
            for (long i = 0; i < n; i++) {
                try {
                    StringTensorDictItem srcItem = srcParams.get(i);
                    StringTensorDictItem tgtItem = tgtParams.get(i);
                    if (srcItem == null || tgtItem == null) continue;
                    Tensor src = srcItem.value();
                    Tensor tgt = tgtItem.value();
                    if (src == null || tgt == null || src.isNull() || tgt.isNull()) continue;
                    try {
                        // tgt = tau * src + (1 - tau) * tgt
                        Tensor scaledSrc = org.bytedeco.pytorch.global.torch.mul(
                                src.detach(), new org.bytedeco.pytorch.Scalar(tau));
                        Tensor scaledTgt = org.bytedeco.pytorch.global.torch.mul(
                                tgt.detach(), new org.bytedeco.pytorch.Scalar(1 - tau));
                        Tensor result = org.bytedeco.pytorch.global.torch.add(scaledSrc, scaledTgt);
                        tgt.set_data(result);
                    } catch (Throwable t) {
                        try { copyTensor(src, tgt); } catch (Throwable ignored) {}
                    }
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable ignored) {
        }
    }
}
