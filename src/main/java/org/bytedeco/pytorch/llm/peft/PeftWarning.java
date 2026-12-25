/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Java analog of HuggingFace {@code peft.utils.warning.PeftWarning(UserWarning)}.
 *
 * <p>Extends {@link RuntimeException} so it can be caught and inspected by
 * callers, but its presence in business code is non-fatal. Code that needs to
 * silence a warning should wrap the offending block in
 * {@code try/catch (PeftWarning warn) { ... }}.</p>
 *
 * <h2>Why the warning is <b>recorded</b>, not merely constructed</h2>
 *
 * <p><b>The bug this class had.</b> Every warning in this repository was
 * written as</p>
 *
 * <pre>
 *   new PeftWarning("cordaInit: requires a pre-computed covariance cache; "
 *                   + "falling back to default kaiming");
 * </pre>
 *
 * <p>That line <b>constructs</b> a {@code RuntimeException} and immediately
 * discards it — no {@code throw}, no {@code print}, no collection. The
 * statement's only effect is to allocate an exception object and drop it on
 * the floor.</p>
 *
 * <p>The consequence was the exact failure mode this whole audit was
 * commissioned to eliminate: a fallback happened, the user was <b>never told</b>,
 * and the run continued with a method whose name no longer described what was
 * being trained. Concretely:</p>
 *
 * <ul>
 *   <li>{@code init_lora_weights="corda"} silently trained a plain LoRA;</li>
 *   <li>{@code init_lora_weights="loftq"} silently trained a plain LoRA;</li>
 *   <li>{@code init_lora_weights="olora"} / {@code "mica"} / {@code "lora_ga"}
 *       silently trained a plain LoRA;</li>
 *   <li>{@code rank_pattern} that matched nothing was silently ignored;</li>
 *   <li>{@code Hotswap} and {@code IncrementalPCA} silently did nothing.</li>
 * </ul>
 *
 * <p>The audit's acceptance criterion AC-6 — "the preflight report can list
 * every degradation" — was unsatisfiable while the warnings were thrown away
 * at the point of creation.</p>
 *
 * <h2>The fix</h2>
 *
 * <p>The constructor now <b>records</b> the warning in a process-wide,
 * thread-local log. The warning is therefore:</p>
 *
 * <ul>
 *   <li><b>observable</b> — {@link #drain()} returns everything that was
 *       recorded, and {@link org.bytedeco.pytorch.llm.enterprise.PreflightReport}
 *       drains it into its findings;</li>
 *   <li><b>non-fatal</b> — the call still returns normally, so a fallback
 *       never aborts a training run;</li>
 *   <li><b>backwards compatible</b> — a caller that genuinely wants to
 *       <i>throw</i> can still write {@code throw new PeftWarning(...)}.</li>
 * </ul>
 */
public class PeftWarning extends RuntimeException {
    private static final long serialVersionUID = 1L;

    /**
     * The process-wide log of recorded warnings.
     *
     * <p>Thread-local so that a training run's warnings cannot leak into an
     * unrelated concurrent run, while still being reachable by the
     * preflight report of that run.</p>
     */
    private static final ThreadLocal<List<PeftWarning>> LOG =
            ThreadLocal.withInitial(ArrayList::new);

    public PeftWarning(String message) {
        super(message);
        record(this);
    }

    public PeftWarning(String message, Throwable cause) {
        super(message, cause);
        record(this);
    }

    public PeftWarning(Throwable cause) {
        super(cause);
        record(this);
    }

    /** A warning with no message (used by the record-only path). */
    protected PeftWarning() {
        super();
    }

    private static void record(PeftWarning w) {
        try {
            LOG.get().add(w);
        } catch (Throwable ignored) {
            // Recording must never break the caller.
        }
    }

    /**
     * Every warning recorded on this thread so far, oldest first.
     *
     * <p>The list is a copy — draining it does not affect the log.</p>
     */
    public static List<PeftWarning> recorded() {
        List<PeftWarning> l = LOG.get();
        return l.isEmpty() ? Collections.emptyList() : new ArrayList<>(l);
    }

    /**
     * Removes and returns every warning recorded on this thread.
     *
     * <p>This is what the preflight report calls: it turns the accumulated
     * degradations into findings it can print before the run starts.</p>
     */
    public static List<PeftWarning> drain() {
        List<PeftWarning> l = LOG.get();
        List<PeftWarning> out = new ArrayList<>(l);
        l.clear();
        return out;
    }

    /** Discards every recorded warning on this thread. */
    public static void clear() {
        LOG.get().clear();
    }

    /** The number of warnings recorded on this thread. */
    public static int count() {
        return LOG.get().size();
    }

    /**
     * A one-line summary of every recorded warning, or {@code "no warnings"}
     * when there are none.
     */
    public static String summary() {
        List<PeftWarning> l = recorded();
        if (l.isEmpty()) return "no warnings";
        StringBuilder sb = new StringBuilder();
        sb.append(l.size()).append(l.size() == 1 ? " warning" : " warnings");
        for (PeftWarning w : l) {
            sb.append("\n  - ").append(w.getMessage() == null ? w.toString() : w.getMessage());
        }
        return sb.toString();
    }
}
