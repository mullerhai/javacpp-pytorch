/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.trl.trainer;

/**
 * Thrown when the in-training guard rails halt a run.
 *
 * <p>This is a <b>controlled</b> termination, not a failure: the run
 * stopped because the health monitor detected a state (a diverging loss,
 * an entropy collapse) from which the remaining steps would be a waste of
 * compute. The caller should treat it as a "stopped, but healthy up to
 * this point" outcome, not as an error to be retried blindly.</p>
 */
public class TrainingHaltedException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    private final int step;

    public TrainingHaltedException(String reason, int step) {
        super(reason != null ? reason : "the training was halted by the health monitor");
        this.step = step;
    }

    /** The step at which the run was halted. */
    public int step() { return step; }
}
