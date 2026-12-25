/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 */
package org.bytedeco.pytorch.llm.transformers.testing_utils;

/**
 * Thrown to indicate that a test should be skipped, e.g. when a runtime
 * dependency or hardware feature is unavailable.
 *
 * <p>This mirrors the role of JUnit's {@code TestSkippedException} without
 * requiring JUnit on the classpath. Test runners can catch this and treat it
 * as a "skip" rather than a failure.
 */
public class TestSkippedException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    public TestSkippedException() {
        super();
    }

    public TestSkippedException(String message) {
        super(message);
    }

    public TestSkippedException(String message, Throwable cause) {
        super(message, cause);
    }
}