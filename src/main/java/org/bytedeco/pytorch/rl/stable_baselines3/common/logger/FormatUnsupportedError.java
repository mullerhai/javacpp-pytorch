/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.Arrays;
import java.util.List;

/**
 * Custom error to display informative message when a value is not supported by some formats.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:91-112}
 * （{@code class FormatUnsupportedError(NotImplementedError)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, unsupported_formats: Sequence[str], value_description: str):
 *     if len(unsupported_formats) > 1:
 *         format_str = f"formats {', '.join(unsupported_formats)} are"
 *     else:
 *         format_str = f"format {unsupported_formats[0]} is"
 *     super().__init__(
 *         f"The {format_str} not supported for the {value_description} value logged.\n"
 *         f"You can exclude formats via the `exclude` parameter of the logger's `record` function."
 *     )
 * }</pre>
 *
 * <p>Java 侧继承 {@link UnsupportedOperationException}（对应 Python 的
 * {@code NotImplementedError}），保持语义一致。</p>
 */
public class FormatUnsupportedError extends UnsupportedOperationException {

    /** A sequence of unsupported formats, for instance {@code ["stdout"]}. */
    public final List<String> unsupportedFormats;

    /** Description of the value that cannot be logged by this format. */
    public final String valueDescription;

    public FormatUnsupportedError(List<String> unsupportedFormats, String valueDescription) {
        super(buildMessage(unsupportedFormats, valueDescription));
        this.unsupportedFormats = unsupportedFormats == null
                ? Arrays.asList()
                : java.util.Collections.unmodifiableList(new java.util.ArrayList<>(unsupportedFormats));
        this.valueDescription = valueDescription;
    }

    public FormatUnsupportedError(String[] unsupportedFormats, String valueDescription) {
        this(Arrays.asList(unsupportedFormats), valueDescription);
    }

    private static String buildMessage(List<String> unsupportedFormats, String valueDescription) {
        List<String> fmts = unsupportedFormats == null ? Arrays.<String>asList() : unsupportedFormats;
        String formatStr;
        if (fmts.size() > 1) {
            formatStr = "formats " + String.join(", ", fmts) + " are";
        } else if (fmts.size() == 1) {
            formatStr = "format " + fmts.get(0) + " is";
        } else {
            formatStr = "format is";
        }
        return "The " + formatStr + " not supported for the " + valueDescription + " value logged.\n"
                + "You can exclude formats via the `exclude` parameter of the logger's `record` function.";
    }
}
