/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.logger;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.function.BiConsumer;

/**
 * Gymnasium's logging facility.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/logger.py}:</p>
 *
 * <pre>{@code
 * WARN = 30
 * ERROR = 40
 *
 * min_level = 30
 *
 * def warn(msg, *args, category=None, stacklevel=1):
 *     if min_level <= WARN:
 *         warnings.warn(colorize(f"WARN: {msg % args}", "yellow"),
 *                       category=category, stacklevel=stacklevel + 1)
 *
 * def deprecation(msg, *args):
 *     warn(msg, *args, category=DeprecationWarning, stacklevel=2)
 *
 * def error(msg, *args):
 *     if min_level <= ERROR:
 *         warnings.warn(colorize(f"ERROR: {msg % args}", "red"), stacklevel=3)
 * }</pre>
 *
 * <h2>Java mapping</h2>
 *
 * <ul>
 *   <li>Python's {@code warnings.warn} writes to {@code sys.stderr} and is
 *       subject to the "once per location" filter that Python installs for
 *       {@code DeprecationWarning}.  The Java port routes every message
 *       through a pluggable {@link Sink} that defaults to {@code System.err},
 *       and deprecation warnings are de-duplicated per message so they are
 *       printed once — matching Python's {@code filterwarnings("once", ...)}
 *       behaviour.</li>
 *   <li>Python's {@code msg % args} formatting is reproduced by
 *       {@link #format(String, Object...)}: when {@code args} is empty the
 *       message is used verbatim, otherwise {@link String#format} is applied
 *       to the message with the arguments as varargs.  This matches the
 *       behaviour of the {@code %} operator for the single-argument case and
 *       degrades gracefully for the rest.</li>
 * </ul>
 */
public final class Logger {

    /** The warning level — Python's {@code gymnasium.logger.WARN}. */
    public static final int WARN = 30;

    /** The error level — Python's {@code gymnasium.logger.ERROR}. */
    public static final int ERROR = 40;

    /** The minimum level at which messages are emitted. */
    private static volatile int minLevel = 30;

    /** Where log lines are written. */
    private static volatile Sink sink = new StderrSink();

    /** Messages already emitted as deprecation warnings (emitted only once). */
    private static final ConcurrentMap<String, Boolean> DEPRECATION_EMITTED = new ConcurrentHashMap<>();

    /**
     * A destination for log messages.
     *
     * <p>Pluggable so that an embedding application can route Gymnasium's
     * warnings into its own logging framework (SLF4J, Log4j, …) instead of
     * {@code System.err}.</p>
     */
    @FunctionalInterface
    public interface Sink {
        /**
         * Emit a formatted message.
         *
         * @param level the message level ({@link #WARN} or {@link #ERROR})
         * @param message the already-colourised message
         */
        void log(int level, String message);
    }

    /** The default sink: writes to {@code System.err}. */
    private static final class StderrSink implements Sink {
        @Override
        public void log(int level, String message) {
            System.err.println(message);
        }
    }

    /**
     * Get the minimum level at which messages are emitted.
     *
     * @return the current minimum level
     */
    public static int getMinLevel() {
        return minLevel;
    }

    /**
     * Set the minimum level at which messages are emitted.
     *
     * @param level the new minimum level
     */
    public static void setMinLevel(int level) {
        minLevel = level;
    }

    /**
     * Get the current sink.
     *
     * @return the sink
     */
    public static Sink getSink() {
        return sink;
    }

    /**
     * Replace the sink.
     *
     * @param newSink the new sink (must not be {@code null})
     */
    public static void setSink(Sink newSink) {
        sink = newSink == null ? new StderrSink() : newSink;
    }

    /**
     * Raise a warning to the user if {@code min_level <= WARN}.
     *
     * @param msg the message to warn the user about
     * @param args additional information to warn the user
     */
    public static void warn(String msg, Object... args) {
        if (minLevel <= WARN) {
            sink.log(WARN, Colorize.colorize("WARN: " + format(msg, args), "yellow"));
        }
    }

    /**
     * Raise a warning to the user if {@code min_level <= WARN}, using an
     * explicit category.
     *
     * @param msg the message to warn the user about
     * @param category the warning category (used for the de-duplication key)
     * @param args additional information to warn the user
     */
    public static void warn(String msg, Class<? extends RuntimeException> category, Object... args) {
        if (minLevel <= WARN) {
            String message = "WARN: " + format(msg, args);
            if (category != null && DeprecationWarning.class.equals(category)) {
                deprecate(message);
                return;
            }
            sink.log(WARN, Colorize.colorize(message, "yellow"));
        }
    }

    /**
     * Log a deprecation warning to users — emitted only once per message.
     *
     * <p>Python installs {@code warnings.filterwarnings("once", "", DeprecationWarning,
     * module=r"^gymnasium\.")} so that a deprecation notice is shown once per
     * process rather than once per call site.  This method reproduces that
     * de-duplication by message text.</p>
     *
     * @param msg the message to warn the user about
     * @param args additional information to warn the user
     */
    public static void deprecation(String msg, Object... args) {
        if (minLevel <= WARN) {
            deprecate("WARN: " + format(msg, args));
        }
    }

    /**
     * Log an error message if {@code min_level <= ERROR}, in red.
     *
     * @param msg the message to log
     * @param args additional information
     */
    public static void error(String msg, Object... args) {
        if (minLevel <= ERROR) {
            sink.log(ERROR, Colorize.colorize("ERROR: " + format(msg, args), "red"));
        }
    }

    /**
     * Emit a deprecation warning at most once per distinct message.
     *
     * @param message the already-formatted message
     */
    private static void deprecate(String message) {
        if (DEPRECATION_EMITTED.putIfAbsent(message, Boolean.TRUE) == null) {
            sink.log(WARN, Colorize.colorize(message, "yellow"));
        }
    }

    /**
     * Format a message the way Python's {@code msg % args} operator does.
     *
     * <p>With no arguments the message is returned verbatim — this is the
     * common case and avoids any accidental interpretation of a {@code %}
     * placeholder that was not meant as a format specifier.  With arguments,
     * {@link String#format} is used, which matches Python's {@code %} for the
     * single-argument case.</p>
     *
     * @param msg the message template
     * @param args the format arguments
     * @return the formatted message
     */
    public static String format(String msg, Object... args) {
        if (args == null || args.length == 0) {
            return msg;
        }
        try {
            return String.format(msg, args);
        } catch (RuntimeException e) {
            // A malformed template must never crash the caller — Python's %
            // operator raises, but a logging path should not.
            return msg;
        }
    }

    /**
     * Reset the de-duplication state of {@link #deprecation(String, Object...)}.
     *
     * <p>Intended for tests that need to observe a deprecation warning more
     * than once.</p>
     */
    public static void resetDeprecationCache() {
        DEPRECATION_EMITTED.clear();
    }

    /**
     * Marker for the {@code DeprecationWarning} category.
     *
     * <p>Python uses {@code warnings.DeprecationWarning}; Java has no
     * equivalent, so a dedicated marker type is used so that
     * {@link #warn(String, Class, Object...)} can select the de-duplicating
     * behaviour.</p>
     */
    public static final class DeprecationWarning extends RuntimeException {
        /** Serialisation version. */
        private static final long serialVersionUID = 1L;

        /** The singleton instance. */
        public static final DeprecationWarning INSTANCE = new DeprecationWarning();

        private DeprecationWarning() {
            super("DeprecationWarning");
        }
    }

    private Logger() {
        // Utility class
    }
}
