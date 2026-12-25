/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.io.File;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Logger configuration entry points.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:449-474}
 * （{@code def make_output_format}）与
 * {@code stable_baselines3/common/logger.py:642-670}（{@code def configure}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def make_output_format(_format, log_dir, log_suffix=""):
 *     os.makedirs(log_dir, exist_ok=True)
 *     if _format == "stdout":   return HumanOutputFormat(sys.stdout)
 *     elif _format == "log":     return HumanOutputFormat(os.path.join(log_dir, f"log{log_suffix}.txt"))
 *     elif _format == "json":    return JSONOutputFormat(os.path.join(log_dir, f"progress{log_suffix}.json"))
 *     elif _format == "csv":     return CSVOutputFormat(os.path.join(log_dir, f"progress{log_suffix}.csv"))
 *     elif _format == "tensorboard": return TensorBoardOutputFormat(log_dir)
 *     else: raise ValueError(f"Unknown format specified: {_format}")
 *
 * def configure(folder=None, format_strings=None) -> Logger:
 *     if folder is None: folder = os.getenv("SB3_LOGDIR")
 *     if folder is None: folder = os.path.join(tempfile.gettempdir(), datetime.now().strftime("SB3-%Y-%m-%d-%H-%M-%S-%f"))
 *     os.makedirs(folder, exist_ok=True)
 *     log_suffix = ""
 *     if format_strings is None: format_strings = os.getenv("SB3_LOG_FORMAT", "stdout,log,csv").split(",")
 *     format_strings = list(filter(None, format_strings))
 *     output_formats = [make_output_format(f, folder, log_suffix) for f in format_strings]
 *     logger = Logger(folder=folder, output_formats=output_formats)
 *     if len(format_strings) > 0 and format_strings != ["stdout"]:
 *         logger.log(f"Logging to {folder}")
 *     return logger
 * }</pre>
 */
public final class LoggerConfig {

    private LoggerConfig() {
    }

    /**
     * Return a logger for the requested format.
     *
     * @param format    the requested format to log to
     *                  ({@code 'stdout'}, {@code 'log'}, {@code 'json'},
     *                  {@code 'csv'} or {@code 'tensorboard'})
     * @param logDir    the logging directory
     * @param logSuffix the suffix for the log file
     * @return the logger
     */
    public static KVWriter makeOutputFormat(String format, String logDir, String logSuffix) {
        if (logDir != null) {
            new File(logDir).mkdirs();
        }
        if (format == null) {
            throw new IllegalArgumentException("Unknown format specified: null");
        }
        switch (format) {
            case "stdout":
                return HumanOutputFormat.stdout(36);
            case "log":
                return new HumanOutputFormat(new File(logDir, "log" + logSuffix + ".txt").getPath(), 36);
            case "json":
                return new JSONOutputFormat(new File(logDir, "progress" + logSuffix + ".json").getPath());
            case "csv":
                return new CSVOutputFormat(new File(logDir, "progress" + logSuffix + ".csv").getPath());
            case "tensorboard":
                return new TensorBoardOutputFormat(logDir);
            default:
                throw new IllegalArgumentException("Unknown format specified: " + format);
        }
    }

    /**
     * @param logDir    the logging directory
     * @param logSuffix the suffix for the log file
     * @return the logger
     */
    public static KVWriter makeOutputFormat(String format, String logDir) {
        return makeOutputFormat(format, logDir, "");
    }

    /**
     * Configure the current logger.
     *
     * @param folder        the save location
     *                      (if {@code null}, {@code SB3_LOGDIR},
     *                      if still {@code null}, {@code tempdir/SB3-[date & time]})
     * @param formatStrings the output logging format
     *                      (if {@code null}, {@code SB3_LOG_FORMAT},
     *                      if still {@code null}, {@code [stdout, log, csv]})
     * @return The logger object.
     */
    public static SB3Logger configure(String folder, String[] formatStrings) {
        String dir = folder;
        if (dir == null) {
            dir = System.getenv("SB3_LOGDIR");
        }
        if (dir == null) {
            dir = System.getProperty("java.io.tmpdir") + File.separator
                    + "SB3-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd-HH-mm-ss-SSSSSS"));
        }
        new File(dir).mkdirs();

        String logSuffix = "";
        String[] formats = formatStrings;
        if (formats == null) {
            formats = System.getenv().getOrDefault("SB3_LOG_FORMAT", "stdout,log,csv").split(",");
        }
        List<String> formatList = new ArrayList<>();
        for (String f : formats) {
            if (f != null && !f.isEmpty()) {
                formatList.add(f);
            }
        }

        List<KVWriter> outputFormats = new ArrayList<>();
        for (String f : formatList) {
            outputFormats.add(makeOutputFormat(f, dir, logSuffix));
        }

        SB3Logger logger = new SB3Logger(dir, outputFormats);
        // Only print when some files will be saved
        if (!formatList.isEmpty() && !formatList.equals(Arrays.asList("stdout"))) {
            logger.log(new String[]{"Logging to " + dir}, Logger.INFO);
        }
        return logger;
    }

    /**
     * @return a logger using the default configuration
     */
    public static SB3Logger configure() {
        return configure(null, null);
    }
}
