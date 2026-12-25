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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.extras.tools;

import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.utils.yaml.Yaml;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The {@code render_config.py} counterpart: expands the {@code ${VAR}}
 * placeholders of a YAML config from the environment.
 *
 * <h2>Why text-level substitution and not parse-then-dump</h2>
 * <p>The upstream tool deliberately does <b>not</b> parse and re-emit the
 * YAML: that would drop the comments, the anchors and the section headers
 * that make a training config reviewable. The rendered file is written to a
 * scratch directory and the original stays untouched — that is the whole
 * point of the tool.</p>
 *
 * <h2>★ Missing variables are a hard error</h2>
 * <p>Python's version returns exit code 2 when a variable is unset. This
 * port does the same: a config that silently keeps {@code ${MODEL_PATH}}
 * literal will fail much later, deep inside the trainer, with a message
 * that points at the wrong thing. Failing at render time points at the
 * right one.</p>
 */
public final class ConfigRenderer {

    /** The {@code ${VAR}} pattern. */
    private static final Pattern PATTERN = Pattern.compile("\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}");

    private ConfigRenderer() {}

    /** The outcome of a render. */
    public static final class Result {
        /** The rendered text. */
        public final String text;
        /** The variables that were referenced. */
        public final Set<String> referenced;
        /** The variables that were referenced but not set. */
        public final Set<String> missing;

        Result(String text, Set<String> referenced, Set<String> missing) {
            this.text = text;
            this.referenced = Set.copyOf(referenced);
            this.missing = Set.copyOf(missing);
        }

        /** Whether every referenced variable was set. */
        public boolean ok() { return missing.isEmpty(); }
    }

    /**
     * Renders the text, expanding the placeholders from {@code env}.
     *
     * @param text the raw config text
     * @param env  the environment (usually {@code System.getenv()})
     */
    public static Result render(String text, Map<String, String> env) {
        Objects.requireNonNull(text, "text");
        Map<String, String> environment = env == null ? System.getenv() : env;

        Set<String> referenced = new LinkedHashSet<>();
        Set<String> missing = new LinkedHashSet<>();
        Matcher m = PATTERN.matcher(text);
        while (m.find()) {
            String key = m.group(1);
            referenced.add(key);
            String value = environment.get(key);
            if (value == null || value.isEmpty()) {
                missing.add(key);
            }
        }

        Matcher replacer = PATTERN.matcher(text);
        StringBuilder sb = new StringBuilder();
        while (replacer.find()) {
            String key = replacer.group(1);
            String value = environment.get(key);
            // An unset variable keeps its placeholder: the caller reports it
            // as missing and refuses to continue.
            replacer.appendReplacement(sb, Matcher.quoteReplacement(
                    value == null || value.isEmpty() ? replacer.group(0) : value));
        }
        replacer.appendTail(sb);
        return new Result(sb.toString(), referenced, missing);
    }

    /** Renders the text using the process environment. */
    public static Result render(String text) {
        return render(text, System.getenv());
    }

    /**
     * Renders a config file and writes the result.
     *
     * @param src  the source config
     * @param out  the destination ({@code null} → return the text only)
     * @throws IOException when the source cannot be read or the destination
     *                     cannot be written
     */
    public static Result renderFile(Path src, Path out) throws IOException {
        String text = Files.readString(src, StandardCharsets.UTF_8);
        Result r = render(text);
        if (out != null && r.ok()) {
            if (out.getParent() != null) {
                Files.createDirectories(out.getParent());
            }
            Files.writeString(out, r.text, StandardCharsets.UTF_8);
        }
        return r;
    }

    /**
     * Renders a config file and parses it into the factory arguments.
     *
     * <p>The rendering happens on the <b>text</b> before the YAML is parsed,
     * so a path with a colon or a bracket in it — which would break the YAML
     * parser — survives the substitution intact.</p>
     */
    public static FactoryArgs toArgs(Path src) throws IOException {
        String text = Files.readString(src, StandardCharsets.UTF_8);
        Result r = render(text);
        if (!r.ok()) {
            throw new IOException("Unset environment variables in " + src + ": " + r.missing
                    + " — export them first (see scripts/env.sh)");
        }
        Map<String, Object> doc = Yaml.loadMap(r.text);
        return FactoryArgs.parse(doc);
    }

    /** The variables a config references, without rendering it. */
    public static Set<String> referencedVariables(String text) {
        Set<String> out = new LinkedHashSet<>();
        if (text == null) return out;
        Matcher m = PATTERN.matcher(text);
        while (m.find()) {
            out.add(m.group(1));
        }
        return out;
    }

    /**
     * The command-line entry point.
     *
     * <pre>
     * java ... ConfigRenderer &lt;config.yaml&gt; [--out &lt;path&gt;] [--args]
     * </pre>
     */
    public static void main(String[] args) throws IOException {
        if (args.length == 0) {
            System.err.println("usage: ConfigRenderer <config.yaml> [--out <path>] [--args]");
            System.exit(2);
        }
        Path src = Path.of(args[0]);
        Path out = null;
        boolean dumpArgs = false;
        List<String> positional = new ArrayList<>();
        for (int i = 1; i < args.length; i++) {
            if ("--out".equals(args[i]) && i + 1 < args.length) {
                out = Path.of(args[++i]);
            } else if ("--args".equals(args[i])) {
                dumpArgs = true;
            } else {
                positional.add(args[i]);
            }
        }
        if (!Files.isRegularFile(src)) {
            System.err.println("[render] config not found: " + src.toAbsolutePath());
            System.exit(1);
        }
        String text = Files.readString(src, StandardCharsets.UTF_8);
        Result r = render(text);
        if (!r.ok()) {
            System.err.println("[render] the following environment variables are not set: "
                    + String.join(", ", r.missing));
            System.err.println("[render] export them first (scripts/env.sh) and retry.");
            System.exit(2);
        }
        if (out != null) {
            if (out.getParent() != null) {
                Files.createDirectories(out.getParent());
            }
            Files.writeString(out, r.text, StandardCharsets.UTF_8);
            System.out.println("[render] " + src + " -> " + out);
        } else {
            System.out.println(r.text);
        }
        if (dumpArgs) {
            System.out.println(Yaml.dump(FactoryArgs.parse(Yaml.loadMap(r.text)).toMap()));
        }
    }
}
