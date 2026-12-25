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
package org.bytedeco.pytorch.rl.gymnasium.core;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A minimal JSON reader and writer used by the environment specification
 * (de)serialisation.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Python's {@code EnvSpec.to_json} / {@code EnvSpec.from_json} use the
 * standard library's {@code json} module.  The Java port ships this tiny
 * parser so that the specification can be serialised without pulling in an
 * external JSON dependency, while keeping the exact same wire format.</p>
 *
 * <p>The parser supports the full JSON grammar: objects, arrays, strings
 * (including the {@code \\uXXXX} escapes), numbers, {@code true},
 * {@code false} and {@code null}.</p>
 */
public final class GymnasiumJson {

    /** This class is a static utility and cannot be instantiated. */
    private GymnasiumJson() {
    }

    /**
     * Parse a JSON document.
     *
     * @param json the JSON text
     * @return the parsed value (a {@link Map}, {@link List}, {@link String},
     *         {@link Double}, {@link Long}, {@link Boolean} or {@code null})
     * @throws IllegalArgumentException if the document is malformed
     */
    public static Object parse(String json) {
        if (json == null) {
            throw new IllegalArgumentException("json cannot be null");
        }
        Parser parser = new Parser(json);
        Object value = parser.parseValue();
        parser.skipWhitespace();
        if (!parser.atEnd()) {
            throw new IllegalArgumentException(
                    "Unexpected trailing content at position " + parser.position());
        }
        return value;
    }

    /**
     * Serialise a value into a JSON document.
     *
     * @param value the value
     * @return the JSON text
     */
    public static String write(Object value) {
        StringBuilder sb = new StringBuilder();
        writeValue(value, sb);
        return sb.toString();
    }

    /**
     * Write a value into a JSON buffer.
     *
     * @param value the value
     * @param sb the buffer
     */
    @SuppressWarnings("unchecked")
    private static void writeValue(Object value, StringBuilder sb) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof Boolean) {
            sb.append(value.toString());
        } else if (value instanceof Number) {
            sb.append(value.toString());
        } else if (value instanceof String) {
            writeString((String) value, sb);
        } else if (value instanceof Map) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> e : ((Map<?, ?>) value).entrySet()) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                writeString(String.valueOf(e.getKey()), sb);
                sb.append(": ");
                writeValue(e.getValue(), sb);
            }
            sb.append('}');
        } else if (value instanceof Iterable) {
            sb.append('[');
            boolean first = true;
            for (Object o : (Iterable<Object>) value) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                writeValue(o, sb);
            }
            sb.append(']');
        } else if (value instanceof Object[]) {
            sb.append('[');
            Object[] array = (Object[]) value;
            for (int i = 0; i < array.length; i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                writeValue(array[i], sb);
            }
            sb.append(']');
        } else {
            writeString(String.valueOf(value), sb);
        }
    }

    /**
     * Write a string as a JSON string.
     *
     * @param s the string
     * @param sb the buffer
     */
    private static void writeString(String s, StringBuilder sb) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        sb.append('"');
    }

    /** The recursive-descent JSON parser. */
    private static final class Parser {

        /** The JSON text. */
        private final String text;

        /** The current parsing position. */
        private int pos;

        /**
         * Create the parser.
         *
         * @param text the JSON text
         */
        Parser(String text) {
            this.text = text;
        }

        /**
         * The current parsing position.
         *
         * @return the position
         */
        int position() {
            return pos;
        }

        /**
         * Whether the whole document was consumed.
         *
         * @return {@code true} at the end of the text
         */
        boolean atEnd() {
            return pos >= text.length();
        }

        /**
         * Skip the whitespace.
         */
        void skipWhitespace() {
            while (pos < text.length() && Character.isWhitespace(text.charAt(pos))) {
                pos++;
            }
        }

        /**
         * Parse a JSON value.
         *
         * @return the value
         */
        Object parseValue() {
            skipWhitespace();
            if (atEnd()) {
                throw new IllegalArgumentException("Unexpected end of JSON input");
            }
            char c = text.charAt(pos);
            switch (c) {
                case '{': return parseObject();
                case '[': return parseArray();
                case '"': return parseString();
                case 't':
                    expect("true");
                    return Boolean.TRUE;
                case 'f':
                    expect("false");
                    return Boolean.FALSE;
                case 'n':
                    expect("null");
                    return null;
                default:
                    return parseNumber();
            }
        }

        /**
         * Expect a literal token.
         *
         * @param literal the literal
         */
        private void expect(String literal) {
            if (!text.startsWith(literal, pos)) {
                throw new IllegalArgumentException(
                        "Invalid JSON literal at position " + pos);
            }
            pos += literal.length();
        }

        /**
         * Parse a JSON object.
         *
         * @return the object
         */
        private Map<String, Object> parseObject() {
            Map<String, Object> map = new LinkedHashMap<>();
            pos++; // '{'
            skipWhitespace();
            if (!atEnd() && text.charAt(pos) == '}') {
                pos++;
                return map;
            }
            while (true) {
                skipWhitespace();
                String key = parseString();
                skipWhitespace();
                if (atEnd() || text.charAt(pos) != ':') {
                    throw new IllegalArgumentException("Expected ':' at position " + pos);
                }
                pos++;
                map.put(key, parseValue());
                skipWhitespace();
                if (atEnd()) {
                    throw new IllegalArgumentException("Unexpected end of JSON object");
                }
                char c = text.charAt(pos++);
                if (c == '}') {
                    return map;
                }
                if (c != ',') {
                    throw new IllegalArgumentException("Expected ',' or '}' at position " + (pos - 1));
                }
            }
        }

        /**
         * Parse a JSON array.
         *
         * @return the array
         */
        private List<Object> parseArray() {
            List<Object> list = new ArrayList<>();
            pos++; // '['
            skipWhitespace();
            if (!atEnd() && text.charAt(pos) == ']') {
                pos++;
                return list;
            }
            while (true) {
                list.add(parseValue());
                skipWhitespace();
                if (atEnd()) {
                    throw new IllegalArgumentException("Unexpected end of JSON array");
                }
                char c = text.charAt(pos++);
                if (c == ']') {
                    return list;
                }
                if (c != ',') {
                    throw new IllegalArgumentException("Expected ',' or ']' at position " + (pos - 1));
                }
            }
        }

        /**
         * Parse a JSON string.
         *
         * @return the string
         */
        private String parseString() {
            skipWhitespace();
            if (atEnd() || text.charAt(pos) != '"') {
                throw new IllegalArgumentException("Expected '\"' at position " + pos);
            }
            pos++;
            StringBuilder sb = new StringBuilder();
            while (true) {
                if (atEnd()) {
                    throw new IllegalArgumentException("Unterminated JSON string");
                }
                char c = text.charAt(pos++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c != '\\') {
                    sb.append(c);
                    continue;
                }
                if (atEnd()) {
                    throw new IllegalArgumentException("Unterminated JSON escape");
                }
                char esc = text.charAt(pos++);
                switch (esc) {
                    case '"': sb.append('"'); break;
                    case '\\': sb.append('\\'); break;
                    case '/': sb.append('/'); break;
                    case 'b': sb.append('\b'); break;
                    case 'f': sb.append('\f'); break;
                    case 'n': sb.append('\n'); break;
                    case 'r': sb.append('\r'); break;
                    case 't': sb.append('\t'); break;
                    case 'u':
                        if (pos + 4 > text.length()) {
                            throw new IllegalArgumentException("Truncated \\u escape at position " + pos);
                        }
                        sb.append((char) Integer.parseInt(text.substring(pos, pos + 4), 16));
                        pos += 4;
                        break;
                    default:
                        throw new IllegalArgumentException(
                                "Invalid JSON escape '\\" + esc + "' at position " + (pos - 1));
                }
            }
        }

        /**
         * Parse a JSON number.
         *
         * @return the number
         */
        private Object parseNumber() {
            int start = pos;
            if (!atEnd() && (text.charAt(pos) == '-' || text.charAt(pos) == '+')) {
                pos++;
            }
            boolean isDouble = false;
            while (!atEnd()) {
                char c = text.charAt(pos);
                if (c >= '0' && c <= '9') {
                    pos++;
                } else if (c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+') {
                    isDouble = isDouble || c == '.' || c == 'e' || c == 'E';
                    pos++;
                } else {
                    break;
                }
            }
            String literal = text.substring(start, pos);
            if (literal.isEmpty()) {
                throw new IllegalArgumentException("Invalid JSON value at position " + start);
            }
            try {
                return isDouble ? (Object) Double.valueOf(literal) : (Object) Long.valueOf(literal);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("Invalid JSON number '" + literal + "'", e);
            }
        }
    }
}
