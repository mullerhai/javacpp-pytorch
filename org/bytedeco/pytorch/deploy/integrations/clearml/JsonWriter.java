/*
 * Decompiled with CFR 0.152.
 */
package org.bytedeco.pytorch.deploy.integrations.clearml;

import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;

final class JsonWriter {
    private JsonWriter() {
    }

    static String write(Object v) {
        StringBuilder sb = new StringBuilder();
        JsonWriter.writeValue(sb, v);
        return sb.toString();
    }

    static void writeValue(StringBuilder sb, Object v) {
        if (v == null) {
            sb.append("null");
        } else if (v instanceof Boolean) {
            sb.append(v.toString());
        } else if (v instanceof Number) {
            sb.append(v.toString());
        } else if (v instanceof CharSequence) {
            JsonWriter.writeString(sb, v.toString());
        } else if (v instanceof Map) {
            JsonWriter.writeObject(sb, (Map)v);
        } else if (v instanceof List) {
            JsonWriter.writeArray(sb, (List)v);
        } else if (v instanceof Object[]) {
            JsonWriter.writeArray(sb, Arrays.asList((Object[])v));
        } else {
            JsonWriter.writeString(sb, v.toString());
        }
    }

    static void writeObject(StringBuilder sb, Map<String, Object> obj) {
        sb.append('{');
        boolean first = true;
        for (Map.Entry<String, Object> e : obj.entrySet()) {
            if (!first) {
                sb.append(',');
            }
            first = false;
            JsonWriter.writeString(sb, e.getKey());
            sb.append(':');
            JsonWriter.writeValue(sb, e.getValue());
        }
        sb.append('}');
    }

    static void writeArray(StringBuilder sb, List<Object> arr) {
        sb.append('[');
        boolean first = true;
        for (Object x : arr) {
            if (!first) {
                sb.append(',');
            }
            first = false;
            JsonWriter.writeValue(sb, x);
        }
        sb.append(']');
    }

    static void writeString(StringBuilder sb, String s) {
        sb.append('\"');
        block9: for (int i = 0; i < s.length(); ++i) {
            char c = s.charAt(i);
            switch (c) {
                case '\"': {
                    sb.append("\\\"");
                    continue block9;
                }
                case '\\': {
                    sb.append("\\\\");
                    continue block9;
                }
                case '\n': {
                    sb.append("\\n");
                    continue block9;
                }
                case '\r': {
                    sb.append("\\r");
                    continue block9;
                }
                case '\t': {
                    sb.append("\\t");
                    continue block9;
                }
                case '\b': {
                    sb.append("\\b");
                    continue block9;
                }
                case '\f': {
                    sb.append("\\f");
                    continue block9;
                }
                default: {
                    if (c < ' ') {
                        sb.append(String.format(Locale.ROOT, "\\u%04x", (int)c));
                        continue block9;
                    }
                    sb.append(c);
                }
            }
        }
        sb.append('\"');
    }
}
