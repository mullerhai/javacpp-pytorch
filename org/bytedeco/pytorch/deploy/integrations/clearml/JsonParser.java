/*
 * Decompiled with CFR 0.152.
 */
package org.bytedeco.pytorch.deploy.integrations.clearml;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

final class JsonParser {
    private final String src;
    private int pos;

    private JsonParser(String src) {
        this.src = src;
    }

    static Map<String, Object> parseObject(String s) {
        JsonParser p = new JsonParser(s == null ? "" : s);
        p.skipWs();
        Object v = p.parseValue();
        if (!(v instanceof Map)) {
            throw new IllegalArgumentException("expected JSON object");
        }
        Map m = (Map)v;
        return m;
    }

    private Object parseValue() {
        this.skipWs();
        if (this.pos >= this.src.length()) {
            return null;
        }
        char c = this.src.charAt(this.pos);
        if (c == '{') {
            return this.parseObj();
        }
        if (c == '[') {
            return this.parseArr();
        }
        if (c == '\"') {
            return this.parseString();
        }
        if (c == 't' || c == 'f') {
            return this.parseBoolean();
        }
        if (c == 'n') {
            return this.parseNull();
        }
        return this.parseNumber();
    }

    private Map<String, Object> parseObj() {
        char c;
        LinkedHashMap<String, Object> m = new LinkedHashMap<String, Object>();
        this.expect('{');
        this.skipWs();
        if (this.peek() == '}') {
            ++this.pos;
            return m;
        }
        while (true) {
            this.skipWs();
            String key = this.parseString();
            this.skipWs();
            this.expect(':');
            Object v = this.parseValue();
            m.put(key, v);
            this.skipWs();
            c = this.peek();
            if (c != ',') break;
            ++this.pos;
        }
        if (c == '}') {
            ++this.pos;
            return m;
        }
        throw new IllegalArgumentException("unexpected '" + c + "' at " + this.pos);
    }

    private List<Object> parseArr() {
        char c;
        ArrayList<Object> arr = new ArrayList<Object>();
        this.expect('[');
        this.skipWs();
        if (this.peek() == ']') {
            ++this.pos;
            return arr;
        }
        while (true) {
            arr.add(this.parseValue());
            this.skipWs();
            c = this.peek();
            if (c != ',') break;
            ++this.pos;
        }
        if (c == ']') {
            ++this.pos;
            return arr;
        }
        throw new IllegalArgumentException("unexpected '" + c + "' at " + this.pos);
    }

    private String parseString() {
        this.expect('\"');
        StringBuilder sb = new StringBuilder();
        while (this.pos < this.src.length()) {
            char c;
            if ((c = this.src.charAt(this.pos++)) == '\"') {
                return sb.toString();
            }
            if (c == '\\' && this.pos < this.src.length()) {
                char e = this.src.charAt(this.pos++);
                switch (e) {
                    case '\"': {
                        sb.append('\"');
                        break;
                    }
                    case '\\': {
                        sb.append('\\');
                        break;
                    }
                    case '/': {
                        sb.append('/');
                        break;
                    }
                    case 'n': {
                        sb.append('\n');
                        break;
                    }
                    case 'r': {
                        sb.append('\r');
                        break;
                    }
                    case 't': {
                        sb.append('\t');
                        break;
                    }
                    case 'b': {
                        sb.append('\b');
                        break;
                    }
                    case 'f': {
                        sb.append('\f');
                        break;
                    }
                    case 'u': {
                        if (this.pos + 4 > this.src.length()) {
                            throw new IllegalArgumentException("bad \\u escape");
                        }
                        sb.append((char)Integer.parseInt(this.src.substring(this.pos, this.pos + 4), 16));
                        this.pos += 4;
                        break;
                    }
                    default: {
                        sb.append(e);
                        break;
                    }
                }
                continue;
            }
            sb.append(c);
        }
        throw new IllegalArgumentException("unterminated string");
    }

    private Boolean parseBoolean() {
        if (this.src.startsWith("true", this.pos)) {
            this.pos += 4;
            return Boolean.TRUE;
        }
        if (this.src.startsWith("false", this.pos)) {
            this.pos += 5;
            return Boolean.FALSE;
        }
        throw new IllegalArgumentException("expected boolean at " + this.pos);
    }

    private Object parseNull() {
        if (this.src.startsWith("null", this.pos)) {
            this.pos += 4;
            return null;
        }
        throw new IllegalArgumentException("expected null at " + this.pos);
    }

    private Number parseNumber() {
        char c;
        int start = this.pos++;
        if (this.peek() == '-') {
            // empty if block
        }
        while (this.pos < this.src.length() && ((c = this.src.charAt(this.pos)) >= '0' && c <= '9' || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-')) {
            ++this.pos;
        }
        String s = this.src.substring(start, this.pos);
        if (s.contains(".") || s.contains("e") || s.contains("E")) {
            return Double.parseDouble(s);
        }
        return Long.parseLong(s);
    }

    private void expect(char c) {
        this.skipWs();
        if (this.pos >= this.src.length() || this.src.charAt(this.pos) != c) {
            throw new IllegalArgumentException("expected '" + c + "' at " + this.pos);
        }
        ++this.pos;
    }

    private char peek() {
        return this.pos < this.src.length() ? this.src.charAt(this.pos) : (char)'\u0000';
    }

    private void skipWs() {
        char c;
        while (this.pos < this.src.length() && ((c = this.src.charAt(this.pos)) == ' ' || c == '\n' || c == '\r' || c == '\t')) {
            ++this.pos;
        }
    }
}
