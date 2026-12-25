/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Herve Guillemet, Samuel Audet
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
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.global.torch;

/**
 * Python-style tensor indexing DSL: {@code ":"}, {@code "1:3:2"}, {@code "..."},
 * integers, boolean masks, and integer tensors, combined with commas.
 *
 * <pre>{@code
 * Tensor y = t.get(":", "1:4");          // t[:, 1:4]
 * Tensor z = t.get(-1, "...");           // t[-1, ...]
 * Tensor w = t.get(":, :3").cpu();       // t[:, :3].cpu()
 * t.put(0.0f, ":", 0);                   // t[:, 0] = 0.0
 * }</pre>
 *
 * <p>All indexing is delegated to libtorch's {@code at::indexing::get_item} /
 * {@code at::indexing::set_item}, so semantics (negative indices, ellipsis,
 * advanced indexing, autograd) match Python PyTorch exactly.</p>
 */
public final class PyIndex {
    private PyIndex() {}

    /** Sentinel for {@code None} / {@code np.newaxis} (insert a singleton dim). */
    public static final Object NONE = new Object() {
        @Override public String toString() { return "None"; }
    };
    /** Sentinel for {@code ...} (Ellipsis). */
    public static final Object ELLIPSIS = new Object() {
        @Override public String toString() { return "..."; }
    };

    /** Slice descriptor, e.g. {@code PyIndex.slice(1, 5, 2)} == {@code 1:5:2}. */
    public static final class Slice {
        public final Long start, stop, step;
        public Slice(Long start, Long stop, Long step) {
            this.start = start; this.stop = stop; this.step = step;
        }
        @Override public String toString() {
            return (start == null ? "" : start) + ":" + (stop == null ? "" : stop)
                 + (step == null ? "" : ":" + step);
        }
    }

    public static Slice slice(long start, long stop) { return new Slice(start, stop, null); }
    public static Slice slice(long start, long stop, long step) { return new Slice(start, stop, step); }
    public static Slice slice(Long start, Long stop, Long step) { return new Slice(start, stop, step); }

    /**
     * Parse a Python slice string: {@code ":"}, {@code "1:"}, {@code ":5"},
     * {@code "::2"}, {@code "-3:-1:2"}, etc.
     */
    public static Slice parseSlice(String spec) {
        String s = spec.trim();
        if (s.isEmpty() || s.equals(":")) return new Slice(null, null, null);
        String[] parts = s.split(":", -1);
        if (parts.length < 2 || parts.length > 3) {
            throw new IllegalArgumentException("Invalid slice: '" + spec + "'");
        }
        return new Slice(parseLong(parts[0]), parseLong(parts[1]),
                parts.length == 3 ? parseLong(parts[2]) : null);
    }

    private static Long parseLong(String s) {
        s = s.trim();
        return s.isEmpty() ? null : Long.valueOf(s);
    }

    /**
     * Convert one Python-style index item into a libtorch {@link TensorIndex}.
     * Accepts: {@link Number}, {@link Boolean}, {@link Slice}, {@link String}
     * (slice or {@code "..."}), {@link #ELLIPSIS}, {@link #NONE}, {@link Tensor}
     * (integer or boolean index tensor), or {@code null} (none).
     */
    public static TensorIndex toTensorIndex(Object item) {
        if (item == null || item == NONE) {
            return torch.pytorch_tensor_index_none();
        }
        if (item == ELLIPSIS || (item instanceof String s && s.trim().equals("..."))) {
            return new TensorIndex("...");
        }
        if (item instanceof TensorIndex ti) return ti;
        if (item instanceof Slice sl) return makeSlice(sl.start, sl.stop, sl.step);
        if (item instanceof String s) {
            String t = s.trim();
            if (t.equals("None")) return torch.pytorch_tensor_index_none();
            if (t.equals("...")) return new TensorIndex("...");
            if (t.contains(":")) {
                Slice sl = parseSlice(t);
                return makeSlice(sl.start, sl.stop, sl.step);
            }
            // A plain numeric string is an integer index (e.g. "-1").
            return new TensorIndex(Long.parseLong(t));
        }
        if (item instanceof Number n) return new TensorIndex(n.longValue());
        if (item instanceof Tensor t) return new TensorIndex(t);
        throw new IllegalArgumentException("Unsupported index type: " + item.getClass().getName());
    }

    private static TensorIndex makeSlice(Long start, Long stop, Long step) {
        SymIntOptional so = start == null ? new SymIntOptional() : new SymIntOptional(new SymInt(start));
        SymIntOptional eo = stop == null ? new SymIntOptional() : new SymIntOptional(new SymInt(stop));
        SymIntOptional po = step == null ? new SymIntOptional() : new SymIntOptional(new SymInt(step));
        return new TensorIndex(new org.bytedeco.pytorch.Slice(so, eo, po));
    }

    /** Split a Python-style multi-dimensional index expression like {@code ":, 1:4, -1"}. */
    public static String[] split(String expr) {
        String[] raw = expr.split(",", -1);
        String[] out = new String[raw.length];
        for (int i = 0; i < raw.length; i++) out[i] = raw[i].trim();
        return out;
    }

    /** Expand a single {@code String} argument into comma-separated index items. */
    private static Object[] expand(Object... items) {
        if (items.length != 1 || !(items[0] instanceof String s)) return items;
        if (!s.contains(",")) return items;
        return split(s);
    }

    /** Build a {@link TensorIndexVector} for a sequence of Python index items. */
    public static TensorIndexVector toIndices(Object... items) {
        Object[] expanded = expand(items);
        TensorIndexVector vec = new TensorIndexVector(expanded.length);
        for (int i = 0; i < expanded.length; i++) {
            vec.put(i, toTensorIndex(expanded[i]));
        }
        return vec;
    }

    /** {@code tensor[items]} via libtorch {@code at::indexing::get_item}. */
    public static Tensor get(Tensor self, Object... items) {
        TensorIndexVector indices = toIndices(items);
        return torch.get_item(self, indices);
    }

    /** {@code tensor[items] = value} via libtorch {@code at::indexing::set_item}. */
    public static void set(Tensor self, Tensor value, Object... items) {
        TensorIndexVector indices = toIndices(items);
        TensorIndexVector idxCopy = new TensorIndexVector(expandedLen(indices));
        for (long i = 0; i < idxCopy.size(); i++) idxCopy.put(i, indices.get(i));
        self.index_put_(idxCopy, value);
    }

    private static long expandedLen(TensorIndexVector v) { return v.size(); }

    /** {@code tensor[items] = scalar} (dtype/device inherited from {@code self}). */
    public static void set(Tensor self, Number value, Object... items) {
        try (PointerScope scope = new PointerScope()) {
            Tensor rhs = torch.scalar_tensor(new Scalar(value.doubleValue()),
                    new ScalarTypeOptional(self.scalar_type()),
                    new LayoutOptional(), new DeviceOptional(self.device()), new BoolOptional());
            set(self, rhs, items);
        }
    }
}
