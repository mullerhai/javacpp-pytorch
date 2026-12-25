package org.bytedeco.pytorch.llm.transformers.loading;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Safe access to {@code Module.named_parameters()} / {@code state_dict()}.
 *
 * <p><b>Why this class exists.</b> The JavaCPP binding exposes
 * {@code OrderedDict::Item::value()} as a {@code @ByRef Tensor} — i.e. a raw
 * pointer <i>into</i> the C++ dictionary.  {@code named_parameters()} returns
 * the dictionary <b>by value</b>, so it is a C++ temporary: once the Java-side
 * {@link StringTensorDict} is garbage collected the dictionary is destroyed and
 * every previously obtained {@link Tensor} becomes a dangling pointer.  Calling
 * any method on such a tensor (even {@code dim()} or {@code size()}) then
 * crashes the JVM with {@code SIGBUS} — the exact crash we hit in
 * {@code WeightLoader.shapesEqual}.
 *
 * <p>The fix is to <b>keep the dictionary alive</b> for as long as the
 * parameters are in use.  We therefore retain every dictionary we materialise
 * in a process-wide registry; the tensors handed out are the module's real
 * parameter handles (the same {@code TensorImpl} the module holds), which is
 * required for the in-place rebind used by the device-direct load path to
 * actually take effect on the module.
 */
public final class SafeNamedParameters {

    /**
     * Dictionaries kept alive so the {@code @ByRef} tensor pointers they
     * contain stay valid.
     */
    private static final List<StringTensorDict> RETAINED =
            Collections.synchronizedList(new ArrayList<>());

    /** Same, for {@code state_dict()} (an unordered map). */
    private static final List<org.bytedeco.pytorch.StringTensorUMap> RETAINED_MAPS =
            Collections.synchronizedList(new ArrayList<>());

    private SafeNamedParameters() {}

    /**
     * Collect {@code module.named_parameters(recurse=true)} into a Java map.
     *
     * <p>The returned tensors are the module's <b>live parameter handles</b>:
     * mutating them (e.g. {@code set_data}) changes the module's parameters.
     * The underlying C++ dictionary is retained so the handles cannot dangle.
     *
     * @return a possibly empty map (never {@code null})
     */
    public static Map<String, Tensor> collect(org.bytedeco.pytorch.nn.Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;

        try {
            StringTensorDict dict = module.named_parameters(/*recurse=*/true);
            if (dict == null || dict.isNull()) return out;
            // Keep the dictionary alive for the lifetime of the process.
            RETAINED.add(dict);

            long n = dict.size();
            for (long i = 0; i < n; i++) {
                StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = null;
                try {
                    if (item.key() != null) key = item.key().getString();
                } catch (Throwable ignored) {
                }
                if (key == null) continue;

                Tensor val = null;
                try {
                    val = item.value();
                } catch (Throwable ignored) {
                }
                if (val == null || val.isNull()) continue;
                out.put(key, val);
            }
        } catch (Throwable ignored) {
            // Return whatever we collected.
        }
        return out;
    }

    /**
     * Collect {@code module.state_dict()} entries into a Java map, keeping the
     * dictionary alive.
     */
    public static Map<String, Tensor> collectStateDict(org.bytedeco.pytorch.nn.Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            org.bytedeco.pytorch.StringTensorUMap dict = module.state_dict();
            if (dict == null || dict.isNull()) return out;
            RETAINED_MAPS.add(dict);

            org.bytedeco.pytorch.StringTensorUMap.Iterator it = dict.begin();
            org.bytedeco.pytorch.StringTensorUMap.Iterator end = dict.end();
            while (it != null && !it.equals(end)) {
                String key = null;
                try {
                    if (it.first() != null) key = it.first().getString();
                } catch (Throwable ignored) {
                }
                Tensor val = null;
                try {
                    val = it.second();
                } catch (Throwable ignored) {
                }
                if (key != null && val != null && !val.isNull()) {
                    out.put(key, val);
                }
                try {
                    it = it.increment();
                } catch (Throwable ignored) {
                    break;
                }
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    /**
     * Release the retained dictionaries.
     *
     * <p>Only safe once no tensor obtained from {@link #collect} is still in
     * use — otherwise those tensors dangle again.
     */
    public static void releaseAll() {
        RETAINED.clear();
        RETAINED_MAPS.clear();
    }

    /** Number of retained dictionaries (diagnostics). */
    public static int retainedCount() {
        return RETAINED.size();
    }
}
