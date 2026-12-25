package org.bytedeco.pytorch.data.multimodal;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * A collated batch of {@link MultimodalSample}s: every modality is a single
 * rectangular array, with the batch dimension first.
 *
 * <p>Each modality is stored in its natural element type: the text and the
 * other discrete modalities are {@code int[]} (the token ids), the
 * continuous modalities are {@code float[]}. The shape array records the
 * dimensions, with the batch size prepended.</p>
 */
public final class MultimodalBatch {
    private final int batchSize;
    private final Map<String, Object> payloads;
    private final Map<String, int[]> shapes;
    private final Map<String, float[]> masks;

    MultimodalBatch(int batchSize, Map<String, Object> payloads,
                    Map<String, int[]> shapes, Map<String, float[]> masks) {
        this.batchSize = batchSize;
        this.payloads = Collections.unmodifiableMap(new LinkedHashMap<>(payloads));
        this.shapes = Collections.unmodifiableMap(new LinkedHashMap<>(shapes));
        this.masks = Collections.unmodifiableMap(new LinkedHashMap<>(masks));
    }

    /**
     * The number of samples in the batch.
     */
    public int batchSize() {
        return batchSize;
    }

    /**
     * The modalities present in the batch.
     */
    public Set<String> modalities() {
        return payloads.keySet();
    }

    /**
     * Whether the batch carries the given modality.
     */
    public boolean has(String modality) {
        return payloads.containsKey(modality);
    }

    /**
     * The raw payload of the given modality.
     */
    public Object get(String modality) {
        Object v = payloads.get(modality);
        if (v == null) {
            throw new IllegalArgumentException("the batch has no modality '" + modality
                    + "'; it has " + payloads.keySet());
        }
        return v;
    }

    /**
     * The payload of the given modality as a float array.
     */
    public float[] floatArray(String modality) {
        Object v = get(modality);
        if (v instanceof float[]) return (float[]) v;
        if (v instanceof int[]) {
            int[] src = (int[]) v;
            float[] out = new float[src.length];
            for (int i = 0; i < src.length; i++) out[i] = src[i];
            return out;
        }
        throw new IllegalArgumentException("the modality '" + modality + "' is not numeric");
    }

    /**
     * The payload of the given modality as an int array.
     */
    public int[] intArray(String modality) {
        Object v = get(modality);
        if (v instanceof int[]) return (int[]) v;
        if (v instanceof float[]) {
            float[] src = (float[]) v;
            int[] out = new int[src.length];
            for (int i = 0; i < src.length; i++) out[i] = Math.round(src[i]);
            return out;
        }
        throw new IllegalArgumentException("the modality '" + modality + "' is not numeric");
    }

    /**
     * The payload of the given modality as a string.
     */
    public String string(String modality) {
        Object v = get(modality);
        if (v instanceof String) return (String) v;
        throw new IllegalArgumentException("the modality '" + modality + "' is not text");
    }

    /**
     * The shape of the given modality, with the batch size first.
     */
    public int[] shape(String modality) {
        int[] s = shapes.get(modality);
        return s == null ? null : s.clone();
    }

    /**
     * The attention mask of the given modality: 1 for the real elements and
     * 0 for the padding.
     *
     * @return the mask, or {@code null} when the collator did not produce
     *         the masks
     */
    public float[] mask(String modality) {
        float[] m = masks.get(modality);
        return m == null ? null : m.clone();
    }

    /**
     * The number of valid (non-padded) elements per sample, for the given
     * modality.
     *
     * <p>This is what a variable-length consumer needs: the number of real
     * tokens per sample, or the number of real points per point cloud.</p>
     */
    public int[] validCounts(String modality) {
        float[] m = masks.get(modality);
        if (m == null) {
            // Without a mask, fall back to the shape: everything is valid.
            int[] s = shapes.get(modality);
            if (s == null || s.length < 2) {
                int[] c = new int[batchSize];
                java.util.Arrays.fill(c, 1);
                return c;
            }
            int[] c = new int[batchSize];
            java.util.Arrays.fill(c, s[1]);
            return c;
        }
        int[] counts = new int[batchSize];
        int[] s = shapes.get(modality);
        int per = s != null && s.length >= 2 ? s[1] : 1;
        for (int i = 0; i < batchSize; i++) {
            int n = 0;
            for (int k = 0; k < per; k++) {
                if (m[i * per + k] > 0f) n++;
            }
            counts[i] = n;
        }
        return counts;
    }

    /**
     * The batch as a map of the modality payloads.
     */
    public Map<String, Object> asMap() {
        return payloads;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("MultimodalBatch[batch=").append(batchSize);
        for (Map.Entry<String, int[]> e : shapes.entrySet()) {
            sb.append(", ").append(e.getKey()).append('=');
            sb.append(java.util.Arrays.toString(e.getValue()));
        }
        return sb.append(']').toString();
    }
}
