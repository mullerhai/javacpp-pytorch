package org.bytedeco.pytorch.data.multimodal;
import org.bytedeco.pytorch.data.*;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * An immutable, multimodal sample: a keyed bundle of per-modality payloads
 * that belong to the same observation.
 *
 * <h2>Design</h2>
 * <p>A sample is the unit that a multimodal dataloader produces. Each
 * modality is stored under a name ({@code "image"}, {@code "audio"},
 * {@code "text"}, {@code "pointcloud"}, ...) together with its payload. The
 * payload is a {@code float[]} for the continuous modalities (the pixel
 * buffer, the waveform, the point coordinates), an {@code int[]} for the
 * discrete ones (the token ids) and a {@code String} for the text.</p>
 *
 * <p>The shape information travels with the payload, because the collator
 * needs it to pad a batch: an image of 224&times;224&times;3 and one of
 * 256&times;256&times;3 must be padded to the same size, and the modality
 * alone does not say how big the buffer is.</p>
 *
 * <h2>Example</h2>
 * <pre>
 *   MultimodalSample sample = MultimodalSample.builder()
 *       .add("image", image.data, new int[]{image.height, image.width, image.channels})
 *       .add("text", "a robot arm", null)
 *       .build();
 *
 *   float[] tokens = sample.floatArray("image");
 *   int[] shape = sample.shape("image");
 * </pre>
 */
public final class MultimodalSample {
    /** The payload of a text modality. */
    private final Map<String, Object> payloads;
    /** The shape of each modality. */
    private final Map<String, int[]> shapes;
    /** The metadata of the sample. */
    private final Map<String, Object> metadata;

    private MultimodalSample(Map<String, Object> payloads,
                             Map<String, int[]> shapes,
                             Map<String, Object> metadata) {
        this.payloads = Collections.unmodifiableMap(payloads);
        this.shapes = Collections.unmodifiableMap(shapes);
        this.metadata = Collections.unmodifiableMap(metadata);
    }

    /**
     * Start building a sample.
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Build a sample with a single float modality.
     *
     * @param modality the modality name
     * @param data     the payload
     * @param shape    the shape, which may be {@code null}
     */
    public static MultimodalSample of(String modality, float[] data, int[] shape) {
        return builder().add(modality, data, shape).build();
    }

    /**
     * The modality names present in this sample.
     */
    public java.util.Set<String> modalities() {
        return payloads.keySet();
    }

    /**
     * Whether the sample carries the given modality.
     */
    public boolean has(String modality) {
        return payloads.containsKey(modality);
    }

    /**
     * The raw payload of the given modality.
     *
     * @throws IllegalArgumentException when the modality is absent
     */
    public Object get(String modality) {
        Object v = payloads.get(modality);
        if (v == null) {
            throw new IllegalArgumentException("the sample has no modality '" + modality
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
     * The shape of the given modality, or {@code null} when it has none.
     */
    public int[] shape(String modality) {
        int[] s = shapes.get(modality);
        return s == null ? null : s.clone();
    }

    /**
     * The metadata of the sample.
     */
    public Map<String, Object> metadata() {
        return metadata;
    }

    /**
     * The metadata value for the given key.
     */
    public Object meta(String key) {
        return metadata.get(key);
    }

    /**
     * A copy of this sample with the given metadata entry added.
     */
    public MultimodalSample withMeta(String key, Object value) {
        Map<String, Object> meta = new LinkedHashMap<>(metadata);
        meta.put(key, value);
        return new MultimodalSample(payloads, shapes, meta);
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("MultimodalSample[");
        boolean first = true;
        for (Map.Entry<String, Object> e : payloads.entrySet()) {
            if (!first) sb.append(", ");
            first = false;
            sb.append(e.getKey()).append('=');
            Object v = e.getValue();
            if (v instanceof float[]) sb.append("float[").append(((float[]) v).length).append(']');
            else if (v instanceof int[]) sb.append("int[").append(((int[]) v).length).append(']');
            else sb.append(v);
            int[] s = shapes.get(e.getKey());
            if (s != null) sb.append(Arrays.toString(s));
        }
        return sb.append(']').toString();
    }

    /**
     * The builder of a {@link MultimodalSample}.
     */
    public static final class Builder {
        private final Map<String, Object> payloads = new LinkedHashMap<>();
        private final Map<String, int[]> shapes = new LinkedHashMap<>();
        private final Map<String, Object> metadata = new LinkedHashMap<>();

        /**
         * Add a numeric modality.
         *
         * @param modality the modality name
         * @param data     the payload
         * @param shape    the shape, which may be {@code null}
         */
        public Builder add(String modality, float[] data, int[] shape) {
            payloads.put(modality, data);
            if (shape != null) shapes.put(modality, shape.clone());
            return this;
        }

        /**
         * Add a discrete numeric modality, such as the token ids.
         */
        public Builder add(String modality, int[] data, int[] shape) {
            payloads.put(modality, data);
            if (shape != null) shapes.put(modality, shape.clone());
            return this;
        }

        /**
         * Add a text modality.
         */
        public Builder add(String modality, String text) {
            payloads.put(modality, text);
            return this;
        }

        /**
         * Add a modality with an arbitrary payload.
         */
        public Builder add(String modality, Object payload) {
            payloads.put(modality, payload);
            return this;
        }

        /**
         * Attach a metadata entry.
         */
        public Builder meta(String key, Object value) {
            metadata.put(key, value);
            return this;
        }

        /**
         * Build the sample.
         */
        public MultimodalSample build() {
            return new MultimodalSample(new LinkedHashMap<>(payloads),
                    new LinkedHashMap<>(shapes), new LinkedHashMap<>(metadata));
        }
    }
}
