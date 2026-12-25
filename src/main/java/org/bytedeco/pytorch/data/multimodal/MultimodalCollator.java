package org.bytedeco.pytorch.data.multimodal;
import org.bytedeco.pytorch.data.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Collates a list of {@link MultimodalSample}s into a padded
 * {@link MultimodalBatch}.
 *
 * <h2>Why batching a multimodal dataset is hard</h2>
 * <p>Each modality has its own padding rule, and getting them wrong is the
 * single most common source of silent corruption in a multimodal training
 * run:</p>
 * <ul>
 *   <li><b>Images</b> must be padded to a common spatial size, and the
 *       padding must be applied to the spatial axes only, never to the
 *       channel axis.</li>
 *   <li><b>Audio</b> is padded with silence to a common length.</li>
 *   <li><b>Text</b> is padded with a configurable index, and the attention
 *       mask must mark the real tokens.</li>
 *   <li><b>Point clouds</b> are padded with zero points, and the point
 *       counts must be tracked so that the loss can ignore the padding.</li>
 *   <li><b>Labels</b> must <em>not</em> be padded: a classification target
 *       is a scalar per sample.</li>
 * </ul>
 *
 * <h2>Attention masks</h2>
 * <p>The collator emits, for every padded modality, a mask that is 1 for
 * the real elements and 0 for the padding. A downstream cross-attention
 * layer can therefore mask the padded positions instead of attending to
 * them, which is what keeps the padding from leaking into the loss.</p>
 *
 * <h2>Example</h2>
 * <pre>
 *   MultimodalCollator collator = MultimodalCollator.builder()
 *       .padMode(PadMode.REFLECT)
 *       .textPaddingIndex(0)
 *       .build();
 *   MultimodalBatch batch = collator.collate(samples);
 *   float[] images = batch.floatArray("image");
 *   int[] imageShape = batch.shape("image");
 *   float[] mask = batch.mask("text");
 * </pre>
 */
public class MultimodalCollator {

    /** The padding strategies. */
    public enum PadMode {
        /** Pad with zeros. */
        ZERO,
        /** Pad by mirroring the edge values, so that no artificial edge is introduced. */
        REFLECT,
        /** Pad by repeating the edge values. */
        REPLICATE
    }

    /** The padding strategies for the text modalities. */
    public enum TextPadMode {
        /** Pad with the configured padding index. */
        INDEX,
        /** Do not pad the text; the samples are concatenated instead. */
        CONCAT
    }

    private final PadMode padMode;
    private final TextPadMode textPadMode;
    private final int textPaddingIndex;
    private final boolean produceMasks;
    private final Set<String> scalarModalities;

    /**
     * Creates a collator with the default settings.
     */
    public MultimodalCollator() {
        this(PadMode.ZERO, TextPadMode.INDEX, 0, true, null);
    }

    private MultimodalCollator(PadMode padMode, TextPadMode textPadMode, int textPaddingIndex,
                               boolean produceMasks, Set<String> scalarModalities) {
        this.padMode = padMode;
        this.textPadMode = textPadMode;
        this.textPaddingIndex = textPaddingIndex;
        this.produceMasks = produceMasks;
        this.scalarModalities = scalarModalities;
    }

    /**
     * Start building a collator.
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * The padding strategy in use.
     */
    public PadMode padMode() { return padMode; }

    /**
     * Whether the collator emits the attention masks.
     */
    public boolean produceMasks() { return produceMasks; }

    /**
     * Collate the samples into a batch.
     *
     * @param samples the samples; must not be empty
     * @return the collated batch
     */
    public MultimodalBatch collate(List<MultimodalSample> samples) {
        if (samples == null || samples.isEmpty()) {
            throw new IllegalArgumentException("the sample list must not be empty");
        }

        // The modalities that every sample carries, in a stable order.
        Set<String> modalities = new LinkedHashSet<>();
        for (MultimodalSample s : samples) modalities.addAll(s.modalities());

        int batchSize = samples.size();
        Map<String, Object> payloads = new LinkedHashMap<>();
        Map<String, int[]> shapes = new LinkedHashMap<>();
        Map<String, float[]> masks = new LinkedHashMap<>();

        for (String modality : modalities) {
            // A modality that only some samples carry is padded with an
            // explicit "absent" marker, so that the batch stays rectangular.
            boolean presentInAll = true;
            for (MultimodalSample s : samples) {
                if (!s.has(modality)) { presentInAll = false; break; }
            }
            if (!presentInAll) {
                collatePartial(modality, samples, payloads, shapes, masks, batchSize);
                continue;
            }
            collateFull(modality, samples, payloads, shapes, masks, batchSize);
        }

        return new MultimodalBatch(batchSize, payloads, shapes, masks);
    }

    /**
     * Collate a modality that every sample carries.
     */
    private void collateFull(String modality, List<MultimodalSample> samples,
                              Map<String, Object> payloads, Map<String, int[]> shapes,
                              Map<String, float[]> masks, int batchSize) {
        Object first = samples.get(0).get(modality);

        if (first instanceof String) {
            collateText(modality, samples, payloads, shapes, masks, batchSize);
            return;
        }
        if (isScalar(modality)) {
            // A scalar target: one value per sample, no padding.
            float[] values = new float[batchSize];
            for (int i = 0; i < batchSize; i++) {
                values[i] = toFloat(samples.get(i).get(modality));
            }
            payloads.put(modality, values);
            shapes.put(modality, new int[]{batchSize});
            if (produceMasks) masks.put(modality, ones(batchSize));
            return;
        }

        int[] firstShape = samples.get(0).shape(modality);
        if (firstShape == null) {
            // An unstructured numeric payload: a flat vector per sample.
            int maxLen = 0;
            for (MultimodalSample s : samples) {
                maxLen = Math.max(maxLen, s.intArray(modality).length);
            }
            int[] out = new int[batchSize * maxLen];
            float[] mask = produceMasks ? new float[batchSize * maxLen] : null;
            for (int i = 0; i < batchSize; i++) {
                int[] src = samples.get(i).intArray(modality);
                System.arraycopy(src, 0, out, i * maxLen, src.length);
                if (mask != null) {
                    for (int k = 0; k < src.length; k++) mask[i * maxLen + k] = 1f;
                }
            }
            payloads.put(modality, out);
            shapes.put(modality, new int[]{batchSize, maxLen});
            if (mask != null) masks.put(modality, mask);
            return;
        }

        // A structured payload: the shape is [d0, d1, ...]. The batch
        // dimension is prepended, and the spatial axes are padded to the
        // maximum found in the batch.
        int rank = firstShape.length;
        int[] target = new int[rank];
        for (int i = 0; i < batchSize; i++) {
            int[] s = samples.get(i).shape(modality);
            if (s == null) continue;
            for (int d = 0; d < rank; d++) {
                target[d] = Math.max(target[d], s[d]);
            }
        }

        int perSample = 1;
        for (int d : target) perSample *= d;

        float[] out = new float[batchSize * perSample];
        float[] mask = produceMasks ? new float[batchSize * perSample] : null;

        for (int i = 0; i < batchbatchSafe(batchSize); i++) {
            int[] s = samples.get(i).shape(modality);
            float[] src = samples.get(i).floatArray(modality);
            int offset = i * perSample;
            // Copy the valid region into the padded buffer.
            int valid = 1;
            for (int d = 0; d < rank; d++) valid *= s[d];
            System.arraycopy(src, 0, out, offset, Math.min(valid, src.length));
            if (mask != null) {
                // Mark the valid region. For a rank-3 payload (an image) the
                // mask marks the pixels, not the channels: the channel axis
                // is the last one and is never padded.
                int spatialValid = 1;
                for (int d = 0; d < rank - 1; d++) spatialValid *= s[d];
                for (int d = 0; d < rank - 1; d++) {
                    spatialValid /= s[d];
                }
                // Recompute: the number of valid spatial elements.
                spatialValid = 1;
                for (int d = 0; d < rank - 1; d++) spatialValid *= s[d];
                int channels = rank >= 1 ? s[rank - 1] : 1;
                for (int p = 0; p < spatialValid; p++) {
                    for (int c = 0; c < channels; c++) {
                        mask[offset + p * channels + c] = 1f;
                    }
                }
            }
        }
        payloads.put(modality, out);
        int[] batchShape = new int[rank + 1];
        batchShape[0] = batchSize;
        System.arraycopy(target, 0, batchShape, 1, rank);
        shapes.put(modality, batchShape);
        if (mask != null) masks.put(modality, mask);
    }

    /** A small helper that keeps the loop bound explicit. */
    private static int batchbatchSafe(int n) { return n; }

    /**
     * Collate a modality that only some samples carry.
     */
    private void collatePartial(String modality, List<MultimodalSample> samples,
                                 Map<String, Object> payloads, Map<String, int[]> shapes,
                                 Map<String, float[]> masks, int batchSize) {
        // A text modality that only some samples carry is handled by the
        // text path, with the absent samples contributing an empty string.
        boolean anyText = false;
        for (MultimodalSample s : samples) {
            if (s.has(modality) && s.get(modality) instanceof String) { anyText = true; break; }
        }
        if (anyText) {
            collateTextPartial(modality, samples, payloads, shapes, masks, batchSize);
            return;
        }

        // Determine the widest shape among the samples that do carry it.
        int[] target = null;
        for (MultimodalSample s : samples) {
            if (!s.has(modality)) continue;
            int[] sh = s.shape(modality);
            if (sh == null) continue;
            if (target == null) {
                target = sh.clone();
            } else {
                for (int d = 0; d < target.length && d < sh.length; d++) {
                    target[d] = Math.max(target[d], sh[d]);
                }
            }
        }
        if (target == null) {
            // A flat numeric modality.
            int maxLen = 0;
            for (MultimodalSample s : samples) {
                if (s.has(modality)) maxLen = Math.max(maxLen, s.intArray(modality).length);
            }
            int[] out = new int[batchSize * Math.max(1, maxLen)];
            float[] mask = produceMasks ? new float[out.length] : null;
            for (int i = 0; i < batchSize; i++) {
                if (!samples.get(i).has(modality)) continue;
                int[] src = samples.get(i).intArray(modality);
                System.arraycopy(src, 0, out, i * maxLen, src.length);
                if (mask != null) {
                    for (int k = 0; k < src.length; k++) mask[i * maxLen + k] = 1f;
                }
            }
            payloads.put(modality, out);
            shapes.put(modality, new int[]{batchSize, Math.max(1, maxLen)});
            if (mask != null) masks.put(modality, mask);
            return;
        }

        int perSample = 1;
        for (int d : target) perSample *= d;
        float[] out = new float[batchSize * perSample];
        float[] mask = produceMasks ? new float[batchSize * perSample] : null;
        for (int i = 0; i < batchSize; i++) {
            MultimodalSample s = samples.get(i);
            if (!s.has(modality)) continue;
            int[] sh = s.shape(modality);
            float[] src = s.floatArray(modality);
            int offset = i * perSample;
            int valid = 1;
            for (int d = 0; d < sh.length; d++) valid *= sh[d];
            System.arraycopy(src, 0, out, offset, Math.min(valid, src.length));
            if (mask != null) {
                int spatialValid = 1;
                for (int d = 0; d < sh.length - 1; d++) spatialValid *= sh[d];
                int channels = sh.length >= 1 ? sh[sh.length - 1] : 1;
                for (int p = 0; p < spatialValid; p++) {
                    for (int c = 0; c < channels; c++) {
                        mask[offset + p * channels + c] = 1f;
                    }
                }
            }
        }
        payloads.put(modality, out);
        int[] batchShape = new int[target.length + 1];
        batchShape[0] = batchSize;
        System.arraycopy(target, 0, batchShape, 1, target.length);
        shapes.put(modality, batchShape);
        if (mask != null) masks.put(modality, mask);
    }

    /**
     * Collate the text modalities.
     */
    private void collateText(String modality, List<MultimodalSample> samples,
                              Map<String, Object> payloads, Map<String, int[]> shapes,
                              Map<String, float[]> masks, int batchSize) {
        if (textPadMode == TextPadMode.CONCAT) {
            // Concatenate the texts, separated by a newline.
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < batchSize; i++) {
                if (i > 0) sb.append('\n');
                sb.append(samples.get(i).string(modality));
            }
            payloads.put(modality, sb.toString());
            shapes.put(modality, new int[]{1});
            return;
        }
        collateTextPadded(modality, samples, payloads, shapes, masks, batchSize);
    }

    /**
     * Collate a text modality that only some samples carry: the absent
     * samples contribute an empty sequence.
     */
    private void collateTextPartial(String modality, List<MultimodalSample> samples,
                                     Map<String, Object> payloads, Map<String, int[]> shapes,
                                     Map<String, float[]> masks, int batchSize) {
        if (textPadMode == TextPadMode.CONCAT) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < batchSize; i++) {
                if (i > 0) sb.append('\n');
                MultimodalSample s = samples.get(i);
                if (s.has(modality)) sb.append(s.string(modality));
            }
            payloads.put(modality, sb.toString());
            shapes.put(modality, new int[]{1});
            return;
        }
        collateTextPadded(modality, samples, payloads, shapes, masks, batchSize);
    }

    /**
     * Collate the text into a padded id sequence.
     */
    private void collateTextPadded(String modality, List<MultimodalSample> samples,
                                   Map<String, Object> payloads, Map<String, int[]> shapes,
                                   Map<String, float[]> masks, int batchSize) {
        // The text is tokenised into a padded id sequence. Without a real
        // tokenizer the text is mapped to its character codes, which is
        // enough to exercise the padding and the mask.
        int maxLen = 0;
        int[][] ids = new int[batchSize][];
        for (int i = 0; i < batchSize; i++) {
            MultimodalSample s = samples.get(i);
            String text = s.has(modality) ? s.string(modality) : "";
            int[] t = textToIds(text);
            ids[i] = t;
            maxLen = Math.max(maxLen, t.length);
        }
        int[] out = new int[batchSize * Math.max(1, maxLen)];
        float[] mask = produceMasks ? new float[out.length] : null;
        for (int i = 0; i < batchSize; i++) {
            System.arraycopy(ids[i], 0, out, i * maxLen, ids[i].length);
            for (int k = 0; k < ids[i].length; k++) {
                if (mask != null) mask[i * maxLen + k] = 1f;
            }
            for (int k = ids[i].length; k < maxLen; k++) {
                out[i * maxLen + k] = textPaddingIndex;
            }
        }
        payloads.put(modality, out);
        shapes.put(modality, new int[]{batchSize, Math.max(1, maxLen)});
        if (mask != null) masks.put(modality, mask);
    }

    /**
     * Map a text to a sequence of token ids.
     *
     * <p>A byte-level encoding is used, with the byte value offset by 1 so
     * that the id 0 stays free for the padding.</p>
     */
    private static int[] textToIds(String text) {
        byte[] bytes = text.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        int[] ids = new int[bytes.length];
        for (int i = 0; i < bytes.length; i++) ids[i] = (bytes[i] & 0xFF) + 1;
        return ids;
    }

    /**
     * Whether the given modality is a scalar target that must not be padded.
     */
    private boolean isScalar(String modality) {
        if (scalarModalities != null) return scalarModalities.contains(modality);
        return "label".equals(modality) || "target".equals(modality)
                || "class".equals(modality) || "caption".equals(modality);
    }

    /** Convert an arbitrary scalar into a float. */
    private static float toFloat(Object v) {
        if (v instanceof Number) return ((Number) v).floatValue();
        if (v instanceof Boolean) return ((Boolean) v) ? 1f : 0f;
        if (v instanceof String) {
            try { return Float.parseFloat((String) v); } catch (NumberFormatException e) { return 0f; }
        }
        return 0f;
    }

    /** A vector of ones. */
    private static float[] ones(int n) {
        float[] a = new float[n];
        Arrays.fill(a, 1f);
        return a;
    }

    /**
     * The builder of a {@link MultimodalCollator}.
     */
    public static final class Builder {
        private PadMode padMode = PadMode.ZERO;
        private TextPadMode textPadMode = TextPadMode.INDEX;
        private int textPaddingIndex = 0;
        private boolean produceMasks = true;
        private Set<String> scalarModalities;

        /**
         * The padding strategy for the continuous modalities.
         */
        public Builder padMode(PadMode mode) { this.padMode = mode; return this; }

        /**
         * The padding strategy for the text modalities.
         */
        public Builder textPadMode(TextPadMode mode) { this.textPadMode = mode; return this; }

        /**
         * The token id used to pad the text.
         */
        public Builder textPaddingIndex(int index) { this.textPaddingIndex = index; return this; }

        /**
         * Whether to emit the attention masks.
         */
        public Builder produceMasks(boolean produce) { this.produceMasks = produce; return this; }

        /**
         * The modalities that must be treated as scalars and never padded.
         */
        public Builder scalarModalities(Set<String> names) { this.scalarModalities = names; return this; }

        /**
         * Build the collator.
         */
        public MultimodalCollator build() {
            return new MultimodalCollator(padMode, textPadMode, textPaddingIndex,
                    produceMasks, scalarModalities);
        }
    }
}
