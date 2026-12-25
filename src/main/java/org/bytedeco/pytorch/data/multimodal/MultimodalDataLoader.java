package org.bytedeco.pytorch.data.multimodal;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.c10.*;

import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;

/**
 * A concurrent, prefetching dataloader for {@link MultimodalDataset}s.
 *
 * <h2>Why prefetching matters</h2>
 * <p>A multimodal sample is expensive to build: an image has to be decoded
 * and normalised, an audio clip has to be resampled, a point cloud has to
 * be filtered. If the training loop waits for that work, the accelerator
 * idles. This loader runs the sample preparation on a background thread
 * pool, so the next batches are already ready when the current one is
 * consumed.</p>
 *
 * <h2>Bounded memory</h2>
 * <p>The prefetch queue is bounded, so a fast consumer does not cause an
 * unbounded amount of work to be buffered. When the queue is full, the
 * producer blocks, which applies natural back-pressure.</p>
 *
 * <h2>Example</h2>
 * <pre>
 *   MultimodalDataset dataset = MultimodalDataset.fromManifest("manifest.jsonl");
 *   MultimodalDataLoader loader = new MultimodalDataLoader(
 *       dataset, 32, 4, 2, MultimodalCollator.builder().build());
 *
 *   for (MultimodalBatch batch : loader) {
 *       float[] images = batch.floatArray("image");
 *       // ...
 *   }
 *   loader.close();
 * </pre>
 */
public class MultimodalDataLoader implements Iterable<MultimodalBatch>, Closeable {

    private final MultimodalDataset dataset;
    private final int batchSize;
    private final int numWorkers;
    private final int prefetchFactor;
    private final MultimodalCollator collator;
    private final boolean shuffle;
    private final long seed;

    private ExecutorService executor;
    private LinkedBlockingQueue<Future<MultimodalBatch>> queue;

    /**
     * Creates a dataloader.
     *
     * @param dataset        the dataset to iterate over
     * @param batchSize      the number of samples per batch
     * @param numWorkers     the number of background threads that prepare the
     *                       samples; 0 runs the preparation inline
     * @param prefetchFactor the number of batches prepared ahead of time
     * @param collator       the collator that builds the batches
     */
    public MultimodalDataLoader(MultimodalDataset dataset, int batchSize, int numWorkers,
                                int prefetchFactor, MultimodalCollator collator) {
        this(dataset, batchSize, numWorkers, prefetchFactor, collator, false, 0L);
    }

    /**
     * Creates a dataloader.
     *
     * @param dataset        the dataset to iterate over
     * @param batchSize      the number of samples per batch
     * @param numWorkers     the number of background threads that prepare the
     *                       samples; 0 runs the preparation inline
     * @param prefetchFactor the number of batches prepared ahead of time
     * @param collator       the collator that builds the batches
     * @param shuffle        whether to shuffle the sample order
     * @param seed           the seed of the shuffle
     */
    public MultimodalDataLoader(MultimodalDataset dataset, int batchSize, int numWorkers,
                                int prefetchFactor, MultimodalCollator collator,
                                boolean shuffle, long seed) {
        if (dataset == null) throw new IllegalArgumentException("dataset must not be null");
        if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be positive");
        if (numWorkers < 0) throw new IllegalArgumentException("numWorkers must not be negative");
        if (prefetchFactor < 1) throw new IllegalArgumentException("prefetchFactor must be at least 1");
        this.dataset = dataset;
        this.batchSize = batchSize;
        this.numWorkers = numWorkers;
        this.prefetchFactor = prefetchFactor;
        this.collator = collator != null ? collator : new MultimodalCollator();
        this.shuffle = shuffle;
        this.seed = seed;
    }

    /**
     * The dataset being iterated over.
     */
    public MultimodalDataset dataset() { return dataset; }

    /**
     * The number of samples per batch.
     */
    public int batchSize() { return batchSize; }

    /**
     * The number of batches in one epoch.
     */
    public int numBatches() {
        return (int) Math.ceil(dataset.size() / (double) batchSize);
    }

    /**
     * Iterate over the batches of one epoch.
     */
    @Override
    public java.util.Iterator<MultimodalBatch> iterator() {
        final List<Integer> order = buildOrder();
        final int totalBatches = (order.size() + batchSize - 1) / batchSize;

        if (numWorkers <= 0) {
            // The inline path: no threads, no prefetch.
            return new java.util.Iterator<MultimodalBatch>() {
                private int cursor = 0;
                @Override
                public boolean hasNext() { return cursor < totalBatches; }
                @Override
                public MultimodalBatch next() {
                    if (!hasNext()) throw new java.util.NoSuchElementException();
                    List<MultimodalSample> chunk = new ArrayList<>();
                    for (int k = 0; k < batchSize && cursor * batchSize + k < order.size(); k++) {
                        chunk.add(loadSample(order.get(cursor * batchSize + k)));
                    }
                    cursor++;
                    return collator.collate(chunk);
                }
            };
        }

        startExecutors();
        queue = new LinkedBlockingQueue<>(Math.max(1, prefetchFactor * 2));

        // The producer runs on its own thread. If the batches were submitted
        // from the calling thread, the bounded queue would fill up before the
        // consumer ever got the iterator, and the two would deadlock.
        final List<Integer> epochOrder = order;
        final int epochBatches = totalBatches;
        Thread producer = new Thread(() -> {
            for (int b = 0; b < epochBatches; b++) {
                final int base = b * batchSize;
                Callable<MultimodalBatch> job = () -> {
                    List<MultimodalSample> chunk = new ArrayList<>();
                    for (int k = 0; k < batchSize && base + k < epochOrder.size(); k++) {
                        chunk.add(loadSample(epochOrder.get(base + k)));
                    }
                    return collator.collate(chunk);
                };
                Future<MultimodalBatch> future = executor.submit(job);
                try {
                    queue.put(future);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return;
                }
            }
        }, "multimodal-loader-producer");
        producer.setDaemon(true);
        producer.start();

        return new java.util.Iterator<MultimodalBatch>() {
            private int consumed = 0;
            @Override
            public boolean hasNext() { return consumed < epochBatches; }
            @Override
            public MultimodalBatch next() {
                if (!hasNext()) throw new java.util.NoSuchElementException();
                try {
                    Future<MultimodalBatch> f = queue.take();
                    MultimodalBatch b = f.get();
                    consumed++;
                    return b;
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new java.util.NoSuchElementException();
                } catch (ExecutionException e) {
                    throw new IllegalStateException("the batch preparation failed", e.getCause());
                }
            }
        };
    }

    /**
     * Load a sample, turning the checked exception into an unchecked one so
     * that the iterator can be used directly.
     */
    private MultimodalSample loadSample(int index) {
        try {
            return dataset.get(index);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Build the sample order for one epoch.
     */
    private List<Integer> buildOrder() {
        int n = (int) dataset.size();
        List<Integer> order = new ArrayList<>(n);
        for (int i = 0; i < n; i++) order.add(i);
        if (shuffle) {
            // A Fisher-Yates shuffle with a dedicated generator, so that the
            // epoch order is reproducible without touching the global RNG.
            java.util.Random rnd = new java.util.Random(seed);
            for (int i = n - 1; i > 0; i--) {
                int j = rnd.nextInt(i + 1);
                java.util.Collections.swap(order, i, j);
            }
        }
        return order;
    }

    /**
     * Start the background thread pools.
     */
    private void startExecutors() {
        if (executor != null) return;
        ThreadFactory factory = r -> {
            Thread t = new Thread(r, "multimodal-loader");
            t.setDaemon(true);
            return t;
        };
        executor = Executors.newFixedThreadPool(Math.max(1, numWorkers), factory);
    }

    @Override
    public void close() {
        if (executor != null) {
            executor.shutdown();
            try {
                executor.awaitTermination(5, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            executor = null;
        }
    }
}
