/*
 * Decompiled with CFR 0.152.
 * 
 * Could not load the following classes:
 *  org.bytedeco.javacpp.Loader
 *  org.bytedeco.javacpp.annotation.Properties
 */
package org.bytedeco.pytorch.distributed.trainer;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.BoolVector;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.SizeTStringMap;
import org.bytedeco.pytorch.SizeTVector;
import org.bytedeco.pytorch.SizeTVectorVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.distributed.DistributedLoss;
import org.bytedeco.pytorch.distributed.ModuleForward;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.ReduceOp;
import org.bytedeco.pytorch.distributed.Reducer;
import org.bytedeco.pytorch.distributed.TrainerOps;
import org.bytedeco.pytorch.distributed.TrainerStats;
import org.bytedeco.pytorch.distributed.config.MixedPrecisionConfig;
import org.bytedeco.pytorch.distributed.trainer.BaseDistributedTrainer;
import org.bytedeco.pytorch.distributed.trainer.ModelStateAdapter;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.presets.torch;

@Properties(inherit={torch.class})
public final class EnterpriseDDP
implements BaseDistributedTrainer,
AutoCloseable {
    public static final String VERSION = "1.0";
    private final Module model;
    private final ProcessGroupWrapper processGroup;
    private final boolean broadcastBuffers;
    private final boolean findUnusedParameters;
    private final boolean gradientAsBucketView;
    private final boolean staticGraph;
    private final boolean delayAllReduce;
    private final long bucketCapBytes;
    private final long firstBucketCapBytes;
    private final MixedPrecisionConfig mixedPrecision;
    private final CommCompression commCompression;
    private final double gradClipNorm;
    private final int gradAccumSteps;
    private final boolean anomalyDetection;
    private final ModuleForward moduleForward;
    private final TrainerStats stats = new TrainerStats();
    private final AtomicLong numForwardCalls = new AtomicLong();
    private final AtomicLong numBackwardCalls = new AtomicLong();
    private final AtomicLong numSyncCalls = new AtomicLong();
    private Reducer reducer;
    private CommMode commMode = CommMode.COALESCED_FALLBACK;
    private String reducerInitError;
    private volatile boolean requireBackwardSync = true;
    private volatile boolean closed;
    private volatile float scaleFactor;
    private volatile float invScaleFactor;
    private volatile int growthTracker;
    private volatile boolean lastStepSkipped;

    public EnterpriseDDP(Module module, ProcessGroupWrapper processGroupWrapper) {
        this(EnterpriseDDP.builder().module(module).processGroup(processGroupWrapper));
    }

    private EnterpriseDDP(Builder builder) {
        this.model = Objects.requireNonNull(builder.module, "module");
        this.processGroup = Objects.requireNonNull(builder.processGroup, "processGroup");
        this.broadcastBuffers = builder.broadcastBuffers;
        this.findUnusedParameters = builder.findUnusedParameters;
        this.gradientAsBucketView = builder.gradientAsBucketView;
        this.staticGraph = builder.staticGraph;
        this.delayAllReduce = builder.delayAllReduce;
        this.bucketCapBytes = Math.max(1024L, builder.bucketCapBytes);
        this.firstBucketCapBytes = Math.max(1024L, builder.firstBucketCapBytes);
        this.mixedPrecision = builder.mixedPrecision != null ? builder.mixedPrecision : MixedPrecisionConfig.fp32();
        this.commCompression = builder.commCompression != null ? builder.commCompression : CommCompression.NONE;
        this.gradClipNorm = builder.gradClipNorm;
        this.gradAccumSteps = Math.max(1, builder.gradAccumSteps);
        this.anomalyDetection = builder.anomalyDetection;
        this.scaleFactor = builder.initScale;
        this.invScaleFactor = 1.0f / this.scaleFactor;
        this.moduleForward = ModuleForward.of(this.model);
        Device device = this.processGroup.getDevice();
        this.model.to(device, true);
        if (this.processGroup.getWorldSize() > 1) {
            this.broadcastInitialParameters();
            if (this.broadcastBuffers) {
                this.broadcastInitialBuffers();
            }
        } else {
            this.commMode = CommMode.SINGLE_RANK;
        }
        if (builder.tryReducer && this.processGroup.getWorldSize() > 1 && this.commMode != CommMode.SINGLE_RANK) {
            this.tryInitReducer();
        }
        if (this.delayAllReduce && this.reducer != null) {
            try {
                this.reducer.delay_all_reduce();
            }
            catch (Throwable throwable) {
                // empty catch block
            }
        }
        System.out.printf("[EnterpriseDDP v%s] rank=%d worldSize=%d device=%s mode=%s bucketCap=%dB firstBucket=%dB findUnused=%s gaBV=%s staticGraph=%s mp=%s compression=%s clipNorm=%s accum=%d scale=%.0f%n", new Object[]{VERSION, this.processGroup.getRank(), this.processGroup.getWorldSize(), device, this.commMode, this.bucketCapBytes, this.firstBucketCapBytes, this.findUnusedParameters, this.gradientAsBucketView, this.staticGraph, this.mixedPrecision, this.commCompression, this.gradClipNorm > 0.0 ? String.valueOf(this.gradClipNorm) : "off", this.gradAccumSteps, Float.valueOf(this.scaleFactor)});
        if (this.reducerInitError != null) {
            System.out.println("[EnterpriseDDP] reducerInitError=" + this.reducerInitError);
        }
    }

    public static EnterpriseDDP create(Module module, ProcessGroupWrapper processGroupWrapper) {
        return EnterpriseDDP.builder().module(module).processGroup(processGroupWrapper).build();
    }

    public static Builder builder() {
        return new Builder();
    }

    private void broadcastInitialParameters() {
        List<Tensor> list = TrainerOps.collectParameters(this.model);
        if (list.isEmpty()) {
            return;
        }
        Device device = this.processGroup.getDevice();
        try {
            Tensor tensor = TrainerOps.flatten(list, device, torch.ScalarType.Float);
            this.processGroup.broadcast(tensor, 0);
            TrainerOps.writeFlatIntoParams(this.model, tensor);
            tensor.close();
        }
        catch (Throwable throwable) {
            if (this.anomalyDetection) {
                System.err.println("[EnterpriseDDP] flat broadcast failed, falling back to per-parameter: " + throwable.getMessage());
            }
            for (Tensor tensor : list) {
                try {
                    this.processGroup.broadcast(tensor, 0);
                }
                catch (Throwable throwable2) {}
            }
        }
    }

    private void broadcastInitialBuffers() {
        TensorVector tensorVector = this.model.buffers();
        long l = tensorVector.size();
        for (long i = 0L; i < l; ++i) {
            Tensor tensor = tensorVector.get(i);
            if (tensor == null || tensor.isNull() || !tensor.defined()) continue;
            try {
                this.processGroup.broadcast(tensor, 0);
                continue;
            }
            catch (Throwable throwable) {
                if (!this.anomalyDetection) continue;
                System.err.println("[EnterpriseDDP] broadcast buffer failed: " + throwable.getMessage());
            }
        }
    }

    private void tryInitReducer() {
        List<Tensor> list = TrainerOps.collectParameters(this.model);
        if (list.isEmpty()) {
            this.reducerInitError = "no parameters";
            this.commMode = CommMode.COALESCED_FALLBACK;
            return;
        }
        try {
            TensorVector tensorVector = new TensorVector(list.toArray(new Tensor[0]));
            long l = tensorVector.size();
            List<int[]> list2 = TrainerOps.buildBucketsBySize(list, this.bucketCapBytes);
            if (list2.isEmpty()) {
                list2.add(new int[]{(int)(l - 1L)});
            }
            SizeTVectorVector sizeTVectorVector = new SizeTVectorVector();
            for (int[] nArray : list2) {
                SizeTVector sizeTVector = new SizeTVector();
                for (int n : nArray) {
                    sizeTVector.push_back(n);
                }
                sizeTVectorVector.push_back(sizeTVector);
            }
            BoolVector boolVector = new BoolVector();
            boolVector.resize(l);
            for (long i = 0L; i < l; ++i) {
                boolVector.put(i, false);
            }
            SizeTStringMap sizeTStringMap = new SizeTStringMap();
            for (long i = 0L; i < l; ++i) {
                sizeTStringMap.put(i, "p" + i);
            }
            LongVector longVector = new LongVector();
            longVector.push_back(this.bucketCapBytes);
            for (int i = 1; i < list2.size(); ++i) {
                longVector.push_back(this.bucketCapBytes);
            }
            this.reducer = new Reducer(tensorVector, sizeTVectorVector, this.processGroup.getProcessGroup(), boolVector, this.bucketCapBytes, this.findUnusedParameters, this.gradientAsBucketView, sizeTStringMap, this.firstBucketCapBytes, false, false, longVector, true, false);
            if (this.staticGraph) {
                try {
                    this.reducer.set_static_graph();
                }
                catch (Throwable throwable) {
                    // empty catch block
                }
            }
            if (!this.mixedPrecision.isFullPrecision()) {
                try {
                    this.reducer.set_mixed_precision_param_dtype(this.mixedPrecision.paramDtype());
                }
                catch (Throwable throwable) {
                    // empty catch block
                }
            }
            this.commMode = CommMode.REDUCER;
            this.reducerInitError = null;
        }
        catch (Throwable throwable) {
            this.safeReducerCleanup();
            this.reducer = null;
            this.commMode = CommMode.COALESCED_FALLBACK;
            this.reducerInitError = throwable.getClass().getSimpleName() + ": " + throwable.getMessage();
            System.err.println("[EnterpriseDDP] Reducer init failed \u2014 mode=COALESCED_FALLBACK: " + this.reducerInitError);
        }
    }

    private void safeReducerCleanup() {
        if (this.reducer == null) {
            return;
        }
        try {
            this.reducer.remove_autograd_hooks();
        }
        catch (Throwable throwable) {
            // empty catch block
        }
        this.reducer = null;
    }

    @Override
    public Tensor forward(Tensor tensor) {
        this.numForwardCalls.incrementAndGet();
        this.stats.fireForward(tensor);
        if (this.commMode == CommMode.REDUCER && this.reducer != null) {
            try {
                this.reducer.prepare_for_forward();
            }
            catch (Throwable throwable) {
                // empty catch block
            }
        }
        Tensor tensor2 = this.maybeCastForForward(tensor);
        Tensor tensor3 = this.moduleForward.apply(this.model, tensor2);
        if (tensor2 != tensor) {
            try {
                tensor2.close();
            }
            catch (Throwable throwable) {
                // empty catch block
            }
        }
        return tensor3;
    }

    private Tensor maybeCastForForward(Tensor tensor) {
        if (tensor == null || tensor.isNull()) {
            return tensor;
        }
        if (this.mixedPrecision.isFullPrecision()) {
            return tensor;
        }
        try {
            if (tensor.scalar_type().intern() == torch.ScalarType.Float.intern()) {
                return tensor.to(this.mixedPrecision.paramDtype());
            }
        }
        catch (Throwable throwable) {
            // empty catch block
        }
        return tensor;
    }

    @Override
    public Tensor step(Tensor tensor, Tensor tensor2, Optimizer optimizer) {
        boolean bl;
        this.stats.fireStepStart();
        Tensor tensor3 = this.forward(tensor);
        Tensor tensor4 = DistributedLoss.crossEntropy(tensor3, tensor2);
        if (this.gradAccumSteps > 1) {
            tensor4 = tensor4.div(new Scalar(this.gradAccumSteps));
        }
        if (optimizer != null) {
            optimizer.zero_grad();
        }
        this.backward(tensor4, tensor3);
        if (optimizer != null && (bl = this.applyOptimizerStep(optimizer))) {
            this.stats.fireOptimizerStep();
        }
        this.stats.fireStepEnd(tensor4);
        return tensor4;
    }

    @Override
    public Tensor trainingStep(Tensor tensor, Tensor tensor2, Optimizer optimizer) {
        return this.step(tensor, tensor2, optimizer);
    }

    @Override
    public void backward(Tensor tensor) {
        this.backward(tensor, null);
    }

    public void backward(Tensor tensor, Tensor tensor2) {
        Objects.requireNonNull(tensor, "loss");
        this.numBackwardCalls.incrementAndGet();
        this.stats.fireBackward(tensor);
        if (this.commMode == CommMode.REDUCER && this.reducer != null && this.requireBackwardSync) {
            try {
                TensorVector tensorVector = new TensorVector();
                if (tensor2 != null && !tensor2.isNull()) {
                    tensorVector.push_back(tensor2);
                } else {
                    tensorVector.push_back(tensor);
                }
                this.reducer.prepare_for_backward(tensorVector);
                tensor.backward();
                this.numSyncCalls.incrementAndGet();
                this.stats.fireGradSynced(TrainerOps.totalNumel(TrainerOps.collectParameters(this.model)));
                return;
            }
            catch (Throwable throwable) {
                if (this.anomalyDetection) {
                    System.err.println("[EnterpriseDDP] prepare_for_backward failed, falling back to coalesced allreduce: " + throwable.getMessage());
                }
                this.safeReducerCleanup();
                this.commMode = CommMode.COALESCED_FALLBACK;
            }
        }
        tensor.backward();
        if (this.requireBackwardSync && this.processGroup.getWorldSize() > 1) {
            this.fallbackReduceGradients();
        }
    }

    @Override
    public void synchronize() {
        if (this.processGroup.getWorldSize() > 1 && this.requireBackwardSync) {
            this.fallbackReduceGradients();
        }
    }

    private void fallbackReduceGradients() {
        List<Tensor> list = TrainerOps.collectGradients(TrainerOps.collectParameters(this.model));
        list.removeIf(Objects::isNull);
        if (list.isEmpty()) {
            return;
        }
        try {
            this.processGroup.allreduceCoalesced(list, ReduceOp.RedOpType.SUM);
        }
        catch (Throwable throwable) {
            this.processGroup.allreduce(list, ReduceOp.RedOpType.SUM);
        }
        TrainerOps.divideInPlace(list, this.processGroup.getWorldSize());
        this.numSyncCalls.incrementAndGet();
        this.stats.fireGradSynced(TrainerOps.totalNumel(TrainerOps.collectParameters(this.model)));
        this.stats.fireAllreduce(TrainerOps.totalBytes(list));
    }

    private boolean applyOptimizerStep(Optimizer optimizer) {
        boolean bl;
        boolean bl2 = this.mixedPrecision.paramDtype().intern() == torch.ScalarType.Half.intern();
        List<Tensor> list = TrainerOps.collectParameters(this.model);
        if (bl2 && !(bl = this.unscaleGradients(list))) {
            optimizer.zero_grad();
            this.lastStepSkipped = true;
            this.updateScale(false);
            return false;
        }
        if (this.gradClipNorm > 0.0) {
            this.clipGradients(list, this.gradClipNorm);
        }
        optimizer.step();
        this.lastStepSkipped = false;
        if (bl2) {
            this.updateScale(true);
        }
        return true;
    }

    private boolean unscaleGradients(List<Tensor> list) {
        for (Tensor tensor : list) {
            Tensor tensor2;
            if (tensor == null || tensor.isNull()) continue;
            try {
                tensor2 = tensor.grad();
            }
            catch (Throwable throwable) {
                continue;
            }
            if (tensor2 == null || tensor2.isNull() || !tensor2.defined()) continue;
            try {
                if (!org.bytedeco.pytorch.global.torch.isfinite(tensor2).all().item_bool()) {
                    return false;
                }
                tensor2.mul_(new Scalar(this.invScaleFactor));
            }
            catch (Throwable throwable) {}
        }
        return true;
    }

    public double clipGradients(List<Tensor> list, double d) {
        if (d <= 0.0) {
            return 0.0;
        }
        double d2 = 0.0;
        int n = 0;
        for (Tensor tensor : list) {
            Tensor tensor2;
            if (tensor == null || tensor.isNull()) continue;
            try {
                tensor2 = tensor.grad();
            }
            catch (Throwable throwable) {
                continue;
            }
            if (tensor2 == null || tensor2.isNull() || !tensor2.defined()) continue;
            try {
                double d3 = tensor2.pow(new Scalar(2)).sum().item_double();
                if (Double.isNaN(d3) || Double.isInfinite(d3)) {
                    return Double.POSITIVE_INFINITY;
                }
                d2 += d3;
                ++n;
            }
            catch (Throwable throwable) {}
        }
        if (n == 0) {
            return 0.0;
        }
        double d4 = Math.sqrt(d2);
        double d5 = d / (d4 + 1.0E-6);
        if (d5 < 1.0) {
            for (Tensor tensor : list) {
                if (tensor == null || tensor.isNull()) continue;
                try {
                    Tensor tensor3 = tensor.grad();
                    if (tensor3 == null || tensor3.isNull() || !tensor3.defined()) continue;
                    tensor3.mul_(new Scalar(d5));
                }
                catch (Throwable throwable) {}
            }
        }
        return d4;
    }

    private void updateScale(boolean bl) {
        if (!bl) {
            this.scaleFactor = Math.max(1.0f, this.scaleFactor * 0.5f);
            this.invScaleFactor = 1.0f / this.scaleFactor;
            this.growthTracker = 0;
        } else {
            ++this.growthTracker;
            if (this.growthTracker >= 2000) {
                this.scaleFactor = Math.min(65536.0f, this.scaleFactor * 2.0f);
                this.invScaleFactor = 1.0f / this.scaleFactor;
                this.growthTracker = 0;
            }
        }
    }

    public float getScaleFactor() {
        return this.scaleFactor;
    }

    public void setScaleFactor(float f) {
        this.scaleFactor = Math.max(1.0f, Math.min(f, 65536.0f));
        this.invScaleFactor = 1.0f / this.scaleFactor;
    }

    public boolean wasLastStepSkipped() {
        return this.lastStepSkipped;
    }

    @Override
    public void disableSync() {
        this.requireBackwardSync = false;
    }

    @Override
    public void enableSync() {
        this.requireBackwardSync = true;
    }

    @Override
    public boolean isSyncEnabled() {
        return this.requireBackwardSync;
    }

    public NoSync noSync() {
        return new NoSync(this);
    }

    @Override
    public void zeroGrad() {
        List<Tensor> list = TrainerOps.collectParameters(this.model);
        int n = list.size();
        for (int i = 0; i < n; ++i) {
            Tensor tensor = list.get(i);
            if (tensor == null || tensor.isNull()) continue;
            try {
                Tensor tensor2 = tensor.grad();
                if (tensor2 == null || tensor2.isNull() || !tensor2.defined()) continue;
                tensor2.zero_();
                continue;
            }
            catch (Exception exception) {
                // empty catch block
            }
        }
    }

    @Override
    public Module getModule() {
        return this.model;
    }

    @Override
    public Module getLocalModule() {
        return this.model;
    }

    @Override
    public ProcessGroupWrapper getProcessGroup() {
        return this.processGroup;
    }

    @Override
    public int getRank() {
        return this.processGroup.getRank();
    }

    @Override
    public int getWorldSize() {
        return this.processGroup.getWorldSize();
    }

    @Override
    public boolean isMainProcess() {
        return this.processGroup.isMainProcess();
    }

    @Override
    public Device getDevice() {
        return this.processGroup.getDevice();
    }

    @Override
    public TrainerStats stats() {
        return this.stats;
    }

    public CommMode commMode() {
        return this.commMode;
    }

    public boolean hasNativeReducer() {
        return this.reducer != null && this.commMode == CommMode.REDUCER;
    }

    @Override
    public Map<String, Object> stateDict() {
        LinkedHashMap<String, Object> linkedHashMap = new LinkedHashMap<String, Object>();
        linkedHashMap.put("rank", this.getRank());
        linkedHashMap.put("world_size", this.getWorldSize());
        linkedHashMap.put("model", ModelStateAdapter.namedParameters(this.model));
        linkedHashMap.put("step", this.stats.stepCalls());
        linkedHashMap.put("scale", Float.valueOf(this.scaleFactor));
        return linkedHashMap;
    }

    @Override
    public void loadStateDict(Map<String, Object> map) {
        Object object;
        if (map == null || map.isEmpty()) {
            return;
        }
        Object object2 = map.get("model");
        if (object2 instanceof Map) {
            ModelStateAdapter.loadNamedParameters(this.model, (Map)object2);
        }
        if ((object = map.get("scale")) instanceof Number) {
            this.setScaleFactor(((Number)object).floatValue());
        }
    }

    @Override
    public long getNumForwardCalls() {
        return this.numForwardCalls.get();
    }

    @Override
    public long getNumBackwardCalls() {
        return this.numBackwardCalls.get();
    }

    @Override
    public long getNumSyncCalls() {
        return this.numSyncCalls.get();
    }

    @Override
    public void resetStats() {
        this.stats.reset();
    }

    @Override
    public void train() {
        this.model.train(true);
    }

    @Override
    public void eval() {
        this.model.eval();
    }

    @Override
    public boolean isTraining() {
        return this.model.is_training();
    }

    @Override
    public List<Tensor> parameters() {
        return TrainerOps.collectParameters(this.model);
    }

    @Override
    public void close() {
        if (this.closed) {
            return;
        }
        this.closed = true;
        this.safeReducerCleanup();
        if (this.model != null) {
            try {
                this.model.close();
            }
            catch (Throwable throwable) {
                // empty catch block
            }
        }
        System.out.printf("[EnterpriseDDP] closed rank=%d mode=%s fwd=%d bwd=%d sync=%d%n", new Object[]{this.getRank(), this.commMode, this.numForwardCalls.get(), this.numBackwardCalls.get(), this.numSyncCalls.get()});
    }

    public String toString() {
        return "EnterpriseDDP{rank=" + this.getRank() + ", worldSize=" + this.getWorldSize() + ", device=" + String.valueOf((Object)this.getDevice()) + ", mode=" + String.valueOf((Object)this.commMode) + ", forwardCalls=" + this.numForwardCalls.get() + ", syncCalls=" + this.numSyncCalls.get() + "}";
    }

    static {
        Loader.load(torch.class);
    }

    public static final class Builder {
        private Module module;
        private ProcessGroupWrapper processGroup;
        private boolean broadcastBuffers = true;
        private boolean findUnusedParameters = false;
        private boolean gradientAsBucketView = true;
        private boolean staticGraph = false;
        private boolean delayAllReduce = false;
        private boolean tryReducer = true;
        private long bucketCapBytes = 0x1900000L;
        private long firstBucketCapBytes = 0x1900000L;
        private MixedPrecisionConfig mixedPrecision = MixedPrecisionConfig.fp32();
        private CommCompression commCompression = CommCompression.NONE;
        private double gradClipNorm = 0.0;
        private int gradAccumSteps = 1;
        private boolean anomalyDetection = false;
        private float initScale = 65536.0f;

        public Builder module(Module module) {
            this.module = module;
            return this;
        }

        public Builder processGroup(ProcessGroupWrapper processGroupWrapper) {
            this.processGroup = processGroupWrapper;
            return this;
        }

        public Builder broadcastBuffers(boolean bl) {
            this.broadcastBuffers = bl;
            return this;
        }

        public Builder findUnusedParameters(boolean bl) {
            this.findUnusedParameters = bl;
            return this;
        }

        public Builder gradientAsBucketView(boolean bl) {
            this.gradientAsBucketView = bl;
            return this;
        }

        public Builder staticGraph(boolean bl) {
            this.staticGraph = bl;
            return this;
        }

        public Builder delayAllReduce(boolean bl) {
            this.delayAllReduce = bl;
            return this;
        }

        public Builder tryReducer(boolean bl) {
            this.tryReducer = bl;
            return this;
        }

        public Builder bucketCapBytes(long l) {
            this.bucketCapBytes = l;
            return this;
        }

        public Builder bucketCapMb(int n) {
            this.bucketCapBytes = (long)n * 1024L * 1024L;
            return this;
        }

        public Builder firstBucketCapBytes(long l) {
            this.firstBucketCapBytes = l;
            return this;
        }

        public Builder firstBucketCapMb(int n) {
            this.firstBucketCapBytes = (long)n * 1024L * 1024L;
            return this;
        }

        public Builder mixedPrecision(MixedPrecisionConfig mixedPrecisionConfig) {
            this.mixedPrecision = mixedPrecisionConfig;
            return this;
        }

        public Builder commCompression(CommCompression commCompression) {
            this.commCompression = commCompression;
            return this;
        }

        public Builder gradClipNorm(double d) {
            this.gradClipNorm = d;
            return this;
        }

        public Builder gradAccumSteps(int n) {
            this.gradAccumSteps = Math.max(1, n);
            return this;
        }

        public Builder anomalyDetection(boolean bl) {
            this.anomalyDetection = bl;
            return this;
        }

        public Builder initScale(float f) {
            this.initScale = f;
            return this;
        }

        public EnterpriseDDP build() {
            Objects.requireNonNull(this.module, "module is required");
            Objects.requireNonNull(this.processGroup, "processGroup is required");
            return new EnterpriseDDP(this);
        }
    }

    public static enum CommMode {
        REDUCER,
        COALESCED_FALLBACK,
        SINGLE_RANK;

    }

    public static enum CommCompression {
        NONE,
        FP16,
        BF16;

    }

    public static final class NoSync
    implements AutoCloseable {
        private final EnterpriseDDP trainer;
        private final boolean prev;

        NoSync(EnterpriseDDP enterpriseDDP) {
            this.trainer = enterpriseDDP;
            this.prev = enterpriseDDP.requireBackwardSync;
            enterpriseDDP.requireBackwardSync = false;
        }

        @Override
        public void close() {
            this.trainer.requireBackwardSync = this.prev;
        }
    }
}
