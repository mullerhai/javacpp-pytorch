/*
 * JavaPP-mini: PyTorch-style nn module factory API
 *
 * This class provides a Python-like API for creating and registering nn modules.
 * Inspired by Python PyTorch's `torch.nn.Linear(...)` syntax.
 *
 * Example usage:
 *
 *   // Traditional way:
 *   public class MyModule extends Module {
 *       private LinearImpl fc1;
 *       private ReLUImpl relu;
 *
 *       public MyModule() {
 *           super("MyModule");
 *           fc1 = register_module("fc1", new LinearImpl(512, 256));
 *           relu = register_module("relu", new ReLUImpl());
 *       }
 *   }
 *
 *   // New way with nn:
 *   public class MyModule extends Module {
 *       public MyModule() {
 *           super("MyModule");
 *           LinearImpl fc1 = nn.linear("fc1", 512, 256);
 *           ReLUImpl relu = nn.relu("relu");
 *       }
 *   }
 *
 *   // Using withParent() for nested modules:
 *   public class NestedModule extends Module {
 *       public NestedModule() {
 *           super("NestedModule");
 *           nn.withParent(this, () -> {
 *               nn.linear("fc1", 512, 256);
 *               nn.relu("relu");
 *           });
 *       }
 *   }
 */
package org.bytedeco.pytorch.nn;

import org.bytedeco.javacpp.BooleanPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.annotation.Cast;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.enumtype.Conv2dPadding;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.Module;

/**
 * PyTorch-style nn module factory with fluent API.
 *
 * <p>Provides a Python-like way to create and register nn modules:
 * <ul>
 *   <li>Named registration: {@code nn.linear("name", in_features, out_features)}</li>
 *   <li>Unnamed creation: {@code nn.linear(in_features, out_features)}</li>
 *   <li>Sequential chaining: {@code nn.linear(...).relu(...).linear(...)}</li>
 * </ul>
 *
 * <p>Uses ThreadLocal to track the current parent module context, so you don't
 * need to explicitly pass the parent module reference.
 *
 * <p>Supported modules: Linear, Conv1d/2d/3d, ReLU, Dropout, BatchNorm, etc.
 */
public class nn {

    private nn() {} // Static-only utility class

    /** ThreadLocal context for parent module tracking. */
    private static final ThreadLocal<Module> PARENT_CONTEXT = new ThreadLocal<>();

    /**
     * Get the current parent module context.
     * @return the parent Module, or null if not set
     */
    public static Module getParent() {
        return PARENT_CONTEXT.get();
    }

    /**
     * Set the current parent module context.
     * @param parent the parent Module
     * @return the previous parent (for restoration)
     */
    static Module setParent(Module parent) {
        Module prev = PARENT_CONTEXT.get();
        PARENT_CONTEXT.set(parent);
        return prev;
    }

    /**
     * Clear the parent context.
     */
    static void clearParent() {
        PARENT_CONTEXT.remove();
    }

    /**
     * Execute a runnable within a given parent module context.
     * Automatically manages ThreadLocal state and exception safety.
     *
     * @param parent the parent Module to set as context
     * @param run    the code to execute
     * @return the parent module (for chaining)
     */
    public static Module withParent(Module parent, Runnable run) {
        Module prev = setParent(parent);
        try {
            run.run();
        } finally {
            setParent(prev);
        }
        return parent;
    }

    public static Module Sequential(Module parent, Runnable run) {
        Module prev = setParent(parent);
        try {
            run.run();
        } finally {
            setParent(prev);
        }
        return parent;
    }

    // ========================================================================
    // REGISTRATION HELPER
    // ========================================================================

    private static <M extends Module> M register(String name, M module) {
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, module);
        }
        return module;
    }

    private static <M extends Module> M create(M module) {
        return module;
    }

    // ========================================================================
    // LINEAR
    // ========================================================================

    // Named registration methods
    public static LinearImpl linear(String name, long inFeatures, long outFeatures) {
        return register(name, new LinearImpl(inFeatures, outFeatures));
    }

    public static LinearImpl linear(String name, long inFeatures, long outFeatures, boolean bias) {
        return register(name, new LinearImpl(new LinearOptions(inFeatures, outFeatures).bias(bias)));
    }

    public static LinearImpl Linear(String name, long inFeatures, long outFeatures, boolean bias) {
        return register(name, new LinearImpl(new LinearOptions(inFeatures, outFeatures).bias(bias)));
    }

    public static LinearImpl linear(String name, LinearOptions options) {
        return register(name, new LinearImpl(options));
    }

    // Unnamed creation methods (for Sequential)
    public static LinearImpl linear(long inFeatures, long outFeatures) {
        return create(new LinearImpl(inFeatures, outFeatures));
    }

    public static LinearImpl linear(long inFeatures, long outFeatures, boolean bias) {
        return create(new LinearImpl(new LinearOptions(inFeatures, outFeatures).bias(bias)));
    }

    public static LinearImpl Linear(long inFeatures, long outFeatures, boolean bias) {
        return create(new LinearImpl(new LinearOptions(inFeatures, outFeatures).bias(bias)));
    }

    public static LinearImpl linear(LinearOptions options) {
        return create(new LinearImpl(options));
    }

    // ========================================================================
    // BILINEAR
    // ========================================================================

    public static BilinearImpl bilinear(String name, long in1Features, long in2Features, long outFeatures) {
        return register(name, new BilinearImpl(in1Features, in2Features, outFeatures));
    }

    public static BilinearImpl Bilinear(String name, long in1Features, long in2Features, long outFeatures) {
        return register(name, new BilinearImpl(in1Features, in2Features, outFeatures));
    }

    public static BilinearImpl bilinear(String name, long in1Features, long in2Features, long outFeatures, boolean bias) {
        return register(name, new BilinearImpl(new BilinearOptions(in1Features, in2Features, outFeatures).bias(bias)));
    }

    public static BilinearImpl Bilinear(String name, long in1Features, long in2Features, long outFeatures, boolean bias) {
        return register(name, new BilinearImpl(new BilinearOptions(in1Features, in2Features, outFeatures).bias(bias)));
    }

    public static BilinearImpl bilinear(String name, BilinearOptions options) {
        return register(name, new BilinearImpl(options));
    }

    public static BilinearImpl bilinear(long in1Features, long in2Features, long outFeatures) {
        return create(new BilinearImpl(in1Features, in2Features, outFeatures));
    }

    public static BilinearImpl Bilinear(long in1Features, long in2Features, long outFeatures) {
        return create(new BilinearImpl(in1Features, in2Features, outFeatures));
    }

    // ========================================================================
    // CONVOLUTION 1D
    // ========================================================================

    public static Conv1dImpl conv1d(String name, long inChannels, long outChannels, long... kernelSize) {
        return register(name, new Conv1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }

    public static Conv1dImpl conv1d(String name, long inChannels, long outChannels, long[] kernelSize, long[] stride) {
        return register(name, new Conv1dImpl(new Conv1dOptions(inChannels, outChannels, new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }

    public static Conv1dImpl Conv1d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new Conv1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }

    public static Conv1dImpl Conv1d(String name, long inChannels, long outChannels, long[] kernelSize, long[] stride) {
        return register(name, new Conv1dImpl(new Conv1dOptions(inChannels, outChannels, new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }


    public static Conv1dImpl conv1d(String name, Conv1dOptions options) {
        return register(name, new Conv1dImpl(options));
    }

    public static Conv1dImpl conv1d(long inChannels, long outChannels, long[] kernelSize) {
        return create(new Conv1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }

    public static Conv1dImpl Conv1d(long inChannels, long outChannels, long[] kernelSize, long[] stride) {
        return create(new Conv1dImpl(new Conv1dOptions(inChannels, outChannels, new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }

    public static Conv1dImpl Conv1d(long inChannels, long outChannels, long[] kernelSize, long[] stride,long[] padding) {
        var options = new Conv1dOptions(inChannels, outChannels, new LongPointer(kernelSize)).stride(new LongPointer(stride));
        options.padding().put(new LongPointer(padding));
        return create(new Conv1dImpl(options));
    }

    // ========================================================================
    // CONVOLUTION 2D
    // ========================================================================

    public static Conv2dImpl conv2d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new Conv2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static Conv2dImpl conv2d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new Conv2dImpl(new Conv2dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride))));
    }

    public static Conv2dImpl conv2d(String name, long inChannels, long outChannels, long kernelSize, long stride, long padding) {
        return register(name, new Conv2dImpl(new Conv2dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride)).padding(new Conv2dPadding(new LongPointer(padding, padding)))));
    }

    public static Conv2dImpl Conv2d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new Conv2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static Conv2dImpl Conv2d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new Conv2dImpl(new Conv2dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride))));
    }

    public static Conv2dImpl Conv2d(String name, long inChannels, long outChannels, long kernelSize, long stride, long padding) {
        return register(name, new Conv2dImpl(new Conv2dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride)).padding(new Conv2dPadding(new LongPointer(padding, padding)))));
    }

    public static Conv2dImpl conv2d(String name, Conv2dOptions options) {
        return register(name, new Conv2dImpl(options));
    }

    public static Conv2dImpl conv2d(long inChannels, long outChannels, long kernelSize) {
        return create(new Conv2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static Conv2dImpl Conv2d(long inChannels, long outChannels, long kernelSize) {
        return create(new Conv2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    // ========================================================================
    // CONVOLUTION 3D
    // ========================================================================

    public static Conv3dImpl conv3d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new Conv3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static Conv3dImpl conv3d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new Conv3dImpl(new Conv3dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)).stride(new LongPointer(stride, stride, stride))));
    }

    public static Conv3dImpl Conv3d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new Conv3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static Conv3dImpl Conv3d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new Conv3dImpl(new Conv3dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)).stride(new LongPointer(stride, stride, stride))));
    }

    public static Conv3dImpl conv3d(String name, Conv3dOptions options) {
        return register(name, new Conv3dImpl(options));
    }

    public static Conv3dImpl conv3d(long inChannels, long outChannels, long kernelSize) {
        return create(new Conv3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static Conv3dImpl Conv3d(long inChannels, long outChannels, long kernelSize) {
        return create(new Conv3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    // ========================================================================
    // CONV TRANSPOSE 1D
    // ========================================================================

    public static ConvTranspose1dImpl conv_transpose1d(String name, long inChannels, long outChannels, long... kernelSize) {
        return register(name, new ConvTranspose1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }

    public static ConvTranspose1dImpl conv_transpose1d(String name, long inChannels, long outChannels, long[] kernelSize, long... stride) {
        return register(name, new ConvTranspose1dImpl(new ConvTranspose1dOptions(inChannels, outChannels, new LongPointer(kernelSize))
                .stride(new LongPointer(stride))));
    }

    public static ConvTranspose1dImpl Conv_transpose1d(String name, long inChannels, long outChannels, long... kernelSize) {
        return register(name, new ConvTranspose1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }

    public static ConvTranspose1dImpl Conv_transpose1d(String name, long inChannels, long outChannels, long[] kernelSize, long[] stride) {
        return register(name, new ConvTranspose1dImpl(new ConvTranspose1dOptions(inChannels, outChannels, new LongPointer(kernelSize))
                .stride(new LongPointer(stride))));
    }
    public static ConvTranspose1dImpl conv_transpose1d(String name, ConvTranspose1dOptions options) {
        return register(name, new ConvTranspose1dImpl(options));
    }

    public static ConvTranspose1dImpl conv_transpose1d(long inChannels, long outChannels, long... kernelSize) {
        return create(new ConvTranspose1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }

    public static ConvTranspose1dImpl Conv_transpose1d(long inChannels, long outChannels, long... kernelSize) {
        return create(new ConvTranspose1dImpl(inChannels, outChannels, new LongPointer(kernelSize)));
    }
    // ========================================================================
    // CONV TRANSPOSE 2D
    // ========================================================================

    public static ConvTranspose2dImpl conv_transpose2d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new ConvTranspose2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static ConvTranspose2dImpl conv_transpose2d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new ConvTranspose2dImpl(new ConvTranspose2dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize))
                .stride(new LongPointer(stride, stride))));
    }

    public static ConvTranspose2dImpl Conv_transpose2d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new ConvTranspose2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static ConvTranspose2dImpl Conv_transpose2d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new ConvTranspose2dImpl(new ConvTranspose2dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize))
                .stride(new LongPointer(stride, stride))));
    }

    public static ConvTranspose2dImpl conv_transpose2d(String name, ConvTranspose2dOptions options) {
        return register(name, new ConvTranspose2dImpl(options));
    }

    public static ConvTranspose2dImpl conv_transpose2d(long inChannels, long outChannels, long kernelSize) {
        return create(new ConvTranspose2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static ConvTranspose2dImpl Conv_transpose2d(long inChannels, long outChannels, long kernelSize) {
        return create(new ConvTranspose2dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize)));
    }

    public static ConvTranspose2dImpl conv_transpose2d(ConvTranspose2dOptions options) {
        return create(new ConvTranspose2dImpl(options));
    }

    // ========================================================================
    // CONV TRANSPOSE 3D
    // ========================================================================


    public static ConvTranspose3dImpl conv_transpose3d(String name, ConvTranspose3dOptions options) {
        return register(name, new ConvTranspose3dImpl(options));
    }
    public static ConvTranspose3dImpl conv_transpose3d(ConvTranspose3dOptions options) {
        return create(new ConvTranspose3dImpl(options));
    }
    public static ConvTranspose3dImpl conv_transpose3d(long inChannels, long outChannels, long kernelSize) {
        return create(new ConvTranspose3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static ConvTranspose3dImpl conv_transpose3d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new ConvTranspose3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static ConvTranspose3dImpl conv_transpose3d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new ConvTranspose3dImpl(new ConvTranspose3dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize))
                .stride(new LongPointer(stride, stride, stride))));
    }

    public static ConvTranspose3dImpl Conv_transpose3d(long inChannels, long outChannels, long kernelSize) {
        return create(new ConvTranspose3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static ConvTranspose3dImpl Conv_transpose3d(String name, long inChannels, long outChannels, long kernelSize) {
        return register(name, new ConvTranspose3dImpl(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static ConvTranspose3dImpl Conv_transpose3d(String name, long inChannels, long outChannels, long kernelSize, long stride) {
        return register(name, new ConvTranspose3dImpl(new ConvTranspose3dOptions(inChannels, outChannels, new LongPointer(kernelSize, kernelSize, kernelSize))
                .stride(new LongPointer(stride, stride, stride))));
    }
    // ========================================================================
    // POOLING 1D
    // ========================================================================

    public static AvgPool1dImpl avg_pool1d(String name, long kernelSize) {
        return register(name, new AvgPool1dImpl(new LongPointer(kernelSize)));
    }

    public static AvgPool1dImpl avg_pool1d(String name, long kernelSize, long stride) {
        return register(name, new AvgPool1dImpl(new AvgPool1dOptions(new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }

    public static AvgPool1dImpl avg_pool1d(long kernelSize) {
        return create(new AvgPool1dImpl(new LongPointer(kernelSize)));
    }

    public static AvgPool1dImpl Avg_pool1d(String name, long kernelSize) {
        return register(name, new AvgPool1dImpl(new LongPointer(kernelSize)));
    }

    public static AvgPool1dImpl Avg_pool1d(String name, long kernelSize, long stride) {
        return register(name, new AvgPool1dImpl(new AvgPool1dOptions(new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }

    public static AvgPool1dImpl Avg_pool1d(long kernelSize) {
        return create(new AvgPool1dImpl(new LongPointer(kernelSize)));
    }

    public static AvgPool1dImpl avg_pool1d(String name, AvgPool1dOptions options) {
        return register(name, new AvgPool1dImpl(options));
    }
    public static AvgPool1dImpl avg_pool1d(AvgPool1dOptions options) {
        return create(new AvgPool1dImpl(options));
    }

    public static MaxPool1dImpl max_pool1d(String name, long kernelSize) {
        return register(name, new MaxPool1dImpl(new LongPointer(kernelSize)));
    }

    public static MaxPool1dImpl max_pool1d(String name, long kernelSize, long stride) {
        return register(name, new MaxPool1dImpl(new MaxPool1dOptions(new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }

    public static MaxPool1dImpl max_pool1d(long kernelSize) {
        return create(new MaxPool1dImpl(new LongPointer(kernelSize)));
    }

    public static MaxPool1dImpl Max_pool1d(String name, long kernelSize) {
        return register(name, new MaxPool1dImpl(new LongPointer(kernelSize)));
    }

    public static MaxPool1dImpl Max_pool1d(String name, long kernelSize, long stride) {
        return register(name, new MaxPool1dImpl(new MaxPool1dOptions(new LongPointer(kernelSize)).stride(new LongPointer(stride))));
    }

    public static MaxPool1dImpl Max_pool1d(long kernelSize) {
        return create(new MaxPool1dImpl(new LongPointer(kernelSize)));
    }

    public static MaxPool1dImpl max_pool1d(String name, MaxPool1dOptions options) {
        return register(name, new MaxPool1dImpl(options));
    }
    public static MaxPool1dImpl max_pool1d(MaxPool1dOptions options) {
        return create(new MaxPool1dImpl(options));
    }

    public static MaxUnpool1dImpl max_unpool1d(String name, long kernelSize) {
        return register(name, new MaxUnpool1dImpl(new LongPointer(kernelSize)));
    }

    public static MaxUnpool1dImpl max_unpool1d(long kernelSize) {
        return create(new MaxUnpool1dImpl(new LongPointer(kernelSize)));
    }

    public static MaxUnpool1dImpl max_unpool1d(String name, MaxUnpool1dOptions options) {
        return register(name, new MaxUnpool1dImpl(options));
    }
    public static MaxUnpool1dImpl max_unpool1d(MaxUnpool1dOptions options) {
        return create(new MaxUnpool1dImpl(options));
    }

    public static AdaptiveAvgPool1dImpl adaptive_avg_pool1d(String name, long outputSize) {

        return register(name, new AdaptiveAvgPool1dImpl(new AdaptiveAvgPool1dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveAvgPool1dImpl adaptive_avg_pool1d(long outputSize) {

        return create(new AdaptiveAvgPool1dImpl(new AdaptiveAvgPool1dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveAvgPool1dImpl adaptive_avg_pool1d(String name, AdaptiveAvgPool1dOptions options) {
        return register(name, new AdaptiveAvgPool1dImpl(options));
    }
    public static AdaptiveAvgPool1dImpl adaptive_avg_pool1d(AdaptiveAvgPool1dOptions options) {
        return create(new AdaptiveAvgPool1dImpl(options));
    }

    public static AdaptiveMaxPool1dImpl adaptive_max_pool1d(String name, long outputSize) {

        return register(name, new AdaptiveMaxPool1dImpl(new AdaptiveMaxPool1dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveMaxPool1dImpl adaptive_max_pool1d(long outputSize) {

        return create(new AdaptiveMaxPool1dImpl(new AdaptiveMaxPool1dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveMaxPool1dImpl adaptive_max_pool1d(String name, AdaptiveMaxPool1dOptions options) {
        return register(name, new AdaptiveMaxPool1dImpl(options));
    }
    public static AdaptiveMaxPool1dImpl adaptive_max_pool1d(AdaptiveMaxPool1dOptions options) {
        return create(new AdaptiveMaxPool1dImpl(options));
    }

    public static LPPool1dImpl lp_pool1d(String name, long kernelSize, double normType) {
        return register(name, new LPPool1dImpl(normType, new LongPointer(kernelSize)));
    }

    public static LPPool1dImpl lp_pool1d(long kernelSize, double normType) {
        return create(new LPPool1dImpl(normType, new LongPointer(kernelSize)));
    }

    public static LPPool1dImpl lp_pool1d(String name, LPPool1dOptions options) {
        return register(name, new LPPool1dImpl(options));
    }
    public static LPPool1dImpl lp_pool1d(LPPool1dOptions options) {
        return create(new LPPool1dImpl(options));
    }

    // ========================================================================
    // POOLING 2D
    // ========================================================================

    public static AvgPool2dImpl avg_pool2d(String name, long kernelSize) {
        return register(name, new AvgPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static AvgPool2dImpl avg_pool2d(String name, long kernelSize, long stride) {
        return register(name, new AvgPool2dImpl(new AvgPool2dOptions(new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride))));
    }

    public static AvgPool2dImpl avg_pool2d(long kernelSize) {
        return create(new AvgPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static AvgPool2dImpl Avg_pool2d(String name, long kernelSize) {
        return register(name, new AvgPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static AvgPool2dImpl Avg_pool2d(String name, long kernelSize, long stride) {
        return register(name, new AvgPool2dImpl(new AvgPool2dOptions(new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride))));
    }

    public static AvgPool2dImpl Avg_pool2d(long kernelSize) {
        return create(new AvgPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static AvgPool2dImpl avg_pool2d(String name, AvgPool2dOptions options) {
        return register(name, new AvgPool2dImpl(options));
    }
    public static AvgPool2dImpl avg_pool2d(AvgPool2dOptions options) {
        return create(new AvgPool2dImpl(options));
    }

    public static MaxPool2dImpl max_pool2d(String name, long kernelSize) {
        return register(name, new MaxPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static MaxPool2dImpl max_pool2d(String name, long kernelSize, long stride) {
        return register(name, new MaxPool2dImpl(new MaxPool2dOptions(new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride))));
    }

    public static MaxPool2dImpl max_pool2d(long kernelSize) {
        return create(new MaxPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static MaxPool2dImpl Max_pool2d(String name, long kernelSize) {
        return register(name, new MaxPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static MaxPool2dImpl Max_pool2d(String name, long kernelSize, long stride) {
        return register(name, new MaxPool2dImpl(new MaxPool2dOptions(new LongPointer(kernelSize, kernelSize)).stride(new LongPointer(stride, stride))));
    }

    public static MaxPool2dImpl Max_pool2d(long kernelSize) {
        return create(new MaxPool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static MaxPool2dImpl max_pool2d(String name, MaxPool2dOptions options) {
        return register(name, new MaxPool2dImpl(options));
    }
    public static MaxPool2dImpl max_pool2d(MaxPool2dOptions options) {
        return create(new MaxPool2dImpl(options));
    }

    public static MaxUnpool2dImpl max_unpool2d(String name, long kernelSize) {
        return register(name, new MaxUnpool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static MaxUnpool2dImpl max_unpool2d(long kernelSize) {
        return create(new MaxUnpool2dImpl(new LongPointer(kernelSize, kernelSize)));
    }

    public static MaxUnpool2dImpl max_unpool2d(String name, MaxUnpool2dOptions options) {
        return register(name, new MaxUnpool2dImpl(options));
    }
    public static MaxUnpool2dImpl max_unpool2d(MaxUnpool2dOptions options) {
        return create(new MaxUnpool2dImpl(options));
    }

    public static AdaptiveAvgPool2dImpl adaptive_avg_pool2d(String name, long outputSize) {

        return register(name, new AdaptiveAvgPool2dImpl(new AdaptiveAvgPool2dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveAvgPool2dImpl adaptive_avg_pool2d(long outputSize) {

        return create(new AdaptiveAvgPool2dImpl(new AdaptiveAvgPool2dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveAvgPool2dImpl adaptive_avg_pool2d(String name, AdaptiveAvgPool2dOptions options) {
        return register(name, new AdaptiveAvgPool2dImpl(options));
    }
    public static AdaptiveAvgPool2dImpl adaptive_avg_pool2d(AdaptiveAvgPool2dOptions options) {
        return create(new AdaptiveAvgPool2dImpl(options));
    }

    public static AdaptiveMaxPool2dImpl adaptive_max_pool2d(String name, long outputSize) {

        return register(name, new AdaptiveMaxPool2dImpl(new AdaptiveMaxPool2dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveMaxPool2dImpl adaptive_max_pool2d(long outputSize) {

        return create(new AdaptiveMaxPool2dImpl(new AdaptiveMaxPool2dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveMaxPool2dImpl adaptive_max_pool2d(String name, AdaptiveMaxPool2dOptions options) {
        return register(name, new AdaptiveMaxPool2dImpl(options));
    }
    public static AdaptiveMaxPool2dImpl adaptive_max_pool2d(AdaptiveMaxPool2dOptions options) {
        return create(new AdaptiveMaxPool2dImpl(options));
    }

    public static LPPool2dImpl lp_pool2d(String name, long kernelSize, double normType) {
        return register(name, new LPPool2dImpl(normType, new LongPointer(kernelSize, kernelSize)));
    }

    public static LPPool2dImpl lp_pool2d(long kernelSize, double normType) {
        return create(new LPPool2dImpl(normType, new LongPointer(kernelSize, kernelSize)));
    }

    public static LPPool2dImpl lp_pool2d(String name, LPPool2dOptions options) {
        return register(name, new LPPool2dImpl(options));
    }
    public static LPPool2dImpl lp_pool2d(LPPool2dOptions options) {
        return create(new LPPool2dImpl(options));
    }

//    public static FractionalMaxPool2dImpl fractional_max_pool2d(String name, long kernelSize) {
//        return register(name, new FractionalMaxPool2dImpl(new LongPointer(kernelSize, kernelSize)));
//    }
//
//    public static FractionalMaxPool2dImpl fractional_max_pool2d(long kernelSize) {
//        return create(new FractionalMaxPool2dImpl(new LongPointer(kernelSize, kernelSize)));
//    }

    public static FractionalMaxPool2dImpl fractional_max_pool2d(String name, FractionalMaxPool2dOptions options) {
        return register(name, new FractionalMaxPool2dImpl(options));
    }
    public static FractionalMaxPool2dImpl fractional_max_pool2d(FractionalMaxPool2dOptions options) {
        return create(new FractionalMaxPool2dImpl(options));
    }

    // ========================================================================
    // POOLING 3D
    // ========================================================================

    public static AvgPool3dImpl avg_pool3d(String name, long kernelSize) {
        return register(name, new AvgPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static AvgPool3dImpl avg_pool3d(String name, long kernelSize, long stride) {
        return register(name, new AvgPool3dImpl(new AvgPool3dOptions(new LongPointer(kernelSize, kernelSize, kernelSize)).stride(new LongPointer(stride, stride, stride))));
    }

    public static AvgPool3dImpl avg_pool3d(long kernelSize) {
        return create(new AvgPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static AvgPool3dImpl Avg_pool3d(String name, long kernelSize) {
        return register(name, new AvgPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static AvgPool3dImpl Avg_pool3d(String name, long kernelSize, long stride) {
        return register(name, new AvgPool3dImpl(new AvgPool3dOptions(new LongPointer(kernelSize, kernelSize, kernelSize)).stride(new LongPointer(stride, stride, stride))));
    }

    public static AvgPool3dImpl Avg_pool3d(long kernelSize) {
        return create(new AvgPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static AvgPool3dImpl avg_pool3d(String name, AvgPool3dOptions options) {
        return register(name, new AvgPool3dImpl(options));
    }
    public static AvgPool3dImpl avg_pool3d(AvgPool3dOptions options) {
        return create(new AvgPool3dImpl(options));
    }

    public static MaxPool3dImpl max_pool3d(String name, long kernelSize) {
        return register(name, new MaxPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static MaxPool3dImpl max_pool3d(String name, long kernelSize, long stride) {
        return register(name, new MaxPool3dImpl(new MaxPool3dOptions(new LongPointer(kernelSize, kernelSize, kernelSize)).stride(new LongPointer(stride, stride, stride))));
    }

    public static MaxPool3dImpl max_pool3d(long kernelSize) {
        return create(new MaxPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static MaxPool3dImpl Max_pool3d(String name, long kernelSize) {
        return register(name, new MaxPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static MaxPool3dImpl Max_pool3d(String name, long kernelSize, long stride) {
        return register(name, new MaxPool3dImpl(new MaxPool3dOptions(new LongPointer(kernelSize, kernelSize, kernelSize)).stride(new LongPointer(stride, stride, stride))));
    }

    public static MaxPool3dImpl Max_pool3d(long kernelSize) {
        return create(new MaxPool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static MaxPool3dImpl max_pool3d(String name, MaxPool3dOptions options) {
        return register(name, new MaxPool3dImpl(options));
    }
    public static MaxPool3dImpl max_pool3d(MaxPool3dOptions options) {
        return create(new MaxPool3dImpl(options));
    }

    public static MaxUnpool3dImpl max_unpool3d(String name, long kernelSize) {
        return register(name, new MaxUnpool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static MaxUnpool3dImpl max_unpool3d(long kernelSize) {
        return create(new MaxUnpool3dImpl(new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static MaxUnpool3dImpl max_unpool3d(String name, MaxUnpool3dOptions options) {
        return register(name, new MaxUnpool3dImpl(options));
    }
    public static MaxUnpool3dImpl max_unpool3d(MaxUnpool3dOptions options) {
        return create(new MaxUnpool3dImpl(options));
    }

    public static AdaptiveAvgPool3dImpl adaptive_avg_pool3d(String name, long outputSize) {

        return register(name, new AdaptiveAvgPool3dImpl(new AdaptiveAvgPool3dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveAvgPool3dImpl adaptive_avg_pool3d(long outputSize) {

        return create(new AdaptiveAvgPool3dImpl(new AdaptiveAvgPool3dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveAvgPool3dImpl adaptive_avg_pool3d(String name, AdaptiveAvgPool3dOptions options) {
        return register(name, new AdaptiveAvgPool3dImpl(options));
    }
    public static AdaptiveAvgPool3dImpl adaptive_avg_pool3d(AdaptiveAvgPool3dOptions options) {
        return create(new AdaptiveAvgPool3dImpl(options));
    }

    public static AdaptiveMaxPool3dImpl adaptive_max_pool3d(String name, long outputSize) {

        return register(name, new AdaptiveMaxPool3dImpl(new AdaptiveMaxPool3dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveMaxPool3dImpl adaptive_max_pool3d(long outputSize) {

        return create(new AdaptiveMaxPool3dImpl(new AdaptiveMaxPool3dOptions(new LongOptional(outputSize))));
    }

    public static AdaptiveMaxPool3dImpl adaptive_max_pool3d(String name, AdaptiveMaxPool3dOptions options) {
        return register(name, new AdaptiveMaxPool3dImpl(options));
    }
    public static AdaptiveMaxPool3dImpl adaptive_max_pool3d(AdaptiveMaxPool3dOptions options) {
        return create(new AdaptiveMaxPool3dImpl(options));
    }

    public static LPPool3dImpl lp_pool3d(String name, long kernelSize, double normType) {
        return register(name, new LPPool3dImpl(normType, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static LPPool3dImpl lp_pool3d(long kernelSize, double normType) {
        return create(new LPPool3dImpl(normType, new LongPointer(kernelSize, kernelSize, kernelSize)));
    }

    public static LPPool3dImpl lp_pool3d(String name, LPPool3dOptions options) {
        return register(name, new LPPool3dImpl(options));
    }
    public static LPPool3dImpl lp_pool3d(LPPool3dOptions options) {
        return create(new LPPool3dImpl(options));
    }

    public static FractionalMaxPool3dImpl fractional_max_pool3d(String name, long kernelSize, long ... outputSize) {
        return register(name, new FractionalMaxPool3dImpl(new FractionalMaxPool3dOptions(new LongPointer(kernelSize, kernelSize, kernelSize)).output_size(new LongExpandingArrayOptional(new LongPointer(outputSize)))));
    }

    public static FractionalMaxPool3dImpl fractional_max_pool3d(long kernelSize, long ... outputSize) {
        return create(new FractionalMaxPool3dImpl(new FractionalMaxPool3dOptions(new LongPointer(kernelSize, kernelSize, kernelSize)).output_size(new LongExpandingArrayOptional(new LongPointer(outputSize)))));
    }

    public static FractionalMaxPool3dImpl fractional_max_pool3d(String name, FractionalMaxPool3dOptions options) {
        return register(name, new FractionalMaxPool3dImpl(options));
    }
    public static FractionalMaxPool3dImpl fractional_max_pool3d(FractionalMaxPool3dOptions options) {
        return create(new FractionalMaxPool3dImpl(options));
    }

    public static FractionalMaxPool2dImpl fractional_max_pool2d(String name, long kernelSize, long ... outputSize) {
        return register(name, new FractionalMaxPool2dImpl(new FractionalMaxPool2dOptions(new LongPointer(kernelSize, kernelSize)).output_size(new LongExpandingArrayOptional(new LongPointer(outputSize)))));
    }

    public static FractionalMaxPool2dImpl fractional_max_pool2d(long kernelSize, long ... outputSize) {
        return create(new FractionalMaxPool2dImpl(new FractionalMaxPool2dOptions(new LongPointer(kernelSize, kernelSize)).output_size(new LongExpandingArrayOptional(new LongPointer(outputSize)))));
    }

//    public static FractionalMaxPool2dImpl fractional_max_pool2d(String name, FractionalMaxPool2dOptions options) {
//        return register(name, new FractionalMaxPool2dImpl(options));
//    }
//    public static FractionalMaxPool2dImpl fractional_max_pool2d(FractionalMaxPool2dOptions options) {
//        return create(new FractionalMaxPool2dImpl(options));
//    }

    // ========================================================================
    // PADDING
    // ========================================================================

    // ReflectionPad
    public static ReflectionPad1dImpl reflection_pad1d(String name, long padding) {
        return register(name, new ReflectionPad1dImpl(new LongPointer(padding, padding)));
    }

    public static ReflectionPad1dImpl reflection_pad1d(long padding) {
        return create(new ReflectionPad1dImpl(new LongPointer(padding, padding)));
    }

    public static ReflectionPad1dImpl reflection_pad1d(String name, ReflectionPad1dOptions options) {
        return register(name, new ReflectionPad1dImpl(options));
    }
    public static ReflectionPad1dImpl reflection_pad1d(ReflectionPad1dOptions options) {
        return create(new ReflectionPad1dImpl(options));
    }

    public static ReflectionPad2dImpl reflection_pad2d(String name, long padding) {
        return register(name, new ReflectionPad2dImpl(new LongPointer(padding, padding, padding, padding)));
    }

    public static ReflectionPad2dImpl reflection_pad2d(String name, long... padding) {
        return register(name, new ReflectionPad2dImpl(new LongPointer(padding)));
    }

    public static ReflectionPad2dImpl reflection_pad2d(long padding) {
        return create(new ReflectionPad2dImpl(new LongPointer(padding, padding, padding, padding)));
    }

    public static ReflectionPad2dImpl reflection_pad2d(String name, ReflectionPad2dOptions options) {
        return register(name, new ReflectionPad2dImpl(options));
    }
    public static ReflectionPad2dImpl reflection_pad2d(ReflectionPad2dOptions options) {
        return create(new ReflectionPad2dImpl(options));
    }

    public static ReflectionPad3dImpl reflection_pad3d(String name, long padding) {
        return register(name, new ReflectionPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding)));
    }

    public static ReflectionPad3dImpl reflection_pad3d(String name, long... padding) {
        return register(name, new ReflectionPad3dImpl(new LongPointer(padding)));
    }

    public static ReflectionPad3dImpl reflection_pad3d(long padding) {
        return create(new ReflectionPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding)));
    }

    public static ReflectionPad3dImpl reflection_pad3d(long... padding) {
        return create(new ReflectionPad3dImpl(new LongPointer(padding)));
    }

    public static ReflectionPad3dImpl reflection_pad3d(String name, ReflectionPad3dOptions options) {
        return register(name, new ReflectionPad3dImpl(options));
    }
    public static ReflectionPad3dImpl reflection_pad3d(ReflectionPad3dOptions options) {
        return create(new ReflectionPad3dImpl(options));
    }

    // ReplicationPad
    public static ReplicationPad1dImpl replication_pad1d(String name, long padding) {
        return register(name, new ReplicationPad1dImpl(new LongPointer(padding, padding)));
    }

    public static ReplicationPad1dImpl replication_pad1d(long padding) {
        return create(new ReplicationPad1dImpl(new LongPointer(padding, padding)));
    }

    public static ReplicationPad1dImpl replication_pad1d(String name, ReplicationPad1dOptions options) {
        return register(name, new ReplicationPad1dImpl(options));
    }
    public static ReplicationPad1dImpl replication_pad1d(ReplicationPad1dOptions options) {
        return create(new ReplicationPad1dImpl(options));
    }

    public static ReplicationPad2dImpl replication_pad2d(String name, long padding) {
        return register(name, new ReplicationPad2dImpl(new LongPointer(padding, padding, padding, padding)));
    }

    public static ReplicationPad2dImpl replication_pad2d(String name, long... padding) {
        return register(name, new ReplicationPad2dImpl(new LongPointer(padding)));
    }

    public static ReplicationPad2dImpl replication_pad2d(long padding) {
        return create(new ReplicationPad2dImpl(new LongPointer(padding, padding, padding, padding)));
    }

    public static ReplicationPad2dImpl replication_pad2d(String name, ReplicationPad2dOptions options) {
        return register(name, new ReplicationPad2dImpl(options));
    }
    public static ReplicationPad2dImpl replication_pad2d(ReplicationPad2dOptions options) {
        return create(new ReplicationPad2dImpl(options));
    }

    public static ReplicationPad3dImpl replication_pad3d(String name, long padding) {
        return register(name, new ReplicationPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding)));
    }

    public static ReplicationPad3dImpl replication_pad3d(String name, long... padding) {
        return register(name, new ReplicationPad3dImpl(new LongPointer(padding)));
    }

    public static ReplicationPad3dImpl replication_pad3d(long padding) {
        return create(new ReplicationPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding)));
    }

    public static ReplicationPad3dImpl replication_pad3d(long... padding) {
        return create(new ReplicationPad3dImpl(new LongPointer(padding)));
    }

    public static ReplicationPad3dImpl replication_pad3d(String name, ReplicationPad3dOptions options) {
        return register(name, new ReplicationPad3dImpl(options));
    }
    public static ReplicationPad3dImpl replication_pad3d(ReplicationPad3dOptions options) {
        return create(new ReplicationPad3dImpl(options));
    }

    // ConstantPad
    public static ConstantPad1dImpl constant_pad1d(String name, long padding, float value) {
        return register(name, new ConstantPad1dImpl(new LongPointer(padding, padding), value));
    }

    public static ConstantPad1dImpl constant_pad1d(long padding, float value) {
        return create(new ConstantPad1dImpl(new LongPointer(padding, padding), value));
    }

    public static ConstantPad1dImpl constant_pad1d(String name, ConstantPad1dOptions options) {
        return register(name, new ConstantPad1dImpl(options));
    }
    public static ConstantPad1dImpl constant_pad1d(ConstantPad1dOptions options) {
        return create(new ConstantPad1dImpl(options));
    }

    public static ConstantPad2dImpl constant_pad2d(String name, long padding, float value) {
        return register(name, new ConstantPad2dImpl(new LongPointer(padding, padding, padding, padding), value));
    }

    public static ConstantPad2dImpl constant_pad2d(String name, long... padding) {
        return register(name, new ConstantPad2dImpl(new LongPointer(padding), 0));
    }

    public static ConstantPad2dImpl constant_pad2d(long padding, float value) {
        return create(new ConstantPad2dImpl(new LongPointer(padding, padding, padding, padding), value));
    }

    public static ConstantPad2dImpl constant_pad2d(String name, ConstantPad2dOptions options) {
        return register(name, new ConstantPad2dImpl(options));
    }
    public static ConstantPad2dImpl constant_pad2d(ConstantPad2dOptions options) {
        return create(new ConstantPad2dImpl(options));
    }

//    public static ConstantPad3dImpl constant_pad3d(String name, long... padding) {
//        return register(name, new ConstantPad3dImpl(new LongPointer(padding), 0));
//    }

    public static ConstantPad3dImpl constant_pad3d(String name, long... padding) {
        return register(name, new ConstantPad3dImpl(new LongPointer(padding), 0));
    }

    public static ConstantPad3dImpl constant_pad3d(long padding, float value) {
        return create(new ConstantPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding), value));
    }

    public static ConstantPad3dImpl constant_pad3d(String name, ConstantPad3dOptions options) {
        return register(name, new ConstantPad3dImpl(options));
    }
    public static ConstantPad3dImpl constant_pad3d(ConstantPad3dOptions options) {
        return create(new ConstantPad3dImpl(options));
    }

    // ZeroPad
    public static ZeroPad1dImpl zero_pad1d(String name, long padding) {
        return register(name, new ZeroPad1dImpl(new LongPointer(padding, padding)));
    }

    public static ZeroPad1dImpl zero_pad1d(long padding) {
        return create(new ZeroPad1dImpl(new LongPointer(padding, padding)));
    }

    public static ZeroPad1dImpl zero_pad1d(String name, ZeroPad1dOptions options) {
        return register(name, new ZeroPad1dImpl(options));
    }
    public static ZeroPad1dImpl zero_pad1d(ZeroPad1dOptions options) {
        return create(new ZeroPad1dImpl(options));
    }

    public static ZeroPad2dImpl zero_pad2d(String name, long padding) {
        return register(name, new ZeroPad2dImpl(new LongPointer(padding, padding, padding, padding)));
    }

    public static ZeroPad2dImpl zero_pad2d(long padding) {
        return create(new ZeroPad2dImpl(new LongPointer(padding, padding, padding, padding)));
    }

    public static ZeroPad2dImpl zero_pad2d(String name, ZeroPad2dOptions options) {
        return register(name, new ZeroPad2dImpl(options));
    }
    public static ZeroPad2dImpl zero_pad2d(ZeroPad2dOptions options) {
        return create(new ZeroPad2dImpl(options));
    }

    public static ZeroPad3dImpl zero_pad3d(String name, long padding) {
        return register(name, new ZeroPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding)));
    }

    public static ZeroPad3dImpl zero_pad3d(long padding) {
        return create(new ZeroPad3dImpl(new LongPointer(padding, padding, padding, padding, padding, padding)));
    }

    public static ZeroPad3dImpl zero_pad3d(String name, ZeroPad3dOptions options) {
        return register(name, new ZeroPad3dImpl(options));
    }
    public static ZeroPad3dImpl zero_pad3d(ZeroPad3dOptions options) {
        return create(new ZeroPad3dImpl(options));
    }

    // ========================================================================
    // NORMALIZATION
    // ========================================================================

    // BatchNorm
    public static BatchNorm1dImpl batch_norm1d(String name, long numFeatures) {
        return register(name, new BatchNorm1dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm1dImpl batch_norm1d(String name, long numFeatures, float momentum, float eps) {
        return register(name, new BatchNorm1dImpl(new BatchNormOptions(numFeatures).momentum(new DoubleOptional(momentum)).eps(eps)));
    }

    public static BatchNorm1dImpl batch_norm1d(long numFeatures) {
        return create(new BatchNorm1dImpl(new BatchNormOptions(numFeatures)));
    }


    public static BatchNorm1dImpl BatchNorm1d(String name, long numFeatures) {
        return register(name, new BatchNorm1dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm1dImpl BatchNorm1d(String name, long numFeatures, float momentum, float eps) {
        return register(name, new BatchNorm1dImpl(new BatchNormOptions(numFeatures).momentum(new DoubleOptional(momentum)).eps(eps)));
    }

    public static BatchNorm1dImpl BatchNorm1d(long numFeatures) {
        return create(new BatchNorm1dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm1dImpl batch_norm1d(String name, BatchNormOptions options) {
        return register(name, new BatchNorm1dImpl(options));
    }
    public static BatchNorm1dImpl batch_norm1d(BatchNormOptions options) {
        return create(new BatchNorm1dImpl(options));
    }

    public static BatchNorm2dImpl batch_norm2d(String name, long numFeatures) {
        return register(name, new BatchNorm2dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm2dImpl batch_norm2d(String name, long numFeatures, float momentum, float eps) {
        return register(name, new BatchNorm2dImpl(new BatchNormOptions(numFeatures).momentum(new DoubleOptional(momentum)).eps(eps)));
    }

    public static BatchNorm2dImpl batch_norm2d(long numFeatures) {
        return create(new BatchNorm2dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm2dImpl BatchNorm2d(String name, long numFeatures) {
        return register(name, new BatchNorm2dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm2dImpl BatchNorm2d(String name, long numFeatures, float momentum, float eps) {
        return register(name, new BatchNorm2dImpl(new BatchNormOptions(numFeatures).momentum(new DoubleOptional(momentum)).eps(eps)));
    }

    public static BatchNorm2dImpl BatchNorm2d(long numFeatures) {
        return create(new BatchNorm2dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm2dImpl batch_norm2d(String name, BatchNormOptions options) {
        return register(name, new BatchNorm2dImpl(options));
    }
    public static BatchNorm2dImpl batch_norm2d(BatchNormOptions options) {
        return create(new BatchNorm2dImpl(options));
    }

    public static BatchNorm3dImpl batch_norm3d(String name, long numFeatures) {
        return register(name, new BatchNorm3dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm3dImpl batch_norm3d(String name, long numFeatures, float momentum, float eps) {
        return register(name, new BatchNorm3dImpl(new BatchNormOptions(numFeatures).momentum(new DoubleOptional(momentum)).eps(eps)));
    }

    public static BatchNorm3dImpl batch_norm3d(long numFeatures) {
        return create(new BatchNorm3dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm3dImpl BatchNorm3d(String name, long numFeatures) {
        return register(name, new BatchNorm3dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm3dImpl BatchNorm3d(String name, long numFeatures, float momentum, float eps) {
        return register(name, new BatchNorm3dImpl(new BatchNormOptions(numFeatures).momentum(new DoubleOptional(momentum)).eps(eps)));
    }

    public static BatchNorm3dImpl BatchNorm3d(long numFeatures) {
        return create(new BatchNorm3dImpl(new BatchNormOptions(numFeatures)));
    }

    public static BatchNorm3dImpl batch_norm3d(String name, BatchNormOptions options) {
        return register(name, new BatchNorm3dImpl(options));
    }
    public static BatchNorm3dImpl batch_norm3d(BatchNormOptions options) {
        return create(new BatchNorm3dImpl(options));
    }

    // InstanceNorm
    public static InstanceNorm1dImpl instance_norm1d(String name, long numFeatures) {
        return register(name, new InstanceNorm1dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm1dImpl instance_norm1d(long numFeatures) {
        return create(new InstanceNorm1dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm1dImpl InstanceNorm1d(String name, long numFeatures) {
        return register(name, new InstanceNorm1dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm1dImpl InstanceNorm1d(long numFeatures) {
        return create(new InstanceNorm1dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm1dImpl instance_norm1d(String name, InstanceNormOptions options) {
        return register(name, new InstanceNorm1dImpl(options));
    }
    public static InstanceNorm1dImpl instance_norm1d(InstanceNormOptions options) {
        return create(new InstanceNorm1dImpl(options));
    }

    public static InstanceNorm2dImpl instance_norm2d(String name, long numFeatures) {
        return register(name, new InstanceNorm2dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm2dImpl instance_norm2d(long numFeatures) {
        return create(new InstanceNorm2dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm2dImpl InstanceNorm2d(String name, long numFeatures) {
        return register(name, new InstanceNorm2dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm2dImpl InstanceNorm2d(long numFeatures) {
        return create(new InstanceNorm2dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm2dImpl instance_norm2d(String name, InstanceNormOptions options) {
        return register(name, new InstanceNorm2dImpl(options));
    }
    public static InstanceNorm2dImpl instance_norm2d(InstanceNormOptions options) {
        return create(new InstanceNorm2dImpl(options));
    }

    public static InstanceNorm3dImpl instance_norm3d(String name, long numFeatures) {
        return register(name, new InstanceNorm3dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm3dImpl instance_norm3d(long numFeatures) {
        return create(new InstanceNorm3dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm3dImpl InstanceNorm3d(String name, long numFeatures) {
        return register(name, new InstanceNorm3dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm3dImpl InstanceNorm3d(long numFeatures) {
        return create(new InstanceNorm3dImpl(new InstanceNormOptions(numFeatures)));
    }

    public static InstanceNorm3dImpl instance_norm3d(String name, InstanceNormOptions options) {
        return register(name, new InstanceNorm3dImpl(options));
    }
    public static InstanceNorm3dImpl instance_norm3d(InstanceNormOptions options) {
        return create(new InstanceNorm3dImpl(options));
    }

    // LayerNorm
    public static LayerNormImpl layer_norm(String name, long... normalizedShape) {
        LongVector vec = new LongVector(normalizedShape);
        return register(name, new LayerNormImpl(vec));
    }

    public static LayerNormImpl layer_norm(String name, LayerNormOptions options) {
        return register(name, new LayerNormImpl(options));
    }

    public static LayerNormImpl layer_norm(long... normalizedShape) {
        LongVector vec = new LongVector(normalizedShape);
        return create(new LayerNormImpl(vec));
    }

    public static LayerNormImpl LayerNorm(String name, long... normalizedShape) {
        LongVector vec = new LongVector(normalizedShape);
        return register(name, new LayerNormImpl(vec));
    }

    public static LayerNormImpl LayerNorm(String name, LayerNormOptions options) {
        return register(name, new LayerNormImpl(options));
    }

    public static LayerNormImpl LayerNorm(long... normalizedShape) {
        LongVector vec = new LongVector(normalizedShape);
        return create(new LayerNormImpl(vec));
    }

    public static LayerNormImpl layer_norm(LayerNormOptions options) {
        return create(new LayerNormImpl(options));
    }

    // GroupNorm
    public static GroupNormImpl GroupNorm(String name, long numGroups, long numChannels) {
        return register(name, new GroupNormImpl(numGroups, numChannels));
    }

    public static GroupNormImpl GroupNorm(String name, long numGroups, long numChannels, float eps) {
        return register(name, new GroupNormImpl(new GroupNormOptions(numGroups, numChannels).eps(eps)));
    }

    public static GroupNormImpl GroupNorm(long numGroups, long numChannels) {
        return create(new GroupNormImpl(numGroups, numChannels));
    }


    public static GroupNormImpl group_norm(String name, long numGroups, long numChannels) {
        return register(name, new GroupNormImpl(numGroups, numChannels));
    }

    public static GroupNormImpl group_norm(String name, long numGroups, long numChannels, float eps) {
        return register(name, new GroupNormImpl(new GroupNormOptions(numGroups, numChannels).eps(eps)));
    }

    public static GroupNormImpl group_norm(long numGroups, long numChannels) {
        return create(new GroupNormImpl(numGroups, numChannels));
    }

    public static GroupNormImpl group_norm(String name, GroupNormOptions options) {
        return register(name, new GroupNormImpl(options));
    }
    public static GroupNormImpl group_norm(GroupNormOptions options) {
        return create(new GroupNormImpl(options));
    }

    // LocalResponseNorm
    public static LocalResponseNormImpl local_response_norm(String name, long size) {
        return register(name, new LocalResponseNormImpl(size));
    }

    public static LocalResponseNormImpl local_response_norm(String name, long size, float alpha, float beta, float k) {
        return register(name, new LocalResponseNormImpl(new LocalResponseNormOptions(size).alpha(alpha).beta(beta).k(k)));
    }

    public static LocalResponseNormImpl LocalResponseNorm(long size) {
        return create(new LocalResponseNormImpl(size));
    }

    public static LocalResponseNormImpl LocalResponseNorm(String name, long size) {
        return register(name, new LocalResponseNormImpl(size));
    }

    public static LocalResponseNormImpl LocalResponseNorm(String name, long size, float alpha, float beta, float k) {
        return register(name, new LocalResponseNormImpl(new LocalResponseNormOptions(size).alpha(alpha).beta(beta).k(k)));
    }

    public static LocalResponseNormImpl local_response_norm(long size) {
        return create(new LocalResponseNormImpl(size));
    }

    public static LocalResponseNormImpl local_response_norm(String name, LocalResponseNormOptions options) {
        return register(name, new LocalResponseNormImpl(options));
    }
    public static LocalResponseNormImpl local_response_norm(LocalResponseNormOptions options) {
        return create(new LocalResponseNormImpl(options));
    }

    // CrossMapLRN2d
    public static CrossMapLRN2dImpl cross_map_lrn2d(String name, long size) {
        return register(name, new CrossMapLRN2dImpl(size));
    }

    public static CrossMapLRN2dImpl cross_map_lrn2d(long size) {
        return create(new CrossMapLRN2dImpl(size));
    }

    public static CrossMapLRN2dImpl cross_map_lrn2d(String name, CrossMapLRN2dOptions options) {
        return register(name, new CrossMapLRN2dImpl(options));
    }
    public static CrossMapLRN2dImpl cross_map_lrn2d(CrossMapLRN2dOptions options) {
        return create(new CrossMapLRN2dImpl(options));
    }

    // ========================================================================
    // ACTIVATIONS
    // ========================================================================

    public static ReLUImpl relu(String name) {
        return register(name, new ReLUImpl());
    }

    public static ReLUImpl relu(String name, boolean inplace) {
        return register(name, new ReLUImpl(new ReLUOptions().inplace(inplace)));
    }

    public static ReLUImpl relu() {
        return create(new ReLUImpl());
    }

    public static ReLUImpl ReLU(String name) {
        return register(name, new ReLUImpl());
    }

    public static ReLUImpl ReLU(String name, boolean inplace) {
        return register(name, new ReLUImpl(new ReLUOptions().inplace(inplace)));
    }

    public static ReLUImpl ReLU() {
        return create(new ReLUImpl());
    }

    public static ReLUImpl relu(String name, ReLUOptions options) {
        return register(name, new ReLUImpl(options));
    }
    public static ReLUImpl relu(ReLUOptions options) {
        return create(new ReLUImpl(options));
    }

    public static ReLU6Impl relu6(String name) {
        return register(name, new ReLU6Impl());
    }

    public static ReLU6Impl relu6(String name, boolean inplace) {
        return register(name, new ReLU6Impl(new ReLU6Options().inplace(inplace)));
    }

    public static ReLU6Impl relu6() {
        return create(new ReLU6Impl());
    }

    public static ReLU6Impl ReLU6(String name) {
        return register(name, new ReLU6Impl());
    }

    public static ReLU6Impl ReLU6(String name, boolean inplace) {
        return register(name, new ReLU6Impl(new ReLU6Options().inplace(inplace)));
    }

    public static ReLU6Impl ReLU6() {
        return create(new ReLU6Impl());
    }


    public static ReLU6Impl relu6(String name, ReLU6Options options) {
        return register(name, new ReLU6Impl(options));
    }
    public static ReLU6Impl relu6(ReLU6Options options) {
        return create(new ReLU6Impl(options));
    }

    public static RReLUImpl rrelu(String name) {
        return register(name, new RReLUImpl());
    }

    public static RReLUImpl rrelu(String name, float lower, float upper) {
        return register(name, new RReLUImpl(new RReLUOptions().lower(lower).upper(upper)));
    }

    public static RReLUImpl rrelu() {
        return create(new RReLUImpl());
    }

    public static RReLUImpl RReLU(String name) {
        return register(name, new RReLUImpl());
    }

    public static RReLUImpl RReLU(String name, float lower, float upper) {
        return register(name, new RReLUImpl(new RReLUOptions().lower(lower).upper(upper)));
    }

    public static RReLUImpl RReLU() {
        return create(new RReLUImpl());
    }

    public static RReLUImpl rrelu(String name, RReLUOptions options) {
        return register(name, new RReLUImpl(options));
    }
    public static RReLUImpl rrelu(RReLUOptions options) {
        return create(new RReLUImpl(options));
    }

    public static LeakyReLUImpl leaky_relu(String name) {
        return register(name, new LeakyReLUImpl());
    }

    public static LeakyReLUImpl leaky_relu(String name, float negativeSlope) {
        return register(name, new LeakyReLUImpl(new LeakyReLUOptions().negative_slope(negativeSlope)));
    }

    public static LeakyReLUImpl leaky_relu(String name, float negativeSlope, boolean inplace) {
        return register(name, new LeakyReLUImpl(new LeakyReLUOptions().negative_slope(negativeSlope).inplace(inplace)));
    }

    public static LeakyReLUImpl leaky_relu() {
        return create(new LeakyReLUImpl());
    }

    public static LeakyReLUImpl LeakyReLU(String name) {
        return register(name, new LeakyReLUImpl());
    }

    public static LeakyReLUImpl LeakyReLU(String name, float negativeSlope) {
        return register(name, new LeakyReLUImpl(new LeakyReLUOptions().negative_slope(negativeSlope)));
    }

    public static LeakyReLUImpl LeakyReLU(String name, float negativeSlope, boolean inplace) {
        return register(name, new LeakyReLUImpl(new LeakyReLUOptions().negative_slope(negativeSlope).inplace(inplace)));
    }

    public static LeakyReLUImpl LeakyReLU() {
        return create(new LeakyReLUImpl());
    }

    public static LeakyReLUImpl leaky_relu(String name, LeakyReLUOptions options) {
        return register(name, new LeakyReLUImpl(options));
    }
    public static LeakyReLUImpl leaky_relu(LeakyReLUOptions options) {
        return create(new LeakyReLUImpl(options));
    }

    public static PReLUImpl prelu(String name) {
        return register(name, new PReLUImpl());
    }

    public static PReLUImpl prelu(String name, long numParameters, float init) {
        return register(name, new PReLUImpl(new PReLUOptions(numParameters).init(init)));
    }

    public static PReLUImpl prelu() {
        return create(new PReLUImpl());
    }

    public static PReLUImpl prelu(String name, PReLUOptions options) {
        return register(name, new PReLUImpl(options));
    }
    public static PReLUImpl prelu(PReLUOptions options) {
        return create(new PReLUImpl(options));
    }

    public static ELUImpl elu(String name) {
        return register(name, new ELUImpl());
    }

    public static ELUImpl elu(String name, float alpha) {
        return register(name, new ELUImpl(new ELUOptions().alpha(alpha)));
    }

    public static ELUImpl elu(String name, float alpha, boolean inplace) {
        return register(name, new ELUImpl(new ELUOptions().alpha(alpha).inplace(inplace)));
    }

    public static ELUImpl elu() {
        return create(new ELUImpl());
    }

    public static ELUImpl elu(String name, ELUOptions options) {
        return register(name, new ELUImpl(options));
    }
    public static ELUImpl elu(ELUOptions options) {
        return create(new ELUImpl(options));
    }

    public static CELUImpl celu(String name) {
        return register(name, new CELUImpl());
    }

    public static CELUImpl celu(String name, float alpha) {
        return register(name, new CELUImpl(new CELUOptions().alpha(alpha)));
    }

    public static CELUImpl celu() {
        return create(new CELUImpl());
    }

    public static CELUImpl celu(String name, CELUOptions options) {
        return register(name, new CELUImpl(options));
    }
    public static CELUImpl celu(CELUOptions options) {
        return create(new CELUImpl(options));
    }

    public static SELUImpl selu(String name) {
        return register(name, new SELUImpl());
    }

    public static SELUImpl selu(String name, boolean inplace) {
        return register(name, new SELUImpl(new SELUOptions().inplace(inplace)));
    }

    public static SELUImpl selu() {
        return create(new SELUImpl());
    }

    public static SELUImpl selu(String name, SELUOptions options) {
        return register(name, new SELUImpl(options));
    }
    public static SELUImpl selu(SELUOptions options) {
        return create(new SELUImpl(options));
    }

    public static GLUImpl glu(String name) {
        return register(name, new GLUImpl());
    }

    public static GLUImpl glu(String name, long dim) {
        return register(name, new GLUImpl(new GLUOptions(dim)));
    }

    public static GLUImpl glu() {
        return create(new GLUImpl());
    }

    public static GLUImpl glu(String name, GLUOptions options) {
        return register(name, new GLUImpl(options));
    }
    public static GLUImpl glu(GLUOptions options) {
        return create(new GLUImpl(options));
    }

    public static GELUImpl gelu(String name) {
        return register(name, new GELUImpl());
    }

    public static GELUImpl gelu(String name, String approximate) {
        return register(name, new GELUImpl(new GELUOptions().approximate(approximate)));
    }

    public static GELUImpl gelu() {
        return create(new GELUImpl());
    }

    public static GELUImpl gelu(String name, GELUOptions options) {
        return register(name, new GELUImpl(options));
    }
    public static GELUImpl gelu(GELUOptions options) {
        return create(new GELUImpl(options));
    }

    public static SiLUImpl silu(String name) {
        return register(name, new SiLUImpl());
    }

    public static SiLUImpl silu(String name, boolean inplace) {
        return register(name, new SiLUImpl(new BooleanPointer(inplace)));
    }

    public static SiLUImpl silu() {
        return create(new SiLUImpl());
    }

    public static MishImpl mish(String name) {
        return register(name, new MishImpl());
    }

    public static MishImpl mish(String name, boolean inplace) {
        return register(name, new MishImpl(new BooleanPointer(inplace)));
    }

    public static MishImpl mish() {
        return create(new MishImpl());
    }

    public static TanhImpl tanh(String name) {
        return register(name, new TanhImpl());
    }

    public static TanhImpl tanh() {
        return create(new TanhImpl());
    }

    public static MishImpl Mish(String name) {
        return register(name, new MishImpl());
    }

    public static MishImpl Mish(String name, boolean inplace) {
        return register(name, new MishImpl(new BooleanPointer(inplace)));
    }

    public static MishImpl Mish() {
        return create(new MishImpl());
    }

    public static TanhImpl Tanh(String name) {
        return register(name, new TanhImpl());
    }

    public static TanhImpl Tanh() {
        return create(new TanhImpl());
    }

    public static HardtanhImpl hardtanh(String name) {
        return register(name, new HardtanhImpl());
    }

    public static HardtanhImpl hardtanh(String name, float minVal, float maxVal) {
        return register(name, new HardtanhImpl(new HardtanhOptions().min_val(minVal).max_val(maxVal)));
    }

    public static HardtanhImpl hardtanh() {
        return create(new HardtanhImpl());
    }

    public static HardtanhImpl hardtanh(String name, HardtanhOptions options) {
        return register(name, new HardtanhImpl(options));
    }
    public static HardtanhImpl hardtanh(HardtanhOptions options) {
        return create(new HardtanhImpl(options));
    }

    public static SigmoidImpl sigmoid(String name) {
        return register(name, new SigmoidImpl());
    }

    public static SigmoidImpl sigmoid() {
        return create(new SigmoidImpl());
    }

    public static SoftmaxImpl softmax(String name, long dim) {
        return register(name, new SoftmaxImpl(dim));
    }


    public static SoftmaxImpl softmax(long dim) {
        return create(new SoftmaxImpl(dim));
    }

    public static SigmoidImpl Sigmoid(String name) {
        return register(name, new SigmoidImpl());
    }

    public static SigmoidImpl Sigmoid() {
        return create(new SigmoidImpl());
    }

    public static SoftmaxImpl Softmax(String name, long dim) {
        return register(name, new SoftmaxImpl(dim));
    }


    public static SoftmaxImpl Softmax(long dim) {
        return create(new SoftmaxImpl(dim));
    }

    public static SoftmaxImpl softmax(String name, SoftmaxOptions options) {
        return register(name, new SoftmaxImpl(options));
    }
    public static SoftmaxImpl softmax(SoftmaxOptions options) {
        return create(new SoftmaxImpl(options));
    }

    public static SoftminImpl softmin(String name, long dim) {
        return register(name, new SoftminImpl(dim));
    }

    public static SoftminImpl softmin(long dim) {
        return create(new SoftminImpl(dim));
    }

    public static SoftminImpl softmin(String name, SoftminOptions options) {
        return register(name, new SoftminImpl(options));
    }
    public static SoftminImpl softmin(SoftminOptions options) {
        return create(new SoftminImpl(options));
    }

    public static LogSoftmaxImpl log_softmax(String name, long dim) {
        return register(name, new LogSoftmaxImpl(dim));
    }

    public static LogSoftmaxImpl log_softmax(long dim) {
        return create(new LogSoftmaxImpl(dim));
    }


    public static LogSoftmaxImpl LogSoftmax(String name, long dim) {
        return register(name, new LogSoftmaxImpl(dim));
    }

    public static LogSoftmaxImpl LogSoftmax(long dim) {
        return create(new LogSoftmaxImpl(dim));
    }

    public static LogSoftmaxImpl log_softmax(String name, LogSoftmaxOptions options) {
        return register(name, new LogSoftmaxImpl(options));
    }
    public static LogSoftmaxImpl log_softmax(LogSoftmaxOptions options) {
        return create(new LogSoftmaxImpl(options));
    }

    public static Softmax2dImpl softmax2d(String name) {
        return register(name, new Softmax2dImpl());
    }

    public static Softmax2dImpl softmax2d() {
        return create(new Softmax2dImpl());
    }

    public static Softmax2dImpl softmax2d(String name, SoftmaxOptions options) {
        return register(name, new Softmax2dImpl(options));
    }
    public static Softmax2dImpl softmax2d(SoftmaxOptions options) {
        return create(new Softmax2dImpl(options));
    }

    public static SoftplusImpl softplus(String name) {
        return register(name, new SoftplusImpl());
    }

    public static SoftplusImpl softplus(String name, float beta, float threshold) {
        return register(name, new SoftplusImpl(new SoftplusOptions().beta(beta).threshold(threshold)));
    }

    public static SoftplusImpl softplus() {
        return create(new SoftplusImpl());
    }

    public static SoftplusImpl softplus(String name, SoftplusOptions options) {
        return register(name, new SoftplusImpl(options));
    }
    public static SoftplusImpl softplus(SoftplusOptions options) {
        return create(new SoftplusImpl(options));
    }

    public static SoftshrinkImpl softshrink(String name) {
        return register(name, new SoftshrinkImpl());
    }

    public static SoftshrinkImpl softshrink(String name, float lambda) {
        return register(name, new SoftshrinkImpl(new SoftshrinkOptions().lambda(lambda)));
    }

    public static SoftshrinkImpl softshrink() {
        return create(new SoftshrinkImpl());
    }

    public static SoftshrinkImpl softshrink(String name, SoftshrinkOptions options) {
        return register(name, new SoftshrinkImpl(options));
    }
    public static SoftshrinkImpl softshrink(SoftshrinkOptions options) {
        return create(new SoftshrinkImpl(options));
    }

    public static SoftsignImpl softsign(String name) {
        return register(name, new SoftsignImpl());
    }

    public static SoftsignImpl softsign() {
        return create(new SoftsignImpl());
    }

    public static TanhshrinkImpl tanhshrink(String name) {
        return register(name, new TanhshrinkImpl());
    }

    public static TanhshrinkImpl tanhshrink() {
        return create(new TanhshrinkImpl());
    }

    public static ThresholdImpl threshold(String name, float threshold, float value) {
        return register(name, new ThresholdImpl(threshold, value));
    }

    public static ThresholdImpl threshold(String name, ThresholdOptions options) {
        return register(name, new ThresholdImpl(options));
    }

    public static ThresholdImpl threshold(float threshold, float value) {
        return create(new ThresholdImpl(threshold, value));
    }

    public static ThresholdImpl threshold(ThresholdOptions options) {
        return create(new ThresholdImpl(options));
    }

    public static HardshrinkImpl hardshrink(String name) {
        return register(name, new HardshrinkImpl());
    }

    public static HardshrinkImpl hardshrink(String name, float lambda) {
        return register(name, new HardshrinkImpl(new HardshrinkOptions().lambda(lambda)));
    }

    public static HardshrinkImpl hardshrink() {
        return create(new HardshrinkImpl());
    }

    public static HardshrinkImpl hardshrink(String name, HardshrinkOptions options) {
        return register(name, new HardshrinkImpl(options));
    }
    public static HardshrinkImpl hardshrink(HardshrinkOptions options) {
        return create(new HardshrinkImpl(options));
    }

    public static LogSigmoidImpl log_sigmoid(String name) {
        return register(name, new LogSigmoidImpl());
    }

    public static LogSigmoidImpl log_sigmoid() {
        return create(new LogSigmoidImpl());
    }

    // ========================================================================
    // DROPOUT
    // ========================================================================

    public static DropoutImpl dropout(String name, float p) {
        return register(name, new DropoutImpl(p));
    }

    public static DropoutImpl dropout(String name, float p, boolean inplace) {
        return register(name, new DropoutImpl(new DropoutOptions(p).inplace(inplace)));
    }

    public static DropoutImpl dropout(float p) {
        return create(new DropoutImpl(p));
    }

    public static DropoutImpl dropout() {
        return create(new DropoutImpl());
    }

    public static DropoutImpl Dropout(String name, float p) {
        return register(name, new DropoutImpl(p));
    }

    public static DropoutImpl Dropout(String name, float p, boolean inplace) {
        return register(name, new DropoutImpl(new DropoutOptions(p).inplace(inplace)));
    }

    public static DropoutImpl Dropout(float p) {
        return create(new DropoutImpl(p));
    }

    public static DropoutImpl Dropout() {
        return create(new DropoutImpl());
    }

    public static DropoutImpl dropout(String name, DropoutOptions options) {
        return register(name, new DropoutImpl(options));
    }
    public static DropoutImpl dropout(DropoutOptions options) {
        return create(new DropoutImpl(options));
    }

    public static Dropout2dImpl dropout2d(String name, float p) {
        return register(name, new Dropout2dImpl(p));
    }

    public static Dropout2dImpl dropout2d(float p) {
        return create(new Dropout2dImpl(p));
    }

    public static Dropout2dImpl dropout2d() {
        return create(new Dropout2dImpl());
    }

    public static Dropout2dImpl Dropout2d(String name, float p) {
        return register(name, new Dropout2dImpl(p));
    }

    public static Dropout2dImpl Dropout2d(float p) {
        return create(new Dropout2dImpl(p));
    }

    public static Dropout2dImpl Dropout2d() {
        return create(new Dropout2dImpl());
    }

    public static Dropout2dImpl dropout2d(String name, DropoutOptions options) {
        return register(name, new Dropout2dImpl(options));
    }
    public static Dropout2dImpl dropout2d(DropoutOptions options) {
        return create(new Dropout2dImpl(options));
    }

    public static Dropout3dImpl dropout3d(String name, float p) {
        return register(name, new Dropout3dImpl(p));
    }

    public static Dropout3dImpl dropout3d(float p) {
        return create(new Dropout3dImpl(p));
    }

    public static Dropout3dImpl dropout3d() {
        return create(new Dropout3dImpl());
    }


    public static Dropout3dImpl Dropout3d(String name, float p) {
        return register(name, new Dropout3dImpl(p));
    }

    public static Dropout3dImpl Dropout3d(float p) {
        return create(new Dropout3dImpl(p));
    }

    public static Dropout3dImpl Dropout3d() {
        return create(new Dropout3dImpl());
    }

    public static Dropout3dImpl dropout3d(String name, DropoutOptions options) {
        return register(name, new Dropout3dImpl(options));
    }
    public static Dropout3dImpl dropout3d(DropoutOptions options) {
        return create(new Dropout3dImpl(options));
    }

    public static AlphaDropoutImpl alpha_dropout(String name, float p) {
        return register(name, new AlphaDropoutImpl(p));
    }

    public static AlphaDropoutImpl alpha_dropout(float p) {
        return create(new AlphaDropoutImpl(p));
    }

    public static AlphaDropoutImpl alpha_dropout() {
        return create(new AlphaDropoutImpl());
    }

    public static FeatureAlphaDropoutImpl feature_alpha_dropout(String name, float p) {
        return register(name, new FeatureAlphaDropoutImpl(p));
    }

    public static FeatureAlphaDropoutImpl feature_alpha_dropout(float p) {
        return create(new FeatureAlphaDropoutImpl(p));
    }

    public static FeatureAlphaDropoutImpl feature_alpha_dropout() {
        return create(new FeatureAlphaDropoutImpl());
    }

    // ========================================================================
    // SPARSE
    // ========================================================================

    public static EmbeddingImpl embedding(String name, long numEmbeddings, long embeddingDim) {
        return register(name, new EmbeddingImpl(numEmbeddings, embeddingDim));
    }



    public static EmbeddingImpl embedding(long numEmbeddings, long embeddingDim) {
        return create(new EmbeddingImpl(numEmbeddings, embeddingDim));
    }


    public static EmbeddingImpl Embedding(String name, long numEmbeddings, long embeddingDim) {
        return register(name, new EmbeddingImpl(numEmbeddings, embeddingDim));
    }



    public static EmbeddingImpl Embedding(long numEmbeddings, long embeddingDim) {
        return create(new EmbeddingImpl(numEmbeddings, embeddingDim));
    }

    public static EmbeddingImpl embedding(String name, EmbeddingOptions options) {
        return register(name, new EmbeddingImpl(options));
    }

    public static EmbeddingImpl embedding(EmbeddingOptions options) {
        return create(new EmbeddingImpl(options));
    }

    public static EmbeddingBagImpl embedding_bag(String name, long numEmbeddings, long embeddingDim) {
        return register(name, new EmbeddingBagImpl(numEmbeddings, embeddingDim));
    }


    public static EmbeddingBagImpl embedding_bag(long numEmbeddings, long embeddingDim) {
        return create(new EmbeddingBagImpl(numEmbeddings, embeddingDim));
    }

    public static EmbeddingBagImpl EmbeddingBag(String name, long numEmbeddings, long embeddingDim) {
        return register(name, new EmbeddingBagImpl(numEmbeddings, embeddingDim));
    }


    public static EmbeddingBagImpl EmbeddingBag(long numEmbeddings, long embeddingDim) {
        return create(new EmbeddingBagImpl(numEmbeddings, embeddingDim));
    }

    public static EmbeddingBagImpl embedding_bag(EmbeddingBagOptions options) {
        return create(new EmbeddingBagImpl(options));
    }

    public static EmbeddingBagImpl embedding_bag(String name, EmbeddingBagOptions options) {
        return register(name, new EmbeddingBagImpl(options));
    }

    // ========================================================================
    // LOSS FUNCTIONS
    // ========================================================================

    public static L1LossImpl l1_loss(String name) {
        return register(name, new L1LossImpl());
    }

    public static L1LossImpl l1_loss(String name, L1LossOptions options) {
        return register(name, new L1LossImpl(options));
    }

    public static L1LossImpl l1_loss() {
        return create(new L1LossImpl());
    }

    public static L1LossImpl l1_loss(L1LossOptions options) {
        return create(new L1LossImpl(options));
    }

    public static MSELossImpl mse_loss(String name) {
        return register(name, new MSELossImpl());
    }

    public static MSELossImpl mse_loss(String name, MSELossOptions options) {
        return register(name, new MSELossImpl(options));
    }

    public static MSELossImpl mse_loss() {
        return create(new MSELossImpl());
    }

    public static MSELossImpl mse_loss(MSELossOptions options) {
        return create(new MSELossImpl(options));
    }

    public static CrossEntropyLossImpl cross_entropy_loss(String name) {
        return register(name, new CrossEntropyLossImpl());
    }

    public static CrossEntropyLossImpl cross_entropy_loss(String name, CrossEntropyLossOptions options) {
        return register(name, new CrossEntropyLossImpl(options));
    }

    public static CrossEntropyLossImpl cross_entropy_loss() {
        return create(new CrossEntropyLossImpl());
    }

    public static CrossEntropyLossImpl cross_entropy_loss(CrossEntropyLossOptions options) {
        return create(new CrossEntropyLossImpl(options));
    }

    public static BCELossImpl bce_loss(String name) {
        return register(name, new BCELossImpl());
    }

    public static BCELossImpl bce_loss(String name, BCELossOptions options) {
        return register(name, new BCELossImpl(options));
    }

    public static BCELossImpl bce_loss() {
        return create(new BCELossImpl());
    }

    public static BCELossImpl bce_loss(BCELossOptions options) {
        return create(new BCELossImpl(options));
    }

    public static BCEWithLogitsLossImpl bce_with_logits_loss(String name) {
        return register(name, new BCEWithLogitsLossImpl());
    }

    public static BCEWithLogitsLossImpl bce_with_logits_loss(String name, BCEWithLogitsLossOptions options) {
        return register(name, new BCEWithLogitsLossImpl(options));
    }

    public static BCEWithLogitsLossImpl bce_with_logits_loss() {
        return create(new BCEWithLogitsLossImpl());
    }

    public static BCEWithLogitsLossImpl bce_with_logits_loss(BCEWithLogitsLossOptions options) {
        return create(new BCEWithLogitsLossImpl(options));
    }

    public static NLLLossImpl nll_loss(String name) {
        return register(name, new NLLLossImpl());
    }

    public static NLLLossImpl nll_loss(String name, NLLLossOptions options) {
        return register(name, new NLLLossImpl(options));
    }

    public static NLLLossImpl nll_loss() {
        return create(new NLLLossImpl());
    }

    public static NLLLossImpl nll_loss(NLLLossOptions options) {
        return create(new NLLLossImpl(options));
    }

    public static KLDivLossImpl kl_div_loss(String name) {
        return register(name, new KLDivLossImpl());
    }

    public static KLDivLossImpl kl_div_loss(String name, KLDivLossOptions options) {
        return register(name, new KLDivLossImpl(options));
    }

    public static KLDivLossImpl kl_div_loss() {
        return create(new KLDivLossImpl());
    }

    public static KLDivLossImpl kl_div_loss(KLDivLossOptions options) {
        return create(new KLDivLossImpl(options));
    }

    public static SmoothL1LossImpl smooth_l1_loss(String name) {
        return register(name, new SmoothL1LossImpl());
    }

    public static SmoothL1LossImpl smooth_l1_loss(String name, SmoothL1LossOptions options) {
        return register(name, new SmoothL1LossImpl(options));
    }

    public static SmoothL1LossImpl smooth_l1_loss() {
        return create(new SmoothL1LossImpl());
    }

    public static SmoothL1LossImpl smooth_l1_loss(SmoothL1LossOptions options) {
        return create(new SmoothL1LossImpl(options));
    }

    public static HuberLossImpl huber_loss(String name) {
        return register(name, new HuberLossImpl());
    }

    public static HuberLossImpl huber_loss(String name, HuberLossOptions options) {
        return register(name, new HuberLossImpl(options));
    }

    public static HuberLossImpl huber_loss() {
        return create(new HuberLossImpl());
    }

    public static HuberLossImpl huber_loss(HuberLossOptions options) {
        return create(new HuberLossImpl(options));
    }

    public static HingeEmbeddingLossImpl hinge_embedding_loss(String name) {
        return register(name, new HingeEmbeddingLossImpl());
    }

    public static HingeEmbeddingLossImpl hinge_embedding_loss(String name, HingeEmbeddingLossOptions options) {
        return register(name, new HingeEmbeddingLossImpl(options));
    }

    public static HingeEmbeddingLossImpl hinge_embedding_loss() {
        return create(new HingeEmbeddingLossImpl());
    }

    public static HingeEmbeddingLossImpl hinge_embedding_loss(HingeEmbeddingLossOptions options) {
        return create(new HingeEmbeddingLossImpl(options));
    }

    public static MultiMarginLossImpl multi_margin_loss(String name) {
        return register(name, new MultiMarginLossImpl());
    }

    public static MultiMarginLossImpl multi_margin_loss(String name, MultiMarginLossOptions options) {
        return register(name, new MultiMarginLossImpl(options));
    }

    public static MultiMarginLossImpl multi_margin_loss() {
        return create(new MultiMarginLossImpl());
    }

    public static MultiMarginLossImpl multi_margin_loss(MultiMarginLossOptions options) {
        return create(new MultiMarginLossImpl(options));
    }

    public static CosineEmbeddingLossImpl cosine_embedding_loss(String name) {
        return register(name, new CosineEmbeddingLossImpl());
    }

    public static CosineEmbeddingLossImpl cosine_embedding_loss(String name, CosineEmbeddingLossOptions options) {
        return register(name, new CosineEmbeddingLossImpl(options));
    }

    public static CosineEmbeddingLossImpl cosine_embedding_loss() {
        return create(new CosineEmbeddingLossImpl());
    }

    public static CosineEmbeddingLossImpl cosine_embedding_loss(CosineEmbeddingLossOptions options) {
        return create(new CosineEmbeddingLossImpl(options));
    }

    public static TripletMarginLossImpl triplet_margin_loss(String name) {
        return register(name, new TripletMarginLossImpl());
    }

    public static TripletMarginLossImpl triplet_margin_loss(String name, TripletMarginLossOptions options) {
        return register(name, new TripletMarginLossImpl(options));
    }

    public static TripletMarginLossImpl triplet_margin_loss() {
        return create(new TripletMarginLossImpl());
    }

    public static TripletMarginLossImpl triplet_margin_loss(TripletMarginLossOptions options) {
        return create(new TripletMarginLossImpl(options));
    }

    public static TripletMarginWithDistanceLossImpl triplet_margin_with_distance_loss(String name) {
        return register(name, new TripletMarginWithDistanceLossImpl());
    }

    public static TripletMarginWithDistanceLossImpl triplet_margin_with_distance_loss() {
        return create(new TripletMarginWithDistanceLossImpl());
    }

    public static TripletMarginWithDistanceLossImpl triplet_margin_with_distance_loss(String name, TripletMarginWithDistanceLossOptions options) {
        return register(name, new TripletMarginWithDistanceLossImpl(options));
    }
    public static TripletMarginWithDistanceLossImpl triplet_margin_with_distance_loss(TripletMarginWithDistanceLossOptions options) {
        return create(new TripletMarginWithDistanceLossImpl(options));
    }

    public static CTCLossImpl ctc_loss(String name) {
        return register(name, new CTCLossImpl());
    }

    public static CTCLossImpl ctc_loss(String name, CTCLossOptions options) {
        return register(name, new CTCLossImpl(options));
    }

    public static CTCLossImpl ctc_loss() {
        return create(new CTCLossImpl());
    }

    public static CTCLossImpl ctc_loss(CTCLossOptions options) {
        return create(new CTCLossImpl(options));
    }

    public static PoissonNLLLossImpl poisson_nll_loss(String name) {
        return register(name, new PoissonNLLLossImpl());
    }

    public static PoissonNLLLossImpl poisson_nll_loss(String name, PoissonNLLLossOptions options) {
        return register(name, new PoissonNLLLossImpl(options));
    }

    public static PoissonNLLLossImpl poisson_nll_loss() {
        return create(new PoissonNLLLossImpl());
    }

    public static PoissonNLLLossImpl poisson_nll_loss(PoissonNLLLossOptions options) {
        return create(new PoissonNLLLossImpl(options));
    }

    public static MarginRankingLossImpl margin_ranking_loss(String name) {
        return register(name, new MarginRankingLossImpl());
    }

    public static MarginRankingLossImpl margin_ranking_loss(String name, MarginRankingLossOptions options) {
        return register(name, new MarginRankingLossImpl(options));
    }

    public static MarginRankingLossImpl margin_ranking_loss() {
        return create(new MarginRankingLossImpl());
    }

    public static MarginRankingLossImpl margin_ranking_loss(MarginRankingLossOptions options) {
        return create(new MarginRankingLossImpl(options));
    }

    public static MultiLabelMarginLossImpl multi_label_margin_loss(String name) {
        return register(name, new MultiLabelMarginLossImpl());
    }

    public static MultiLabelMarginLossImpl multi_label_margin_loss(String name, MultiLabelMarginLossOptions options) {
        return register(name, new MultiLabelMarginLossImpl(options));
    }

    public static MultiLabelMarginLossImpl multi_label_margin_loss() {
        return create(new MultiLabelMarginLossImpl());
    }

    public static MultiLabelMarginLossImpl multi_label_margin_loss(MultiLabelMarginLossOptions options) {
        return create(new MultiLabelMarginLossImpl(options));
    }

    public static SoftMarginLossImpl soft_margin_loss(String name) {
        return register(name, new SoftMarginLossImpl());
    }

    public static SoftMarginLossImpl soft_margin_loss(String name, SoftMarginLossOptions options) {
        return register(name, new SoftMarginLossImpl(options));
    }

    public static SoftMarginLossImpl soft_margin_loss() {
        return create(new SoftMarginLossImpl());
    }

    public static SoftMarginLossImpl soft_margin_loss(SoftMarginLossOptions options) {
        return create(new SoftMarginLossImpl(options));
    }

    public static MultiLabelSoftMarginLossImpl multi_label_soft_margin_loss(String name) {
        return register(name, new MultiLabelSoftMarginLossImpl());
    }

    public static MultiLabelSoftMarginLossImpl multi_label_soft_margin_loss(String name, MultiLabelSoftMarginLossOptions options) {
        return register(name, new MultiLabelSoftMarginLossImpl(options));
    }

    public static MultiLabelSoftMarginLossImpl multi_label_soft_margin_loss() {
        return create(new MultiLabelSoftMarginLossImpl());
    }

    public static MultiLabelSoftMarginLossImpl multi_label_soft_margin_loss(MultiLabelSoftMarginLossOptions options) {
        return create(new MultiLabelSoftMarginLossImpl(options));
    }

    // ========================================================================
    // VISION
    // ========================================================================

    public static FlattenImpl flatten(String name, long startDim, long endDim) {
        return register(name, new FlattenImpl(new FlattenOptions().start_dim(startDim).end_dim(endDim)));
    }

    public static FlattenImpl flatten(String name) {
        return register(name, new FlattenImpl());
    }

    public static FlattenImpl flatten(long startDim, long endDim) {
        return create(new FlattenImpl(new FlattenOptions().start_dim(startDim).end_dim(endDim)));
    }

    public static FlattenImpl flatten() {
        return create(new FlattenImpl());
    }

    public static FlattenImpl Flatten(String name, long startDim, long endDim) {
        return register(name, new FlattenImpl(new FlattenOptions().start_dim(startDim).end_dim(endDim)));
    }

    public static FlattenImpl Flatten(String name) {
        return register(name, new FlattenImpl());
    }

    public static FlattenImpl Flatten(long startDim, long endDim) {
        return create(new FlattenImpl(new FlattenOptions().start_dim(startDim).end_dim(endDim)));
    }

    public static FlattenImpl Flatten() {
        return create(new FlattenImpl());
    }

    public static FlattenImpl flatten(String name, FlattenOptions options) {
        return register(name, new FlattenImpl(options));
    }
    public static FlattenImpl flatten(FlattenOptions options) {
        return create(new FlattenImpl(options));
    }

    public static UnflattenImpl unflatten(String name, long dim, long... shape) {
        LongVector vec = new LongVector(shape);
        return register(name, new UnflattenImpl(dim, vec));
    }

    public static UnflattenImpl unflatten(long dim, long... shape) {
        LongVector vec = new LongVector(shape);
        return create(new UnflattenImpl(dim, vec));
    }


    public static UnflattenImpl Unflatten(String name, long dim, long... shape) {
        LongVector vec = new LongVector(shape);
        return register(name, new UnflattenImpl(dim, vec));
    }

    public static UnflattenImpl Unflatten(long dim, long... shape) {
        LongVector vec = new LongVector(shape);
        return create(new UnflattenImpl(dim, vec));
    }

    public static UnflattenImpl unflatten(String name, UnflattenOptions options) {
        return register(name, new UnflattenImpl(options));
    }
    public static UnflattenImpl unflatten(UnflattenOptions options) {
        return create(new UnflattenImpl(options));
    }

    public static IdentityImpl identity(String name) {
        return register(name, new IdentityImpl());
    }

    public static IdentityImpl identity() {
        return create(new IdentityImpl());
    }

    public static IdentityImpl Identity(String name) {
        return register(name, new IdentityImpl());
    }

    public static IdentityImpl Identity() {
        return create(new IdentityImpl());
    }

    public static PixelShuffleImpl pixel_shuffle(String name, long upscaleFactor) {
        return register(name, new PixelShuffleImpl(new PixelShuffleOptions(upscaleFactor).upscale_factor(upscaleFactor)));
    }

    public static PixelShuffleImpl pixel_shuffle(long upscaleFactor) {
        return create(new PixelShuffleImpl(new PixelShuffleOptions(upscaleFactor).upscale_factor(upscaleFactor)));
    }

    public static PixelShuffleImpl pixel_shuffle(String name, PixelShuffleOptions options) {
        return register(name, new PixelShuffleImpl(options));
    }
    public static PixelShuffleImpl pixel_shuffle(PixelShuffleOptions options) {
        return create(new PixelShuffleImpl(options));
    }

    public static PixelUnshuffleImpl pixel_unshuffle(String name, long downscaleFactor) {
        return register(name, new PixelUnshuffleImpl(new PixelUnshuffleOptions(downscaleFactor).downscale_factor(downscaleFactor)));
    }

    public static PixelUnshuffleImpl pixel_unshuffle(long downscaleFactor) {
        return create(new PixelUnshuffleImpl(new PixelUnshuffleOptions(downscaleFactor).downscale_factor(downscaleFactor)));
    }

    public static PixelUnshuffleImpl pixel_unshuffle(String name, PixelUnshuffleOptions options) {
        return register(name, new PixelUnshuffleImpl(options));
    }
    public static PixelUnshuffleImpl pixel_unshuffle(PixelUnshuffleOptions options) {
        return create(new PixelUnshuffleImpl(options));
    }



    public static UpsampleImpl upsample(String name, UpsampleOptions options) {
        return register(name, new UpsampleImpl(options));
    }

    public static UpsampleImpl upsample(String name, long... size) {
        LongVector vec = new LongVector(size);
        return register(name, new UpsampleImpl(new UpsampleOptions().size(new LongVectorOptional(vec))));
    }
    public static UpsampleImpl upsample(long... size) {
        LongVector vec = new LongVector(size);
        UpsampleOptions options = new UpsampleOptions().size(new LongVectorOptional(vec));
        return create(new UpsampleImpl(options));
    }

    public static UpsampleImpl Upsample(String name, long... size) {
        LongVector vec = new LongVector(size);
        return register(name, new UpsampleImpl(new UpsampleOptions().size(new LongVectorOptional(vec))));
    }
    public static UpsampleImpl Upsample(long... size) {
        LongVector vec = new LongVector(size);
        UpsampleOptions options = new UpsampleOptions().size(new LongVectorOptional(vec));
        return create(new UpsampleImpl(options));
    }

    public static UpsampleImpl upsample(UpsampleOptions options) {
        return create(new UpsampleImpl(options));
    }

    public static FoldImpl fold(String name, long[] outputSize, long... kernelSize) {
        LongVector vec = new LongVector(outputSize);
        return register(name, new FoldImpl(new FoldOptions(new LongPointer(outputSize),new LongPointer(kernelSize)).
                output_size(new LongPointer(outputSize)).output_size(new LongPointer(kernelSize))));
    }

    public static FoldImpl fold(long[] outputSize, long... kernelSize) {
        LongVector vec = new LongVector(outputSize);
        FoldOptions options = new FoldOptions(new LongPointer(outputSize),new LongPointer(kernelSize)).
                output_size(new LongPointer(outputSize)).output_size(new LongPointer(kernelSize));
        return create(new FoldImpl(options));
    }

    public static FoldImpl Fold(String name, long[] outputSize, long... kernelSize) {
        LongVector vec = new LongVector(outputSize);
        return register(name, new FoldImpl(new FoldOptions(new LongPointer(outputSize),new LongPointer(kernelSize)).
                output_size(new LongPointer(outputSize)).output_size(new LongPointer(kernelSize))));
    }

    public static FoldImpl Fold(long[] outputSize, long... kernelSize) {
        LongVector vec = new LongVector(outputSize);
        FoldOptions options = new FoldOptions(new LongPointer(outputSize),new LongPointer(kernelSize)).
                output_size(new LongPointer(outputSize)).output_size(new LongPointer(kernelSize));
        return create(new FoldImpl(options));
    }

    public static FoldImpl fold(String name, FoldOptions options) {
        return register(name, new FoldImpl(options));
    }
    public static FoldImpl fold(FoldOptions options) {
        return create(new FoldImpl(options));
    }

    public static UnfoldImpl unfold(String name, long... kernelSize) {
        if (kernelSize.length == 1) {
            return register(name, new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
        }
        return register(name, new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
    }

    public static UnfoldImpl unfold(long... kernelSize) {
        if (kernelSize.length == 1) {
            return create(new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
        }
        return create(new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
    }

    public static UnfoldImpl Unfold(String name, long... kernelSize) {
        if (kernelSize.length == 1) {
            return register(name, new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
        }
        return register(name, new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
    }

    public static UnfoldImpl Unfold(long... kernelSize) {
        if (kernelSize.length == 1) {
            return create(new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
        }
        return create(new UnfoldImpl(new UnfoldOptions(new LongPointer(kernelSize)).kernel_size(new LongPointer(kernelSize))));
    }

    public static UnfoldImpl unfold(String name, UnfoldOptions options) {
        return register(name, new UnfoldImpl(options));
    }
    public static UnfoldImpl unfold(UnfoldOptions options) {
        return create(new UnfoldImpl(options));
    }

    // ========================================================================
    // DISTANCE
    // ========================================================================

    public static CosineSimilarityImpl cosine_similarity(String name) {
        return register(name, new CosineSimilarityImpl());
    }

    public static CosineSimilarityImpl CosineSimilarity(String name) {
        return register(name, new CosineSimilarityImpl());
    }

    public static CosineSimilarityImpl cosine_similarity(String name, CosineSimilarityOptions options) {
        return register(name, new CosineSimilarityImpl(options));
    }

    public static CosineSimilarityImpl cosine_similarity() {
        return create(new CosineSimilarityImpl());
    }

    public static CosineSimilarityImpl CosineSimilarity() {
        return create(new CosineSimilarityImpl());
    }

    public static CosineSimilarityImpl cosine_similarity(CosineSimilarityOptions options) {
        return create(new CosineSimilarityImpl(options));
    }

    public static PairwiseDistanceImpl pairwise_distance(String name) {
        return register(name, new PairwiseDistanceImpl());
    }


    public static PairwiseDistanceImpl pairwise_distance() {
        return create(new PairwiseDistanceImpl());
    }

    public static PairwiseDistanceImpl PairwiseDistance(String name) {
        return register(name, new PairwiseDistanceImpl());
    }


    public static PairwiseDistanceImpl PairwiseDistance() {
        return create(new PairwiseDistanceImpl());
    }

    public static PairwiseDistanceImpl pairwise_distance(String name, PairwiseDistanceOptions options) {
        return register(name, new PairwiseDistanceImpl(options));
    }
    public static PairwiseDistanceImpl pairwise_distance(PairwiseDistanceOptions options) {
        return create(new PairwiseDistanceImpl(options));
    }

    // ========================================================================
    // CONTAINERS
    // ========================================================================

    /**
     * Create and register a Sequential module.
     *
     * @param name module name
     * @return the created SequentialImpl
     */
    public static SequentialImpl sequential(String name) {
        SequentialImpl seq = new SequentialImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, seq);
        }
        return seq;
    }

    /**
     * Create a Sequential module (for use without registration).
     *
     * @return the created SequentialImpl
     */
    public static SequentialImpl sequential() {
        return create(new SequentialImpl());
    }

    public static SequentialImpl Sequential(String name) {
        SequentialImpl seq = new SequentialImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, seq);
        }
        return seq;
    }

    /**
     * Create a Sequential module (for use without registration).
     *
     * @return the created SequentialImpl
     */
    public static SequentialImpl Sequential() {
        return create(new SequentialImpl());
    }
    /**
     * Create and register a ModuleList.
     *
     * @param name module name
     * @return the created ModuleListImpl
     */
    public static ModuleListImpl module_list(String name) {
        ModuleListImpl list = new ModuleListImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, list);
        }
        return list;
    }

    /**
     * Create a ModuleList.
     *
     * @return the created ModuleListImpl
     */
    public static ModuleListImpl module_list() {
        return create(new ModuleListImpl());
    }

    public static ModuleListImpl ModuleList(String name) {
        ModuleListImpl list = new ModuleListImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, list);
        }
        return list;
    }

    /**
     * Create a ModuleList.
     *
     * @return the created ModuleListImpl
     */
    public static ModuleListImpl ModuleList() {
        return create(new ModuleListImpl());
    }

    /**
     * Create and register a ModuleDict.
     *
     * @param name module name
     * @return the created ModuleDictImpl
     */
    public static ModuleDictImpl module_dict(String name) {
        ModuleDictImpl dict = new ModuleDictImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, dict);
        }
        return dict;
    }

    /**
     * Create a ModuleDict.
     *
     * @return the created ModuleDictImpl
     */
    public static ModuleDictImpl module_dict() {
        return create(new ModuleDictImpl());
    }

    public static ModuleDictImpl ModuleDict(String name) {
        ModuleDictImpl dict = new ModuleDictImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, dict);
        }
        return dict;
    }

    /**
     * Create a ModuleDict.
     *
     * @return the created ModuleDictImpl
     */
    public static ModuleDictImpl ModuleDict() {
        return create(new ModuleDictImpl());
    }

    /**
     * Create and register a ParameterList.
     *
     * @param name module name
     * @return the created ParameterListImpl
     */
    public static ParameterListImpl parameter_list(String name) {
        ParameterListImpl list = new ParameterListImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, list);
        }
        return list;
    }

    /**
     * Create a ParameterList.
     *
     * @return the created ParameterListImpl
     */
    public static ParameterListImpl parameter_list() {
        return create(new ParameterListImpl());
    }

    public static ParameterListImpl ParameterList(String name) {
        ParameterListImpl list = new ParameterListImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, list);
        }
        return list;
    }

    /**
     * Create a ParameterList.
     *
     * @return the created ParameterListImpl
     */
    public static ParameterListImpl ParameterList() {
        return create(new ParameterListImpl());
    }

    /**
     * Create and register a ParameterDict.
     *
     * @param name module name
     * @return the created ParameterDictImpl
     */
    public static ParameterDictImpl parameter_dict(String name) {
        ParameterDictImpl dict = new ParameterDictImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, dict);
        }
        return dict;
    }

    /**
     * Create a ParameterDict.
     *
     * @return the created ParameterDictImpl
     */
    public static ParameterDictImpl parameter_dict() {
        return create(new ParameterDictImpl());
    }

    public static ParameterDictImpl ParameterDict(String name) {
        ParameterDictImpl dict = new ParameterDictImpl();
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, dict);
        }
        return dict;
    }

    /**
     * Create a ParameterDict.
     *
     * @return the created ParameterDictImpl
     */
    public static ParameterDictImpl ParameterDict() {
        return create(new ParameterDictImpl());
    }

    // ========================================================================
    // RECURRENT
    // ========================================================================

    public static RNNImpl rnn(String name, long inputSize, long hiddenSize, long numLayers) {
        return register(name, new RNNImpl(new RNNOptions(inputSize, hiddenSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }



    public static RNNImpl rnn(long inputSize, long hiddenSize, long numLayers) {
        return create(new RNNImpl(new RNNOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }

    public static RNNImpl RNN(String name, long inputSize, long hiddenSize, long numLayers) {
        return register(name, new RNNImpl(new RNNOptions(inputSize, hiddenSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }



    public static RNNImpl RNN(long inputSize, long hiddenSize, long numLayers) {
        return create(new RNNImpl(new RNNOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }

    public static RNNImpl rnn(String name, RNNOptions options) {
        return register(name, new RNNImpl(options));
    }

    public static RNNImpl rnn(RNNOptions options) {
        return create(new RNNImpl(options));
    }

    public static LSTMImpl lstm(String name, long inputSize, long hiddenSize, long numLayers) {
        return register(name, new LSTMImpl(new LSTMOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }


    public static LSTMImpl lstm(long inputSize, long hiddenSize, long numLayers) {
        return create(new LSTMImpl(new LSTMOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }

    public static LSTMImpl LSTM(String name, long inputSize, long hiddenSize, long numLayers) {
        return register(name, new LSTMImpl(new LSTMOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }


    public static LSTMImpl LSTM(long inputSize, long hiddenSize, long numLayers) {
        return create(new LSTMImpl(new LSTMOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }

    public static LSTMImpl lstm(LSTMOptions options) {
        return create(new LSTMImpl(options));
    }
    public static LSTMImpl lstm(String name, LSTMOptions options) {
        return register(name, new LSTMImpl(options));
    }


    public static GRUImpl gru(String name, long inputSize, long hiddenSize, long numLayers) {
        return register(name, new GRUImpl(new GRUOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }



    public static GRUImpl gru(long inputSize, long hiddenSize, long numLayers) {
        return create(new GRUImpl(new GRUOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }

    public static GRUImpl GRU(String name, long inputSize, long hiddenSize, long numLayers) {
        return register(name, new GRUImpl(new GRUOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }



    public static GRUImpl GRU(long inputSize, long hiddenSize, long numLayers) {
        return create(new GRUImpl(new GRUOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize).num_layers(numLayers)));
    }

    public static GRUImpl gru(String name, GRUOptions options) {
        return register(name, new GRUImpl(options));
    }
    public static GRUImpl gru(GRUOptions options) {
        return create(new GRUImpl(options));
    }

    public static RNNCellImpl rnn_cell(String name, long inputSize, long hiddenSize) {
        return register(name, new RNNCellImpl(new RNNCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }



    public static RNNCellImpl rnn_cell(long inputSize, long hiddenSize) {
        return create(new RNNCellImpl(new RNNCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }

    public static RNNCellImpl RNNCell(String name, long inputSize, long hiddenSize) {
        return register(name, new RNNCellImpl(new RNNCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }



    public static RNNCellImpl RNNCell(long inputSize, long hiddenSize) {
        return create(new RNNCellImpl(new RNNCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }

    public static RNNCellImpl rnn_cell(String name, RNNCellOptions options) {
        return register(name, new RNNCellImpl(options));
    }

    public static RNNCellImpl rnn_cell(RNNCellOptions options) {
        return create(new RNNCellImpl(options));
    }

    public static LSTMCellImpl lstm_cell(String name, long inputSize, long hiddenSize) {
        return register(name, new LSTMCellImpl(new LSTMCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }



    public static LSTMCellImpl lstm_cell(long inputSize, long hiddenSize) {
        return create(new LSTMCellImpl(new LSTMCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }

    public static LSTMCellImpl LSTMCell(String name, long inputSize, long hiddenSize) {
        return register(name, new LSTMCellImpl(new LSTMCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }



    public static LSTMCellImpl LSTMCell(long inputSize, long hiddenSize) {
        return create(new LSTMCellImpl(new LSTMCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }

    public static LSTMCellImpl lstm_cell(String name, LSTMCellOptions options) {
        return register(name, new LSTMCellImpl(options));
    }

    public static LSTMCellImpl lstm_cell(LSTMCellOptions options) {
        return create(new LSTMCellImpl(options));
    }

    public static GRUCellImpl GRUCell(String name, long inputSize, long hiddenSize) {
        return register(name, new GRUCellImpl(new GRUCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }



    public static GRUCellImpl GRUCell(long inputSize, long hiddenSize) {
        return create(new GRUCellImpl(new GRUCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }

    public static GRUCellImpl gru_cell(String name, long inputSize, long hiddenSize) {
        return register(name, new GRUCellImpl(new GRUCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }



    public static GRUCellImpl gru_cell(long inputSize, long hiddenSize) {
        return create(new GRUCellImpl(new GRUCellOptions(inputSize, hiddenSize).input_size(inputSize).hidden_size(hiddenSize)));
    }

    public static GRUCellImpl gru_cell(String name, GRUCellOptions options) {
        return register(name, new GRUCellImpl(options));
    }
    public static GRUCellImpl gru_cell(GRUCellOptions options) {
        return create(new GRUCellImpl(options));
    }

    // ========================================================================
    // TRANSFORMER
    // ========================================================================

    public static TransformerImpl transformer(String name,
                                              long d_model,
                                              long nhead,
                                              long num_encoder_layers,
                                              long num_decoder_layers) {
        return register(name, new TransformerImpl(new TransformerOptions(d_model, nhead, num_encoder_layers, num_decoder_layers).
                d_model(d_model).
                nhead(nhead).
                num_encoder_layers(num_encoder_layers).
                num_decoder_layers(num_decoder_layers)));
    }



    public static TransformerImpl transformer(long d_model,
                                              long nhead,
                                              long num_encoder_layers,
                                              long num_decoder_layers) {
        return create(new TransformerImpl(new TransformerOptions(d_model, nhead, num_encoder_layers, num_decoder_layers).
                d_model(d_model).
                nhead(nhead).
                num_encoder_layers(num_encoder_layers).
                num_decoder_layers(num_decoder_layers)));
    }


    public static TransformerImpl Transformer(String name,
                                              long d_model,
                                              long nhead,
                                              long num_encoder_layers,
                                              long num_decoder_layers) {
        return register(name, new TransformerImpl(new TransformerOptions(d_model, nhead, num_encoder_layers, num_decoder_layers).
                d_model(d_model).
                nhead(nhead).
                num_encoder_layers(num_encoder_layers).
                num_decoder_layers(num_decoder_layers)));
    }



    public static TransformerImpl Transformer(long d_model,
                                              long nhead,
                                              long num_encoder_layers,
                                              long num_decoder_layers) {
        return create(new TransformerImpl(new TransformerOptions(d_model, nhead, num_encoder_layers, num_decoder_layers).
                d_model(d_model).
                nhead(nhead).
                num_encoder_layers(num_encoder_layers).
                num_decoder_layers(num_decoder_layers)));
    }

    public static TransformerImpl transformer(String name, TransformerOptions options) {
        return register(name, new TransformerImpl(options));
    }
    public static TransformerImpl transformer(TransformerOptions options) {
        return create(new TransformerImpl(options));
    }



    public static TransformerEncoderImpl transformer_encoder(String name, TransformerEncoderLayerOptions layerOptions,long num_layers) {
        return register(name, new TransformerEncoderImpl(new TransformerEncoderOptions(layerOptions,num_layers).
                        num_layers(num_layers)));
    }

    public static TransformerEncoderImpl transformer_encoder(String name, TransformerEncoderOptions options) {
        return register(name, new TransformerEncoderImpl(options));
    }

    public static TransformerEncoderImpl transformer_encoder(String name, long d_model, long nhead,long num_layers) {
        return register(name, new TransformerEncoderImpl(
                new TransformerEncoderOptions(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                        nhead(nhead),num_layers).
                        num_layers(num_layers)));
    }
    public static TransformerEncoderImpl transformer_encoder(long d_model, long nhead,long num_layers) {
        return create(new TransformerEncoderImpl(new TransformerEncoderOptions(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                        nhead(nhead),num_layers).
                        num_layers(num_layers)));
    }

    public static TransformerEncoderImpl TransformerEncoder(String name, long d_model, long nhead,long num_layers) {
        return register(name, new TransformerEncoderImpl(
                new TransformerEncoderOptions(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                        nhead(nhead),num_layers).
                        num_layers(num_layers)));
    }
    public static TransformerEncoderImpl TransformerEncoder(long d_model, long nhead,long num_layers) {
        return create(new TransformerEncoderImpl(new TransformerEncoderOptions(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                nhead(nhead),num_layers).
                num_layers(num_layers)));
    }

    public static TransformerEncoderImpl transformer_encoder(TransformerEncoderLayerOptions layerOptions,long num_layers) {
        return create(new TransformerEncoderImpl(new TransformerEncoderOptions(layerOptions ,num_layers).
                num_layers(num_layers)));
    }

    public static TransformerEncoderImpl transformer_encoder(TransformerEncoderOptions options) {
        return create(new TransformerEncoderImpl(options));
    }

    public static TransformerDecoderImpl transformer_decoder(String name,TransformerDecoderLayerOptions decoder_layer_options,
                                                              long num_layers) {
        return register(name, new TransformerDecoderImpl(new TransformerDecoderOptions(decoder_layer_options,num_layers)));
    }

    public static TransformerDecoderImpl transformer_decoder(String name, TransformerDecoderOptions options) {
        return register(name, new TransformerDecoderImpl(options));
    }

    public static TransformerDecoderImpl transformer_decoder(TransformerDecoderLayerOptions decoder_layer_options,
                                                             long num_layers) {
        return create(new TransformerDecoderImpl(new TransformerDecoderOptions(decoder_layer_options,num_layers)));
    }

    public static TransformerDecoderImpl transformer_decoder(String name,long d_model, long nhead,
                                                             long num_layers) {
        TransformerDecoderLayerOptions decoder_layer_options = new TransformerDecoderLayerOptions(d_model, nhead);
        decoder_layer_options.d_model(d_model);
        decoder_layer_options.nhead(nhead);
        return register(name, new TransformerDecoderImpl(new TransformerDecoderOptions(decoder_layer_options,num_layers)));
    }



    public static TransformerDecoderImpl transformer_decoder(long d_model, long nhead,
                                                             long num_layers) {
        TransformerDecoderLayerOptions decoder_layer_options = new TransformerDecoderLayerOptions(d_model, nhead);
        return create(new TransformerDecoderImpl(new TransformerDecoderOptions(decoder_layer_options,num_layers)));
    }


    public static TransformerDecoderImpl TransformerDecoder(String name,long d_model, long nhead,
                                                             long num_layers) {
        TransformerDecoderLayerOptions decoder_layer_options = new TransformerDecoderLayerOptions(d_model, nhead);
        decoder_layer_options.d_model(d_model);
        decoder_layer_options.nhead(nhead);
        return register(name, new TransformerDecoderImpl(new TransformerDecoderOptions(decoder_layer_options,num_layers)));
    }



    public static TransformerDecoderImpl TransformerDecoder(long d_model, long nhead,
                                                             long num_layers) {
        TransformerDecoderLayerOptions decoder_layer_options = new TransformerDecoderLayerOptions(d_model, nhead);
        return create(new TransformerDecoderImpl(new TransformerDecoderOptions(decoder_layer_options,num_layers)));
    }

    public static TransformerDecoderImpl transformer_decoder(TransformerDecoderOptions options) {
        return create(new TransformerDecoderImpl(options));
    }

    public static TransformerEncoderLayerImpl transformer_encoder_layer(String name, long d_model, long nhead, boolean batch_first) {
        return register(name, new TransformerEncoderLayerImpl(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                        nhead(nhead)));
    }



    public static TransformerEncoderLayerImpl transformer_encoder_layer(long d_model, long nhead, boolean batch_first) {
        return create(new TransformerEncoderLayerImpl(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                        nhead(nhead)));
    }

    public static TransformerEncoderLayerImpl TransformerEncoderLayer(String name, long d_model, long nhead, boolean batch_first) {
        return register(name, new TransformerEncoderLayerImpl(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                nhead(nhead)));
    }



    public static TransformerEncoderLayerImpl TransformerEncoderLayer(long d_model, long nhead, boolean batch_first) {
        return create(new TransformerEncoderLayerImpl(new TransformerEncoderLayerOptions(d_model, nhead).d_model(d_model).
                nhead(nhead)));
    }

    public static TransformerEncoderLayerImpl transformer_encoder_layer(String name, TransformerEncoderLayerOptions options) {
        return register(name, new TransformerEncoderLayerImpl(options));
    }
    public static TransformerEncoderLayerImpl transformer_encoder_layer(TransformerEncoderLayerOptions options) {
        return create(new TransformerEncoderLayerImpl(options));
    }

    public static TransformerDecoderLayerImpl transformer_decoder_layer(String name, long d_model, long nhead, boolean batch_first) {
        return register(name, new TransformerDecoderLayerImpl(new TransformerDecoderLayerOptions(d_model, nhead).d_model(d_model).
                        nhead(nhead)));
    }



    public static TransformerDecoderLayerImpl transformer_decoder_layer(long d_model, long nhead, boolean batch_first) {
        TransformerDecoderLayerOptions decoder_layer_options = new TransformerDecoderLayerOptions(d_model, nhead);
        decoder_layer_options.d_model(d_model);
        decoder_layer_options.nhead(nhead);
        var layer =  new TransformerDecoderLayerImpl(new TransformerDecoderLayerOptions(d_model, nhead).d_model(d_model).
                nhead(nhead));
//        if (batch_first) {
//            // 标记给调用方/包装层用；原生 Impl 吃不到 flag
//            layer.attr("batch_first", true); // 仅作文档/调试，不要指望它改 forward
//        }
//        layer.batch_first(batch_first);
        return create(layer);
    }

    public static TransformerDecoderLayerImpl TransformerDecoderLayer(String name, long d_model, long nhead, boolean batch_first) {
        return register(name, new TransformerDecoderLayerImpl(new TransformerDecoderLayerOptions(d_model, nhead).d_model(d_model).
                nhead(nhead)));
    }



    public static TransformerDecoderLayerImpl TransformerDecoderLayer(long d_model, long nhead, boolean batch_first) {
        TransformerDecoderLayerOptions decoder_layer_options = new TransformerDecoderLayerOptions(d_model, nhead);
        decoder_layer_options.d_model(d_model);
        decoder_layer_options.nhead(nhead);
        var layer =  new TransformerDecoderLayerImpl(new TransformerDecoderLayerOptions(d_model, nhead).d_model(d_model).
                nhead(nhead));
//        if (batch_first) {
//            // 标记给调用方/包装层用；原生 Impl 吃不到 flag
//            layer.attr("batch_first", true); // 仅作文档/调试，不要指望它改 forward
//        }
//        layer.batch_first(batch_first);
        return create(layer);
    }

    public static TransformerDecoderLayerImpl transformer_decoder_layer(String name, TransformerDecoderLayerOptions options) {
        return register(name, new TransformerDecoderLayerImpl(options));
    }
    public static TransformerDecoderLayerImpl transformer_decoder_layer(TransformerDecoderLayerOptions options) {
        return create(new TransformerDecoderLayerImpl(options));
    }

    public static MultiheadAttentionImpl multihead_attention(String name,long embed_dim, long num_heads) {
        return register(name, new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads)));
    }

    public static MultiheadAttentionImpl multihead_attention(String name,long embed_dim, long num_heads,float dropout, boolean bias) {
        return register(name, new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads).embed_dim(embed_dim).num_heads(num_heads).dropout(dropout).bias(bias)));
    }



    public static MultiheadAttentionImpl multihead_attention(long embed_dim, long num_heads) {
        return create(new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads)));
    }

    public static MultiheadAttentionImpl multihead_attention(long embed_dim, long num_heads,float dropout, boolean bias) {
        return create(new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads).embed_dim(embed_dim).num_heads(num_heads).dropout(dropout).bias(bias)));
    }


    public static MultiheadAttentionImpl MultiheadAttention(String name,long embed_dim, long num_heads) {
        return register(name, new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads)));
    }

    public static MultiheadAttentionImpl MultiheadAttention(String name,long embed_dim, long num_heads,float dropout, boolean bias) {
        return register(name, new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads).embed_dim(embed_dim).num_heads(num_heads).dropout(dropout).bias(bias)));
    }



    public static MultiheadAttentionImpl MultiheadAttention(long embed_dim, long num_heads) {
        return create(new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads)));
    }

    public static MultiheadAttentionImpl MultiheadAttention(long embed_dim, long num_heads,float dropout, boolean bias) {
        return create(new MultiheadAttentionImpl(new MultiheadAttentionOptions(embed_dim, num_heads).embed_dim(embed_dim).num_heads(num_heads).dropout(dropout).bias(bias)));
    }

    public static MultiheadAttentionImpl multihead_attention(String name, MultiheadAttentionOptions options) {
        return register(name, new MultiheadAttentionImpl(options));
    }
    public static MultiheadAttentionImpl multihead_attention(MultiheadAttentionOptions options) {
        return create(new MultiheadAttentionImpl(options));
    }

    // ========================================================================
    // ADAPTIVE LOG SOFTMAX WITH LOSS
    // ========================================================================

    public static AdaptiveLogSoftmaxWithLossImpl AdaptiveLogSoftmaxWithLoss(String name, long in_features, long n_classes, long[] cutoffs) {
        return register(name, new AdaptiveLogSoftmaxWithLossImpl(new AdaptiveLogSoftmaxWithLossOptions(in_features, n_classes, new LongVector(cutoffs)).n_classes(n_classes).in_features(in_features).cutoffs(new LongVector(cutoffs))));
    }


    public static AdaptiveLogSoftmaxWithLossImpl AdaptiveLogSoftmaxWithLoss(long in_features, long n_classes, long[] cutoffs) {
        return create(new AdaptiveLogSoftmaxWithLossImpl(new AdaptiveLogSoftmaxWithLossOptions(in_features, n_classes, new LongVector(cutoffs)).n_classes(n_classes).in_features(in_features).cutoffs(new LongVector(cutoffs))));
    }

    public static AdaptiveLogSoftmaxWithLossImpl adaptive_log_softmax_with_loss(String name, long in_features, long n_classes, long[] cutoffs) {
        return register(name, new AdaptiveLogSoftmaxWithLossImpl(new AdaptiveLogSoftmaxWithLossOptions(in_features, n_classes, new LongVector(cutoffs)).n_classes(n_classes).in_features(in_features).cutoffs(new LongVector(cutoffs))));
    }


    public static AdaptiveLogSoftmaxWithLossImpl adaptive_log_softmax_with_loss(long in_features, long n_classes, long[] cutoffs) {
        return create(new AdaptiveLogSoftmaxWithLossImpl(new AdaptiveLogSoftmaxWithLossOptions(in_features, n_classes, new LongVector(cutoffs)).n_classes(n_classes).in_features(in_features).cutoffs(new LongVector(cutoffs))));
    }

    public static AdaptiveLogSoftmaxWithLossImpl adaptive_log_softmax_with_loss(String name, AdaptiveLogSoftmaxWithLossOptions options) {
        return register(name, new AdaptiveLogSoftmaxWithLossImpl(options));
    }

    public static AdaptiveLogSoftmaxWithLossImpl adaptive_log_softmax_with_loss(AdaptiveLogSoftmaxWithLossOptions options) {
        return create(new AdaptiveLogSoftmaxWithLossImpl(options));
    }

    // ========================================================================
    // PASCALCASE ALIASES
    // ========================================================================
    // Java-friendly PascalCase overloads for every snake_case / mixed-case
    // method above. Each alias delegates to the matching method on this
    // class so any parameter conversion / result unwrapping is reused.

    // adaptive_avg_pool1d -> AdaptiveAvgPool1d
    public static AdaptiveAvgPool1dImpl AdaptiveAvgPool1d(String name, long outputSize) { return adaptive_avg_pool1d(name, outputSize); }
    public static AdaptiveAvgPool1dImpl AdaptiveAvgPool1d(long outputSize) { return adaptive_avg_pool1d(outputSize); }
    public static AdaptiveAvgPool1dImpl AdaptiveAvgPool1d(String name, AdaptiveAvgPool1dOptions options) { return adaptive_avg_pool1d(name, options); }
    public static AdaptiveAvgPool1dImpl AdaptiveAvgPool1d(AdaptiveAvgPool1dOptions options) { return adaptive_avg_pool1d(options); }

    // adaptive_avg_pool2d -> AdaptiveAvgPool2d
    public static AdaptiveAvgPool2dImpl AdaptiveAvgPool2d(String name, long outputSize) { return adaptive_avg_pool2d(name, outputSize); }
    public static AdaptiveAvgPool2dImpl AdaptiveAvgPool2d(long outputSize) { return adaptive_avg_pool2d(outputSize); }
    public static AdaptiveAvgPool2dImpl AdaptiveAvgPool2d(String name, AdaptiveAvgPool2dOptions options) { return adaptive_avg_pool2d(name, options); }
    public static AdaptiveAvgPool2dImpl AdaptiveAvgPool2d(AdaptiveAvgPool2dOptions options) { return adaptive_avg_pool2d(options); }

    // adaptive_avg_pool3d -> AdaptiveAvgPool3d
    public static AdaptiveAvgPool3dImpl AdaptiveAvgPool3d(String name, long outputSize) { return adaptive_avg_pool3d(name, outputSize); }
    public static AdaptiveAvgPool3dImpl AdaptiveAvgPool3d(long outputSize) { return adaptive_avg_pool3d(outputSize); }
    public static AdaptiveAvgPool3dImpl AdaptiveAvgPool3d(String name, AdaptiveAvgPool3dOptions options) { return adaptive_avg_pool3d(name, options); }
    public static AdaptiveAvgPool3dImpl AdaptiveAvgPool3d(AdaptiveAvgPool3dOptions options) { return adaptive_avg_pool3d(options); }

    // adaptive_max_pool1d -> AdaptiveMaxPool1d
    public static AdaptiveMaxPool1dImpl AdaptiveMaxPool1d(String name, long outputSize) { return adaptive_max_pool1d(name, outputSize); }
    public static AdaptiveMaxPool1dImpl AdaptiveMaxPool1d(long outputSize) { return adaptive_max_pool1d(outputSize); }
    public static AdaptiveMaxPool1dImpl AdaptiveMaxPool1d(String name, AdaptiveMaxPool1dOptions options) { return adaptive_max_pool1d(name, options); }
    public static AdaptiveMaxPool1dImpl AdaptiveMaxPool1d(AdaptiveMaxPool1dOptions options) { return adaptive_max_pool1d(options); }

    // adaptive_max_pool2d -> AdaptiveMaxPool2d
    public static AdaptiveMaxPool2dImpl AdaptiveMaxPool2d(String name, long outputSize) { return adaptive_max_pool2d(name, outputSize); }
    public static AdaptiveMaxPool2dImpl AdaptiveMaxPool2d(long outputSize) { return adaptive_max_pool2d(outputSize); }
    public static AdaptiveMaxPool2dImpl AdaptiveMaxPool2d(String name, AdaptiveMaxPool2dOptions options) { return adaptive_max_pool2d(name, options); }
    public static AdaptiveMaxPool2dImpl AdaptiveMaxPool2d(AdaptiveMaxPool2dOptions options) { return adaptive_max_pool2d(options); }

    // adaptive_max_pool3d -> AdaptiveMaxPool3d
    public static AdaptiveMaxPool3dImpl AdaptiveMaxPool3d(String name, long outputSize) { return adaptive_max_pool3d(name, outputSize); }
    public static AdaptiveMaxPool3dImpl AdaptiveMaxPool3d(long outputSize) { return adaptive_max_pool3d(outputSize); }
    public static AdaptiveMaxPool3dImpl AdaptiveMaxPool3d(String name, AdaptiveMaxPool3dOptions options) { return adaptive_max_pool3d(name, options); }
    public static AdaptiveMaxPool3dImpl AdaptiveMaxPool3d(AdaptiveMaxPool3dOptions options) { return adaptive_max_pool3d(options); }

    // alpha_dropout -> AlphaDropout
    public static AlphaDropoutImpl AlphaDropout(String name, float p) { return alpha_dropout(name, p); }
    public static AlphaDropoutImpl AlphaDropout(float p) { return alpha_dropout(p); }
    public static AlphaDropoutImpl AlphaDropout() { return alpha_dropout(); }

    // avg_pool1d -> AvgPool1d
    public static AvgPool1dImpl AvgPool1d(String name, long kernelSize) { return avg_pool1d(name, kernelSize); }
    public static AvgPool1dImpl AvgPool1d(String name, long kernelSize, long stride) { return avg_pool1d(name, kernelSize, stride); }
    public static AvgPool1dImpl AvgPool1d(long kernelSize) { return avg_pool1d(kernelSize); }
    public static AvgPool1dImpl AvgPool1d(String name, AvgPool1dOptions options) { return avg_pool1d(name, options); }
    public static AvgPool1dImpl AvgPool1d(AvgPool1dOptions options) { return avg_pool1d(options); }

    // avg_pool2d -> AvgPool2d
    public static AvgPool2dImpl AvgPool2d(String name, long kernelSize) { return avg_pool2d(name, kernelSize); }
    public static AvgPool2dImpl AvgPool2d(String name, long kernelSize, long stride) { return avg_pool2d(name, kernelSize, stride); }
    public static AvgPool2dImpl AvgPool2d(long kernelSize) { return avg_pool2d(kernelSize); }
    public static AvgPool2dImpl AvgPool2d(String name, AvgPool2dOptions options) { return avg_pool2d(name, options); }
    public static AvgPool2dImpl AvgPool2d(AvgPool2dOptions options) { return avg_pool2d(options); }

    // avg_pool3d -> AvgPool3d
    public static AvgPool3dImpl AvgPool3d(String name, long kernelSize) { return avg_pool3d(name, kernelSize); }
    public static AvgPool3dImpl AvgPool3d(String name, long kernelSize, long stride) { return avg_pool3d(name, kernelSize, stride); }
    public static AvgPool3dImpl AvgPool3d(long kernelSize) { return avg_pool3d(kernelSize); }
    public static AvgPool3dImpl AvgPool3d(String name, AvgPool3dOptions options) { return avg_pool3d(name, options); }
    public static AvgPool3dImpl AvgPool3d(AvgPool3dOptions options) { return avg_pool3d(options); }

    // bce_loss -> BceLoss
    public static BCELossImpl BceLoss(String name) { return bce_loss(name); }
    public static BCELossImpl BceLoss(String name, BCELossOptions options) { return bce_loss(name, options); }
    public static BCELossImpl BceLoss() { return bce_loss(); }
    public static BCELossImpl BceLoss(BCELossOptions options) { return bce_loss(options); }

    // bce_with_logits_loss -> BceWithLogitsLoss
    public static BCEWithLogitsLossImpl BceWithLogitsLoss(String name) { return bce_with_logits_loss(name); }
    public static BCEWithLogitsLossImpl BceWithLogitsLoss(String name, BCEWithLogitsLossOptions options) { return bce_with_logits_loss(name, options); }
    public static BCEWithLogitsLossImpl BceWithLogitsLoss() { return bce_with_logits_loss(); }
    public static BCEWithLogitsLossImpl BceWithLogitsLoss(BCEWithLogitsLossOptions options) { return bce_with_logits_loss(options); }

    // constant_pad1d -> ConstantPad1d
    public static ConstantPad1dImpl ConstantPad1d(String name, long padding, float value) { return constant_pad1d(name, padding, value); }
    public static ConstantPad1dImpl ConstantPad1d(long padding, float value) { return constant_pad1d(padding, value); }
    public static ConstantPad1dImpl ConstantPad1d(String name, ConstantPad1dOptions options) { return constant_pad1d(name, options); }
    public static ConstantPad1dImpl ConstantPad1d(ConstantPad1dOptions options) { return constant_pad1d(options); }

    // constant_pad2d -> ConstantPad2d
    public static ConstantPad2dImpl ConstantPad2d(String name, long padding, float value) { return constant_pad2d(name, padding, value); }
    public static ConstantPad2dImpl ConstantPad2d(String name, long... padding) { return constant_pad2d(name, padding); }
    public static ConstantPad2dImpl ConstantPad2d(long padding, float value) { return constant_pad2d(padding, value); }
    public static ConstantPad2dImpl ConstantPad2d(String name, ConstantPad2dOptions options) { return constant_pad2d(name, options); }
    public static ConstantPad2dImpl ConstantPad2d(ConstantPad2dOptions options) { return constant_pad2d(options); }

    // constant_pad3d -> ConstantPad3d
    public static ConstantPad3dImpl ConstantPad3d(String name, long... padding) { return constant_pad3d(name, padding); }
    public static ConstantPad3dImpl ConstantPad3d(long padding, float value) { return constant_pad3d(padding, value); }
    public static ConstantPad3dImpl ConstantPad3d(String name, ConstantPad3dOptions options) { return constant_pad3d(name, options); }
    public static ConstantPad3dImpl ConstantPad3d(ConstantPad3dOptions options) { return constant_pad3d(options); }

    // conv_transpose1d -> ConvTranspose1d
    public static ConvTranspose1dImpl ConvTranspose1d(String name, long inChannels, long outChannels, long... kernelSize) { return conv_transpose1d(name, inChannels, outChannels, kernelSize); }
    public static ConvTranspose1dImpl ConvTranspose1d(String name, long inChannels, long outChannels, long[] kernelSize, long... stride) { return conv_transpose1d(name, inChannels, outChannels, kernelSize, stride); }
    public static ConvTranspose1dImpl ConvTranspose1d(long inChannels, long outChannels, long... kernelSize) { return conv_transpose1d(inChannels, outChannels, kernelSize); }
    public static ConvTranspose1dImpl ConvTranspose1d(String name, ConvTranspose1dOptions options) { return conv_transpose1d(name, options); }

    // conv_transpose2d -> ConvTranspose2d
    public static ConvTranspose2dImpl ConvTranspose2d(String name, long inChannels, long outChannels, long kernelSize) { return conv_transpose2d(name, inChannels, outChannels, kernelSize); }
    public static ConvTranspose2dImpl ConvTranspose2d(String name, long inChannels, long outChannels, long kernelSize, long stride) { return conv_transpose2d(name, inChannels, outChannels, kernelSize, stride); }
    public static ConvTranspose2dImpl ConvTranspose2d(long inChannels, long outChannels, long kernelSize) { return conv_transpose2d(inChannels, outChannels, kernelSize); }
    public static ConvTranspose2dImpl ConvTranspose2d(String name, ConvTranspose2dOptions options) { return conv_transpose2d(name, options); }
    public static ConvTranspose2dImpl ConvTranspose2d(ConvTranspose2dOptions options) { return conv_transpose2d(options); }

    // conv_transpose3d -> ConvTranspose3d
    public static ConvTranspose3dImpl ConvTranspose3d(long inChannels, long outChannels, long kernelSize) { return conv_transpose3d(inChannels, outChannels, kernelSize); }
    public static ConvTranspose3dImpl ConvTranspose3d(String name, long inChannels, long outChannels, long kernelSize) { return conv_transpose3d(name, inChannels, outChannels, kernelSize); }
    public static ConvTranspose3dImpl ConvTranspose3d(String name, long inChannels, long outChannels, long kernelSize, long stride) { return conv_transpose3d(name, inChannels, outChannels, kernelSize, stride); }
    public static ConvTranspose3dImpl ConvTranspose3d(String name, ConvTranspose3dOptions options) { return conv_transpose3d(name, options); }
    public static ConvTranspose3dImpl ConvTranspose3d(ConvTranspose3dOptions options) { return conv_transpose3d(options); }

    // cosine_embedding_loss -> CosineEmbeddingLoss
    public static CosineEmbeddingLossImpl CosineEmbeddingLoss(String name) { return cosine_embedding_loss(name); }
    public static CosineEmbeddingLossImpl CosineEmbeddingLoss(String name, CosineEmbeddingLossOptions options) { return cosine_embedding_loss(name, options); }
    public static CosineEmbeddingLossImpl CosineEmbeddingLoss() { return cosine_embedding_loss(); }
    public static CosineEmbeddingLossImpl CosineEmbeddingLoss(CosineEmbeddingLossOptions options) { return cosine_embedding_loss(options); }

    // cross_entropy_loss -> CrossEntropyLoss
    public static CrossEntropyLossImpl CrossEntropyLoss(String name) { return cross_entropy_loss(name); }
    public static CrossEntropyLossImpl CrossEntropyLoss(String name, CrossEntropyLossOptions options) { return cross_entropy_loss(name, options); }
    public static CrossEntropyLossImpl CrossEntropyLoss() { return cross_entropy_loss(); }
    public static CrossEntropyLossImpl CrossEntropyLoss(CrossEntropyLossOptions options) { return cross_entropy_loss(options); }

    // cross_map_lrn2d -> CrossMapLrn2d
    public static CrossMapLRN2dImpl CrossMapLrn2d(String name, long size) { return cross_map_lrn2d(name, size); }
    public static CrossMapLRN2dImpl CrossMapLrn2d(long size) { return cross_map_lrn2d(size); }
    public static CrossMapLRN2dImpl CrossMapLrn2d(String name, CrossMapLRN2dOptions options) { return cross_map_lrn2d(name, options); }
    public static CrossMapLRN2dImpl CrossMapLrn2d(CrossMapLRN2dOptions options) { return cross_map_lrn2d(options); }

    // ctc_loss -> CtcLoss
    public static CTCLossImpl CtcLoss(String name) { return ctc_loss(name); }
    public static CTCLossImpl CtcLoss(String name, CTCLossOptions options) { return ctc_loss(name, options); }
    public static CTCLossImpl CtcLoss() { return ctc_loss(); }
    public static CTCLossImpl CtcLoss(CTCLossOptions options) { return ctc_loss(options); }

    // feature_alpha_dropout -> FeatureAlphaDropout
    public static FeatureAlphaDropoutImpl FeatureAlphaDropout(String name, float p) { return feature_alpha_dropout(name, p); }
    public static FeatureAlphaDropoutImpl FeatureAlphaDropout(float p) { return feature_alpha_dropout(p); }
    public static FeatureAlphaDropoutImpl FeatureAlphaDropout() { return feature_alpha_dropout(); }

    // fractional_max_pool2d -> FractionalMaxPool2d
    public static FractionalMaxPool2dImpl FractionalMaxPool2d(String name, FractionalMaxPool2dOptions options) { return fractional_max_pool2d(name, options); }
    public static FractionalMaxPool2dImpl FractionalMaxPool2d(FractionalMaxPool2dOptions options) { return fractional_max_pool2d(options); }
    public static FractionalMaxPool2dImpl FractionalMaxPool2d(String name, long kernelSize, long ... outputSize) { return fractional_max_pool2d(name, kernelSize, outputSize); }
    public static FractionalMaxPool2dImpl FractionalMaxPool2d(long kernelSize, long ... outputSize) { return fractional_max_pool2d(kernelSize, outputSize); }

    // fractional_max_pool3d -> FractionalMaxPool3d
    public static FractionalMaxPool3dImpl FractionalMaxPool3d(String name, long kernelSize, long ... outputSize) { return fractional_max_pool3d(name, kernelSize, outputSize); }
    public static FractionalMaxPool3dImpl FractionalMaxPool3d(long kernelSize, long ... outputSize) { return fractional_max_pool3d(kernelSize, outputSize); }
    public static FractionalMaxPool3dImpl FractionalMaxPool3d(String name, FractionalMaxPool3dOptions options) { return fractional_max_pool3d(name, options); }
    public static FractionalMaxPool3dImpl FractionalMaxPool3d(FractionalMaxPool3dOptions options) { return fractional_max_pool3d(options); }

    // gru_cell -> GruCell
    public static GRUCellImpl GruCell(String name, long inputSize, long hiddenSize) { return gru_cell(name, inputSize, hiddenSize); }
    public static GRUCellImpl GruCell(long inputSize, long hiddenSize) { return gru_cell(inputSize, hiddenSize); }
    public static GRUCellImpl GruCell(String name, GRUCellOptions options) { return gru_cell(name, options); }
    public static GRUCellImpl GruCell(GRUCellOptions options) { return gru_cell(options); }

    // hinge_embedding_loss -> HingeEmbeddingLoss
    public static HingeEmbeddingLossImpl HingeEmbeddingLoss(String name) { return hinge_embedding_loss(name); }
    public static HingeEmbeddingLossImpl HingeEmbeddingLoss(String name, HingeEmbeddingLossOptions options) { return hinge_embedding_loss(name, options); }
    public static HingeEmbeddingLossImpl HingeEmbeddingLoss() { return hinge_embedding_loss(); }
    public static HingeEmbeddingLossImpl HingeEmbeddingLoss(HingeEmbeddingLossOptions options) { return hinge_embedding_loss(options); }

    // huber_loss -> HuberLoss
    public static HuberLossImpl HuberLoss(String name) { return huber_loss(name); }
    public static HuberLossImpl HuberLoss(String name, HuberLossOptions options) { return huber_loss(name, options); }
    public static HuberLossImpl HuberLoss() { return huber_loss(); }
    public static HuberLossImpl HuberLoss(HuberLossOptions options) { return huber_loss(options); }

    // kl_div_loss -> KlDivLoss
    public static KLDivLossImpl KlDivLoss(String name) { return kl_div_loss(name); }
    public static KLDivLossImpl KlDivLoss(String name, KLDivLossOptions options) { return kl_div_loss(name, options); }
    public static KLDivLossImpl KlDivLoss() { return kl_div_loss(); }
    public static KLDivLossImpl KlDivLoss(KLDivLossOptions options) { return kl_div_loss(options); }

    // l1_loss -> L1Loss
    public static L1LossImpl L1Loss(String name) { return l1_loss(name); }
    public static L1LossImpl L1Loss(String name, L1LossOptions options) { return l1_loss(name, options); }
    public static L1LossImpl L1Loss() { return l1_loss(); }
    public static L1LossImpl L1Loss(L1LossOptions options) { return l1_loss(options); }

    // leaky_relu -> LeakyRelu
    public static LeakyReLUImpl LeakyRelu(String name) { return leaky_relu(name); }
    public static LeakyReLUImpl LeakyRelu(String name, float negativeSlope) { return leaky_relu(name, negativeSlope); }
    public static LeakyReLUImpl LeakyRelu(String name, float negativeSlope, boolean inplace) { return leaky_relu(name, negativeSlope, inplace); }
    public static LeakyReLUImpl LeakyRelu() { return leaky_relu(); }
    public static LeakyReLUImpl LeakyRelu(String name, LeakyReLUOptions options) { return leaky_relu(name, options); }
    public static LeakyReLUImpl LeakyRelu(LeakyReLUOptions options) { return leaky_relu(options); }

    // log_sigmoid -> LogSigmoid
    public static LogSigmoidImpl LogSigmoid(String name) { return log_sigmoid(name); }
    public static LogSigmoidImpl LogSigmoid() { return log_sigmoid(); }

    // lp_pool1d -> LpPool1d
    public static LPPool1dImpl LpPool1d(String name, long kernelSize, double normType) { return lp_pool1d(name, kernelSize, normType); }
    public static LPPool1dImpl LpPool1d(long kernelSize, double normType) { return lp_pool1d(kernelSize, normType); }
    public static LPPool1dImpl LpPool1d(String name, LPPool1dOptions options) { return lp_pool1d(name, options); }
    public static LPPool1dImpl LpPool1d(LPPool1dOptions options) { return lp_pool1d(options); }

    // lp_pool2d -> LpPool2d
    public static LPPool2dImpl LpPool2d(String name, long kernelSize, double normType) { return lp_pool2d(name, kernelSize, normType); }
    public static LPPool2dImpl LpPool2d(long kernelSize, double normType) { return lp_pool2d(kernelSize, normType); }
    public static LPPool2dImpl LpPool2d(String name, LPPool2dOptions options) { return lp_pool2d(name, options); }
    public static LPPool2dImpl LpPool2d(LPPool2dOptions options) { return lp_pool2d(options); }

    // lp_pool3d -> LpPool3d
    public static LPPool3dImpl LpPool3d(String name, long kernelSize, double normType) { return lp_pool3d(name, kernelSize, normType); }
    public static LPPool3dImpl LpPool3d(long kernelSize, double normType) { return lp_pool3d(kernelSize, normType); }
    public static LPPool3dImpl LpPool3d(String name, LPPool3dOptions options) { return lp_pool3d(name, options); }
    public static LPPool3dImpl LpPool3d(LPPool3dOptions options) { return lp_pool3d(options); }

    // lstm_cell -> LstmCell
    public static LSTMCellImpl LstmCell(String name, long inputSize, long hiddenSize) { return lstm_cell(name, inputSize, hiddenSize); }
    public static LSTMCellImpl LstmCell(long inputSize, long hiddenSize) { return lstm_cell(inputSize, hiddenSize); }
    public static LSTMCellImpl LstmCell(String name, LSTMCellOptions options) { return lstm_cell(name, options); }
    public static LSTMCellImpl LstmCell(LSTMCellOptions options) { return lstm_cell(options); }

    // margin_ranking_loss -> MarginRankingLoss
    public static MarginRankingLossImpl MarginRankingLoss(String name) { return margin_ranking_loss(name); }
    public static MarginRankingLossImpl MarginRankingLoss(String name, MarginRankingLossOptions options) { return margin_ranking_loss(name, options); }
    public static MarginRankingLossImpl MarginRankingLoss() { return margin_ranking_loss(); }
    public static MarginRankingLossImpl MarginRankingLoss(MarginRankingLossOptions options) { return margin_ranking_loss(options); }

    // max_pool1d -> MaxPool1d
    public static MaxPool1dImpl MaxPool1d(String name, long kernelSize) { return max_pool1d(name, kernelSize); }
    public static MaxPool1dImpl MaxPool1d(String name, long kernelSize, long stride) { return max_pool1d(name, kernelSize, stride); }
    public static MaxPool1dImpl MaxPool1d(long kernelSize) { return max_pool1d(kernelSize); }
    public static MaxPool1dImpl MaxPool1d(String name, MaxPool1dOptions options) { return max_pool1d(name, options); }
    public static MaxPool1dImpl MaxPool1d(MaxPool1dOptions options) { return max_pool1d(options); }

    // max_pool2d -> MaxPool2d
    public static MaxPool2dImpl MaxPool2d(String name, long kernelSize) { return max_pool2d(name, kernelSize); }
    public static MaxPool2dImpl MaxPool2d(String name, long kernelSize, long stride) { return max_pool2d(name, kernelSize, stride); }
    public static MaxPool2dImpl MaxPool2d(long kernelSize) { return max_pool2d(kernelSize); }
    public static MaxPool2dImpl MaxPool2d(String name, MaxPool2dOptions options) { return max_pool2d(name, options); }
    public static MaxPool2dImpl MaxPool2d(MaxPool2dOptions options) { return max_pool2d(options); }

    // max_pool3d -> MaxPool3d
    public static MaxPool3dImpl MaxPool3d(String name, long kernelSize) { return max_pool3d(name, kernelSize); }
    public static MaxPool3dImpl MaxPool3d(String name, long kernelSize, long stride) { return max_pool3d(name, kernelSize, stride); }
    public static MaxPool3dImpl MaxPool3d(long kernelSize) { return max_pool3d(kernelSize); }
    public static MaxPool3dImpl MaxPool3d(String name, MaxPool3dOptions options) { return max_pool3d(name, options); }
    public static MaxPool3dImpl MaxPool3d(MaxPool3dOptions options) { return max_pool3d(options); }

    // max_unpool1d -> MaxUnpool1d
    public static MaxUnpool1dImpl MaxUnpool1d(String name, long kernelSize) { return max_unpool1d(name, kernelSize); }
    public static MaxUnpool1dImpl MaxUnpool1d(long kernelSize) { return max_unpool1d(kernelSize); }
    public static MaxUnpool1dImpl MaxUnpool1d(String name, MaxUnpool1dOptions options) { return max_unpool1d(name, options); }
    public static MaxUnpool1dImpl MaxUnpool1d(MaxUnpool1dOptions options) { return max_unpool1d(options); }

    // max_unpool2d -> MaxUnpool2d
    public static MaxUnpool2dImpl MaxUnpool2d(String name, long kernelSize) { return max_unpool2d(name, kernelSize); }
    public static MaxUnpool2dImpl MaxUnpool2d(long kernelSize) { return max_unpool2d(kernelSize); }
    public static MaxUnpool2dImpl MaxUnpool2d(String name, MaxUnpool2dOptions options) { return max_unpool2d(name, options); }
    public static MaxUnpool2dImpl MaxUnpool2d(MaxUnpool2dOptions options) { return max_unpool2d(options); }

    // max_unpool3d -> MaxUnpool3d
    public static MaxUnpool3dImpl MaxUnpool3d(String name, long kernelSize) { return max_unpool3d(name, kernelSize); }
    public static MaxUnpool3dImpl MaxUnpool3d(long kernelSize) { return max_unpool3d(kernelSize); }
    public static MaxUnpool3dImpl MaxUnpool3d(String name, MaxUnpool3dOptions options) { return max_unpool3d(name, options); }
    public static MaxUnpool3dImpl MaxUnpool3d(MaxUnpool3dOptions options) { return max_unpool3d(options); }

    // mse_loss -> MseLoss
    public static MSELossImpl MseLoss(String name) { return mse_loss(name); }
    public static MSELossImpl MseLoss(String name, MSELossOptions options) { return mse_loss(name, options); }
    public static MSELossImpl MseLoss() { return mse_loss(); }
    public static MSELossImpl MseLoss(MSELossOptions options) { return mse_loss(options); }

    // multi_label_margin_loss -> MultiLabelMarginLoss
    public static MultiLabelMarginLossImpl MultiLabelMarginLoss(String name) { return multi_label_margin_loss(name); }
    public static MultiLabelMarginLossImpl MultiLabelMarginLoss(String name, MultiLabelMarginLossOptions options) { return multi_label_margin_loss(name, options); }
    public static MultiLabelMarginLossImpl MultiLabelMarginLoss() { return multi_label_margin_loss(); }
    public static MultiLabelMarginLossImpl MultiLabelMarginLoss(MultiLabelMarginLossOptions options) { return multi_label_margin_loss(options); }

    // multi_label_soft_margin_loss -> MultiLabelSoftMarginLoss
    public static MultiLabelSoftMarginLossImpl MultiLabelSoftMarginLoss(String name) { return multi_label_soft_margin_loss(name); }
    public static MultiLabelSoftMarginLossImpl MultiLabelSoftMarginLoss(String name, MultiLabelSoftMarginLossOptions options) { return multi_label_soft_margin_loss(name, options); }
    public static MultiLabelSoftMarginLossImpl MultiLabelSoftMarginLoss() { return multi_label_soft_margin_loss(); }
    public static MultiLabelSoftMarginLossImpl MultiLabelSoftMarginLoss(MultiLabelSoftMarginLossOptions options) { return multi_label_soft_margin_loss(options); }

    // multi_margin_loss -> MultiMarginLoss
    public static MultiMarginLossImpl MultiMarginLoss(String name) { return multi_margin_loss(name); }
    public static MultiMarginLossImpl MultiMarginLoss(String name, MultiMarginLossOptions options) { return multi_margin_loss(name, options); }
    public static MultiMarginLossImpl MultiMarginLoss() { return multi_margin_loss(); }
    public static MultiMarginLossImpl MultiMarginLoss(MultiMarginLossOptions options) { return multi_margin_loss(options); }

    // nll_loss -> NllLoss
    public static NLLLossImpl NllLoss(String name) { return nll_loss(name); }
    public static NLLLossImpl NllLoss(String name, NLLLossOptions options) { return nll_loss(name, options); }
    public static NLLLossImpl NllLoss() { return nll_loss(); }
    public static NLLLossImpl NllLoss(NLLLossOptions options) { return nll_loss(options); }

    // pixel_shuffle -> PixelShuffle
    public static PixelShuffleImpl PixelShuffle(String name, long upscaleFactor) { return pixel_shuffle(name, upscaleFactor); }
    public static PixelShuffleImpl PixelShuffle(long upscaleFactor) { return pixel_shuffle(upscaleFactor); }
    public static PixelShuffleImpl PixelShuffle(String name, PixelShuffleOptions options) { return pixel_shuffle(name, options); }
    public static PixelShuffleImpl PixelShuffle(PixelShuffleOptions options) { return pixel_shuffle(options); }

    // pixel_unshuffle -> PixelUnshuffle
    public static PixelUnshuffleImpl PixelUnshuffle(String name, long downscaleFactor) { return pixel_unshuffle(name, downscaleFactor); }
    public static PixelUnshuffleImpl PixelUnshuffle(long downscaleFactor) { return pixel_unshuffle(downscaleFactor); }
    public static PixelUnshuffleImpl PixelUnshuffle(String name, PixelUnshuffleOptions options) { return pixel_unshuffle(name, options); }
    public static PixelUnshuffleImpl PixelUnshuffle(PixelUnshuffleOptions options) { return pixel_unshuffle(options); }

    // poisson_nll_loss -> PoissonNllLoss
    public static PoissonNLLLossImpl PoissonNllLoss(String name) { return poisson_nll_loss(name); }
    public static PoissonNLLLossImpl PoissonNllLoss(String name, PoissonNLLLossOptions options) { return poisson_nll_loss(name, options); }
    public static PoissonNLLLossImpl PoissonNllLoss() { return poisson_nll_loss(); }
    public static PoissonNLLLossImpl PoissonNllLoss(PoissonNLLLossOptions options) { return poisson_nll_loss(options); }

    // reflection_pad1d -> ReflectionPad1d
    public static ReflectionPad1dImpl ReflectionPad1d(String name, long padding) { return reflection_pad1d(name, padding); }
    public static ReflectionPad1dImpl ReflectionPad1d(long padding) { return reflection_pad1d(padding); }
    public static ReflectionPad1dImpl ReflectionPad1d(String name, ReflectionPad1dOptions options) { return reflection_pad1d(name, options); }
    public static ReflectionPad1dImpl ReflectionPad1d(ReflectionPad1dOptions options) { return reflection_pad1d(options); }

    // reflection_pad2d -> ReflectionPad2d
    public static ReflectionPad2dImpl ReflectionPad2d(String name, long padding) { return reflection_pad2d(name, padding); }
    public static ReflectionPad2dImpl ReflectionPad2d(String name, long... padding) { return reflection_pad2d(name, padding); }
    public static ReflectionPad2dImpl ReflectionPad2d(long padding) { return reflection_pad2d(padding); }
    public static ReflectionPad2dImpl ReflectionPad2d(String name, ReflectionPad2dOptions options) { return reflection_pad2d(name, options); }
    public static ReflectionPad2dImpl ReflectionPad2d(ReflectionPad2dOptions options) { return reflection_pad2d(options); }

    // reflection_pad3d -> ReflectionPad3d
    public static ReflectionPad3dImpl ReflectionPad3d(String name, long padding) { return reflection_pad3d(name, padding); }
    public static ReflectionPad3dImpl ReflectionPad3d(String name, long... padding) { return reflection_pad3d(name, padding); }
    public static ReflectionPad3dImpl ReflectionPad3d(long padding) { return reflection_pad3d(padding); }
    public static ReflectionPad3dImpl ReflectionPad3d(long... padding) { return reflection_pad3d(padding); }
    public static ReflectionPad3dImpl ReflectionPad3d(String name, ReflectionPad3dOptions options) { return reflection_pad3d(name, options); }
    public static ReflectionPad3dImpl ReflectionPad3d(ReflectionPad3dOptions options) { return reflection_pad3d(options); }

    // replication_pad1d -> ReplicationPad1d
    public static ReplicationPad1dImpl ReplicationPad1d(String name, long padding) { return replication_pad1d(name, padding); }
    public static ReplicationPad1dImpl ReplicationPad1d(long padding) { return replication_pad1d(padding); }
    public static ReplicationPad1dImpl ReplicationPad1d(String name, ReplicationPad1dOptions options) { return replication_pad1d(name, options); }
    public static ReplicationPad1dImpl ReplicationPad1d(ReplicationPad1dOptions options) { return replication_pad1d(options); }

    // replication_pad2d -> ReplicationPad2d
    public static ReplicationPad2dImpl ReplicationPad2d(String name, long padding) { return replication_pad2d(name, padding); }
    public static ReplicationPad2dImpl ReplicationPad2d(String name, long... padding) { return replication_pad2d(name, padding); }
    public static ReplicationPad2dImpl ReplicationPad2d(long padding) { return replication_pad2d(padding); }
    public static ReplicationPad2dImpl ReplicationPad2d(String name, ReplicationPad2dOptions options) { return replication_pad2d(name, options); }
    public static ReplicationPad2dImpl ReplicationPad2d(ReplicationPad2dOptions options) { return replication_pad2d(options); }

    // replication_pad3d -> ReplicationPad3d
    public static ReplicationPad3dImpl ReplicationPad3d(String name, long padding) { return replication_pad3d(name, padding); }
    public static ReplicationPad3dImpl ReplicationPad3d(String name, long... padding) { return replication_pad3d(name, padding); }
    public static ReplicationPad3dImpl ReplicationPad3d(long padding) { return replication_pad3d(padding); }
    public static ReplicationPad3dImpl ReplicationPad3d(long... padding) { return replication_pad3d(padding); }
    public static ReplicationPad3dImpl ReplicationPad3d(String name, ReplicationPad3dOptions options) { return replication_pad3d(name, options); }
    public static ReplicationPad3dImpl ReplicationPad3d(ReplicationPad3dOptions options) { return replication_pad3d(options); }

    // rnn_cell -> RnnCell
    public static RNNCellImpl RnnCell(String name, long inputSize, long hiddenSize) { return rnn_cell(name, inputSize, hiddenSize); }
    public static RNNCellImpl RnnCell(long inputSize, long hiddenSize) { return rnn_cell(inputSize, hiddenSize); }
    public static RNNCellImpl RnnCell(String name, RNNCellOptions options) { return rnn_cell(name, options); }
    public static RNNCellImpl RnnCell(RNNCellOptions options) { return rnn_cell(options); }

    // smooth_l1_loss -> SmoothL1Loss
    public static SmoothL1LossImpl SmoothL1Loss(String name) { return smooth_l1_loss(name); }
    public static SmoothL1LossImpl SmoothL1Loss(String name, SmoothL1LossOptions options) { return smooth_l1_loss(name, options); }
    public static SmoothL1LossImpl SmoothL1Loss() { return smooth_l1_loss(); }
    public static SmoothL1LossImpl SmoothL1Loss(SmoothL1LossOptions options) { return smooth_l1_loss(options); }

    // soft_margin_loss -> SoftMarginLoss
    public static SoftMarginLossImpl SoftMarginLoss(String name) { return soft_margin_loss(name); }
    public static SoftMarginLossImpl SoftMarginLoss(String name, SoftMarginLossOptions options) { return soft_margin_loss(name, options); }
    public static SoftMarginLossImpl SoftMarginLoss() { return soft_margin_loss(); }
    public static SoftMarginLossImpl SoftMarginLoss(SoftMarginLossOptions options) { return soft_margin_loss(options); }

    // triplet_margin_loss -> TripletMarginLoss
    public static TripletMarginLossImpl TripletMarginLoss(String name) { return triplet_margin_loss(name); }
    public static TripletMarginLossImpl TripletMarginLoss(String name, TripletMarginLossOptions options) { return triplet_margin_loss(name, options); }
    public static TripletMarginLossImpl TripletMarginLoss() { return triplet_margin_loss(); }
    public static TripletMarginLossImpl TripletMarginLoss(TripletMarginLossOptions options) { return triplet_margin_loss(options); }

    // triplet_margin_with_distance_loss -> TripletMarginWithDistanceLoss
    public static TripletMarginWithDistanceLossImpl TripletMarginWithDistanceLoss(String name) { return triplet_margin_with_distance_loss(name); }
    public static TripletMarginWithDistanceLossImpl TripletMarginWithDistanceLoss() { return triplet_margin_with_distance_loss(); }
    public static TripletMarginWithDistanceLossImpl TripletMarginWithDistanceLoss(String name, TripletMarginWithDistanceLossOptions options) { return triplet_margin_with_distance_loss(name, options); }
    public static TripletMarginWithDistanceLossImpl TripletMarginWithDistanceLoss(TripletMarginWithDistanceLossOptions options) { return triplet_margin_with_distance_loss(options); }

    // zero_pad1d -> ZeroPad1d
    public static ZeroPad1dImpl ZeroPad1d(String name, long padding) { return zero_pad1d(name, padding); }
    public static ZeroPad1dImpl ZeroPad1d(long padding) { return zero_pad1d(padding); }
    public static ZeroPad1dImpl ZeroPad1d(String name, ZeroPad1dOptions options) { return zero_pad1d(name, options); }
    public static ZeroPad1dImpl ZeroPad1d(ZeroPad1dOptions options) { return zero_pad1d(options); }

    // zero_pad2d -> ZeroPad2d
    public static ZeroPad2dImpl ZeroPad2d(String name, long padding) { return zero_pad2d(name, padding); }
    public static ZeroPad2dImpl ZeroPad2d(long padding) { return zero_pad2d(padding); }
    public static ZeroPad2dImpl ZeroPad2d(String name, ZeroPad2dOptions options) { return zero_pad2d(name, options); }
    public static ZeroPad2dImpl ZeroPad2d(ZeroPad2dOptions options) { return zero_pad2d(options); }

    // zero_pad3d -> ZeroPad3d
    public static ZeroPad3dImpl ZeroPad3d(String name, long padding) { return zero_pad3d(name, padding); }
    public static ZeroPad3dImpl ZeroPad3d(long padding) { return zero_pad3d(padding); }
    public static ZeroPad3dImpl ZeroPad3d(String name, ZeroPad3dOptions options) { return zero_pad3d(name, options); }
    public static ZeroPad3dImpl ZeroPad3d(ZeroPad3dOptions options) { return zero_pad3d(options); }

}
