/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.util.HashMap;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Convert functional callback (old-style) to object.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:322-341}
 * （{@code class ConvertCallback(BaseCallback)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, callback: Callable[[dict, dict], bool] | None, verbose: int = 0):
 *     super().__init__(verbose)
 *     self.callback = callback
 *
 * def _on_step(self) -> bool:
 *     if self.callback is not None:
 *         return self.callback(self.locals, self.globals)
 *     return True
 * }</pre>
 *
 * <p>Java 侧提供多种重载以适配不同函数式接口风格；核心构造函数接收
 * {@link BiFunction}，签名与 Python 一致：{@code (locals, globals) -> boolean}。</p>
 */
public class ConvertCallback extends BaseCallback {

    /** Python 对应的 {@code callback(locals, globals) -> boolean}。 */
    private final BiFunction<Map<String, Object>, Map<String, Object>, Boolean> callback;

    // ── Java 侧便捷重载 ─────────────────────────────────────

    private final Runnable onStepFunc;
    private final Consumer<Map<String, Object>> onRolloutEndFunc;
    private final Supplier<Boolean> shouldContinueFunc;

    /**
     * @param callback the Python-equivalent callback: {@code (locals, globals) -> boolean}
     */
    public ConvertCallback(BiFunction<Map<String, Object>, Map<String, Object>, Boolean> callback) {
        this(callback, 0);
    }

    /**
     * @param callback the Python-equivalent callback: {@code (locals, globals) -> boolean}
     * @param verbose  Verbosity level
     */
    public ConvertCallback(BiFunction<Map<String, Object>, Map<String, Object>, Boolean> callback, int verbose) {
        super(verbose);
        this.callback = callback;
        this.onStepFunc = null;
        this.onRolloutEndFunc = null;
        this.shouldContinueFunc = null;
    }

    /**
     * @param onStep a simple per-step action
     */
    public ConvertCallback(Runnable onStep) {
        this.callback = null;
        this.onStepFunc = onStep;
        this.onRolloutEndFunc = null;
        this.shouldContinueFunc = null;
    }

    /**
     * @param onRolloutEnd a rollout-end action
     */
    public ConvertCallback(Consumer<Map<String, Object>> onRolloutEnd) {
        this.callback = null;
        this.onStepFunc = null;
        this.onRolloutEndFunc = onRolloutEnd;
        this.shouldContinueFunc = null;
    }

    /**
     * @param shouldContinue a supplier deciding whether training continues
     */
    public ConvertCallback(Supplier<Boolean> shouldContinue) {
        this.callback = null;
        this.onStepFunc = null;
        this.onRolloutEndFunc = null;
        this.shouldContinueFunc = shouldContinue;
    }

    @Override
    protected boolean onStepHook() {
        if (callback != null) {
            Boolean r = callback.apply(locals, globals);
            return r == null || r;
        }
        if (onStepFunc != null) {
            onStepFunc.run();
        }
        if (shouldContinueFunc != null) {
            return shouldContinueFunc.get();
        }
        return continueTraining;
    }

    @Override
    protected void onRolloutEndHook() {
        if (onRolloutEndFunc != null) {
            onRolloutEndFunc.accept(new HashMap<>());
        }
    }
}
