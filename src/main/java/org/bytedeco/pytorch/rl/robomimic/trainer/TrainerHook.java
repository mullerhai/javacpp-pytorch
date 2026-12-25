/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's trainer hooks.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.robomimic.trainer;

import java.util.Arrays;
import java.util.List;

/**
 * Interface for training hooks that can be called at various points
 * during the training loop.
 *
 * <p>
 * Hooks provide a way to extend the training loop without modifying
 * the core training logic. They can be used to implement logging,
 * checkpointing, early stopping, and other training utilities.
 * </p>
 *
 * <h2>Usage Example</h2>
 *
 * <pre>{@code
 * // Create a custom hook
 * TrainerHook myHook = new TrainerHook() {
 *     @Override
 *     public String[] getEvents() {
 *         return new String[]{ON_STEP_END, ON_EPOCH_END};
 *     }
 *
 *     @Override
 *     public void execute(String event, Object data) {
 *         if (ON_STEP_END.equals(event)) {
 *             // Do something after each step
 *         }
 *     }
 * };
 *
 * // Register with trainer
 * trainer.registerHook(myHook);
 * }</pre>
 *
 * <h2>Hook Execution Order</h2>
 *
 * <p>
 * Hooks are executed in the order they are registered.
 * The trainer calls hooks in the following sequence:
 * </p>
 *
 * <ol>
 *   <li>{@link #ON_TRAIN_BEGIN} - Before training starts</li>
 *   <li>For each epoch:
 *     <ol>
 *       <li>{@link #ON_EPOCH_START} - Before epoch starts</li>
 *       <li>For each step:
 *         <ol>
 *           <li>{@link #ON_STEP_START} - Before step executes</li>
 *           <li>Step executes (trainOnBatch)</li>
 *           <li>{@link #ON_STEP_END} - After step completes</li>
 *         </ol>
 *       </li>
 *       <li>{@link #ON_EPOCH_END} - After epoch completes</li>
 *     </ol>
 *   </li>
 *   <li>{@link #ON_TRAIN_END} - After training completes</li>
 * </ol>
 *
 * @see BaseTrainer
 * @see EpochLoggerHook
 * @see CheckpointHook
 * @see EarlyStoppingHook
 */
public interface TrainerHook {

    // ========== Training Event Constants ==========

    /** Called once before training begins */
    String ON_TRAIN_BEGIN = "on_train_begin";

    /** Called once after training ends (or is interrupted) */
    String ON_TRAIN_END = "on_train_end";

    /** Called when an error occurs during training */
    String ON_TRAIN_ERROR = "on_train_error";

    /** Called at the start of each epoch */
    String ON_EPOCH_START = "on_epoch_start";

    /** Called at the end of each epoch */
    String ON_EPOCH_END = "on_epoch_end";

    /** Called before each training step */
    String ON_STEP_START = "on_step_start";

    /** Called after each training step */
    String ON_STEP_END = "on_step_end";

    /** Called before validation begins */
    String ON_VALIDATION_START = "on_validation_start";

    /** Called after validation completes */
    String ON_VALIDATION_END = "on_validation_end";

    /** Called when a checkpoint is saved */
    String ON_CHECKPOINT_SAVE = "on_checkpoint_save";

    /** Called when the best model is saved */
    String ON_BEST_MODEL_SAVE = "on_best_model_save";

    /** Called when early stopping is triggered */
    String ON_EARLY_STOP = "on_early_stop";

    /**
     * List of all training events.
     */
    List<String> TRAINING_EVENTS = Arrays.asList(
        ON_TRAIN_BEGIN,
        ON_TRAIN_END,
        ON_TRAIN_ERROR,
        ON_EPOCH_START,
        ON_EPOCH_END,
        ON_STEP_START,
        ON_STEP_END,
        ON_VALIDATION_START,
        ON_VALIDATION_END,
        ON_CHECKPOINT_SAVE,
        ON_BEST_MODEL_SAVE,
        ON_EARLY_STOP
    );

    // ========== Core Methods ==========

    /**
     * Get the list of events this hook should be notified of.
     *
     * <p>
     * The hook will only receive calls for events it subscribes to.
     * </p>
     *
     * @return Array of event names
     */
    String[] getEvents();

    /**
     * Execute the hook logic for the given event.
     *
     * <p>
     * This method is called by the trainer at the appropriate time.
     * The data parameter contains event-specific information:
     * </p>
     *
     * <ul>
     *   <li>{@link #ON_STEP_END}: {@code Map<String, Double>} of batch metrics</li>
     *   <li>{@link #ON_EPOCH_END}: {@code Map<String, Double>} of epoch metrics</li>
     *   <li>{@link #ON_VALIDATION_END}: {@code Map<String, Double>} of validation metrics</li>
     *   <li>{@link #ON_TRAIN_ERROR}: {@code Exception} that occurred</li>
     *   <li>Other events: {@code null}</li>
     * </ul>
     *
     * @param event The event name
     * @param data  Event-specific data (may be null)
     */
    void execute(String event, Object data);

    // ========== Lifecycle Methods ==========

    /**
     * Initialize the hook before training begins.
     *
     * <p>
     * This is called once when the hook is registered with a trainer.
     * Use this method to set up any resources needed by the hook.
     * </p>
     *
     * @param trainer The trainer this hook is attached to
     */
    default void initialize(BaseTrainer trainer) {
        // Default implementation does nothing
    }

    /**
     * Clean up hook resources after training ends.
     *
     * <p>
     * This is called once after training completes (or is interrupted).
     * Use this method to release any resources acquired in {@link #initialize}.
     * </p>
     *
     * @param trainer The trainer this hook was attached to
     */
    default void cleanup(BaseTrainer trainer) {
        // Default implementation does nothing
    }

    // ========== Setter for Trainer Reference ==========

    /**
     * Set the trainer this hook is attached to.
     *
     * <p>
     * This is called by the trainer when the hook is registered.
     * Subclasses can override to store a reference to the trainer.
     * </p>
     *
     * @param trainer The trainer instance
     */
    default void setTrainer(BaseTrainer trainer) {
        // Default implementation does nothing
    }

    // ========== Utility Methods ==========

    /**
     * Get the name of this hook for logging purposes.
     *
     * @return Hook name
     */
    default String getName() {
        return getClass().getSimpleName();
    }

    /**
     * Check if this hook is enabled.
     *
     * @return true if the hook should execute
     */
    default boolean isEnabled() {
        return true;
    }

    /**
     * Set whether this hook is enabled.
     *
     * @param enabled Whether the hook should execute
     */
    default void setEnabled(boolean enabled) {
        // Default implementation does nothing
        // Subclasses can override if they support enable/disable
    }

    /**
     * Get a short description of what this hook does.
     *
     * @return Hook description
     */
    default String getDescription() {
        return "No description available";
    }

    /**
     * Check if this hook subscribes to a specific event.
     *
     * @param event The event name
     * @return true if this hook subscribes to the event
     */
    default boolean subscribesTo(String event) {
        for (String e : getEvents()) {
            if (e.equals(event)) {
                return true;
            }
        }
        return false;
    }
}
