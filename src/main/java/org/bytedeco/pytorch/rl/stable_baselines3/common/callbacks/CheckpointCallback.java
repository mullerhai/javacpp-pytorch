/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.io.File;

import org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Callback for saving a model every {@code save_freq} calls to {@code env.step()}.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:243-320}
 * （{@code class CheckpointCallback(BaseCallback)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>触发条件是 {@code n_calls % save_freq == 0}；</li>
 *   <li>checkpoint 文件名：{@code {name_prefix}_{checkpoint_type}{num_timesteps}_steps.{extension}}；</li>
 *   <li>model 用 {@code .zip}，replay buffer / vecnormalize 用 {@code .pkl}。</li>
 * </ul>
 *
 * <p>Java 侧扩展：{@link #getModel()} 可访问底层算法以便调用
 * {@code saveReplayBuffer} / {@code getVecNormalizeEnv}。</p>
 */
public class CheckpointCallback extends BaseCallback {

    /** Save checkpoints every {@code save_freq} call of the callback。 */
    protected final int saveFreq;

    /** Path to the folder where the model will be saved。 */
    protected final String savePath;

    /** Common prefix to the saved models。 */
    protected final String namePrefix;

    /** Save the model replay buffer。 */
    protected final boolean saveReplayBuffer;

    /** Save the {@code VecNormalize} statistics。 */
    protected final boolean saveVecnormalize;

    public CheckpointCallback(int saveFreq, String savePath) {
        this(saveFreq, savePath, "rl_model", false, false, 0);
    }

    /**
     * @param saveFreq          Save checkpoints every {@code save_freq} call of the callback
     * @param savePath          Path to the folder where the model will be saved
     * @param namePrefix        Common prefix to the saved models
     * @param saveReplayBuffer  Save the model replay buffer
     * @param saveVecnormalize  Save the {@code VecNormalize} statistics
     * @param verbose           Verbosity level: 0 for no output, 2 for indicating when saving model checkpoint
     */
    public CheckpointCallback(int saveFreq, String savePath, String namePrefix,
                              boolean saveReplayBuffer, boolean saveVecnormalize, int verbose) {
        super(verbose);
        this.saveFreq = saveFreq;
        this.savePath = savePath;
        this.namePrefix = namePrefix;
        this.saveReplayBuffer = saveReplayBuffer;
        this.saveVecnormalize = saveVecnormalize;
    }

    /** @return the checkpoint frequency */
    public int getSaveFreq() {
        return saveFreq;
    }

    /** @return the save path */
    public String getSavePath() {
        return savePath;
    }

    /** @return the name prefix */
    public String getNamePrefix() {
        return namePrefix;
    }

    @Override
    protected void initCallback() {
        // Create folder if needed
        if (savePath != null) {
            new File(savePath).mkdirs();
        }
    }

    /**
     * Helper to get checkpoint path for each type of checkpoint.
     *
     * @param checkpointType empty for the model, {@code "replay_buffer_"} or
     *                      {@code "vecnormalize_"} for the other checkpoints
     * @param extension      Checkpoint file extension (zip for model, pkl for others)
     * @return Path to the checkpoint
     */
    protected String checkpointPath(String checkpointType, String extension) {
        String type = checkpointType == null ? "" : checkpointType;
        String ext = extension == null ? "" : extension;
        return new File(savePath, namePrefix + "_" + type + numTimesteps + "_steps." + ext).getPath();
    }

    /**
     * @param checkpointType the checkpoint type
     * @return Path to the checkpoint
     */
    protected String checkpointPath(String checkpointType) {
        return checkpointPath(checkpointType, "");
    }

    @Override
    protected boolean onStepHook() {
        if (saveFreq > 0 && nCalls % saveFreq == 0) {
            String modelPath = checkpointPath("", "zip");
            model.save(modelPath);
            if (verbose >= 2) {
                System.out.println("Saving model checkpoint to " + modelPath);
            }

            if (saveReplayBuffer && model.getReplayBuffer() != null) {
                // If model has a replay buffer, save it too
                String replayBufferPath = checkpointPath("replay_buffer_", "pkl");
                model.saveReplayBuffer(replayBufferPath);
                if (verbose > 1) {
                    System.out.println("Saving model replay buffer checkpoint to " + replayBufferPath);
                }
            }

            if (saveVecnormalize) {
                VecEnv venv = model.getVecNormalizeEnv();
                if (venv != null) {
                    // Save the VecNormalize statistics
                    String vecNormalizePath = checkpointPath("vecnormalize_", "pkl");
                    model.saveVecNormalize(vecNormalizePath);
                    if (verbose >= 2) {
                        System.out.println("Saving model VecNormalize to " + vecNormalizePath);
                    }
                }
            }
        }
        return true;
    }
}
