package org.bytedeco.pytorch.llm.transformers.examples;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.configuration.Config;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

/**
 * Config toolchain entry point for the 12 transformer examples.
 *
 * <p>Loads a HF {@code config.json} through the same flattening and dispatch
 * path used by {@code AutoModelForCausalLM} / {@code AutoModelForMultimodalLM},
 * printing the resolved config class and key dimensions.</p>
 *
 * <p>Usage: {@code ConfigToolchain <model-dir-or-config.json>}</p>
 */
public final class ConfigToolchain {
    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            System.out.println("Usage: ConfigToolchain <model-dir-or-config.json>");
            return;
        }
        Path p = Path.of(args[0]);
        String json = Files.isDirectory(p) ? Files.readString(p.resolve("config.json")) : Files.readString(p);
        Map<String, Object> m = PretrainedConfig.flattenVisionConfig(
                PretrainedConfig.flattenTextConfig(org.bytedeco.pytorch.utils.json.Json.decodeObject(json)));
        Config cfg = Config.fromMap(m);
        System.out.println("model_type=" + cfg.modelType()
                + " class=" + cfg.getClass_().getSimpleName()
                + " hidden_size=" + cfg.hiddenSize()
                + " layers=" + cfg.numHiddenLayers()
                + " heads=" + cfg.numAttentionHeads()
                + " head_dim=" + cfg.headDim()
                + " vocab=" + cfg.vocabSize());
    }
}
