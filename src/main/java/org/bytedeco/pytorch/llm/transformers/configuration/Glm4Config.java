/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or as published in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.configuration;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;


/** HF {@code Glm4Config} (model_type {@code glm4}). */
public final class Glm4Config extends Config {
    public static final String MODEL_TYPE = "glm4";
    public Glm4Config(PretrainedConfig base) { super(base); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public boolean useCache() { return boolKey("use_cache", true); }
    private double doubleKey(String k, double fb) { Object v = base().extra().get(k); return v instanceof Number n ? n.doubleValue() : fb; }
    private boolean boolKey(String k, boolean fb) { Object v = base().extra().get(k); return v instanceof Boolean b ? b : fb; }
    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return Glm4Config.class; }
}
