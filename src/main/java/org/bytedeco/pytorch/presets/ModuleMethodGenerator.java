/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.presets;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * Injects {@code state_dict()} and {@code load_state_dict()} native method
 * declarations into JavaCPP-generated classes after the package relocation step.
 *
 * <p>All three classes use the {@code @Name} instance native pattern:
 * <pre>
 * public native {@code @Name("torch::nn::module_state_dict")} StringTensorUMap state_dict();
 * </pre>
 * This generates JNI that calls the C++ free function directly via
 * {@code torch::nn::module_state_dict(*this)} without the broken
 * {@code ClassName::Namespace::method} path that {@code @Namespace} produces.
 *
 * <p>Currently handles:
 * <ul>
 *   <li>{@code nn/Module.java}</li>
 *   <li>{@code optim/Optimizer.java}</li>
 *   <li>{@code optim/schedulers/LRScheduler.java}</li>
 * </ul>
 *
 * <p>The C++ implementations live in {@code python_optim_java.h}
 * under {@code namespace torch::optim} (Optimizer/LRScheduler) and
 * {@code namespace torch::nn} (Module).
 *
 * @see NNOptionsFluentSetterGenerator
 */
public final class ModuleMethodGenerator {
    private ModuleMethodGenerator() { }

    public static void main(String[] args) throws IOException {
        Path base = args.length > 0
                ? Paths.get(args[0])
                : Paths.get("src/gen/java");

        injectInto(base.resolve("org/bytedeco/pytorch/nn/Module.java"),
                buildModuleInjection());

        injectInto(base.resolve("org/bytedeco/pytorch/optim/Optimizer.java"),
                buildOptimizerInjection());

        injectInto(base.resolve("org/bytedeco/pytorch/optim/schedulers/LRScheduler.java"),
                buildLRSchedulerInjection());
    }

    private static void injectInto(Path path, String injection) throws IOException {
        if (!Files.isRegularFile(path)) {
            System.out.println("ModuleMethodGenerator: " + path.getFileName()
                    + " not found, skipping.");
            return;
        }

        String text = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);

        // Idempotency: if the injection's first anchor line is already
        // present, do nothing. This lets us re-run the generator on a
        // src tree that was already populated by a previous run.
        String anchor = injection.substring(0, Math.min(injection.length(), 200));
        int newlineIdx = anchor.indexOf('\n');
        if (newlineIdx > 0) {
            anchor = anchor.substring(0, newlineIdx);
        }
        if (text.contains(anchor)) {
            System.out.println("ModuleMethodGenerator: " + path.getFileName()
                    + " already contains state_dict injections, skipping.");
            return;
        }
        int insertionPoint = text.lastIndexOf("\n}");
        if (insertionPoint < 0) {
            insertionPoint = text.lastIndexOf('}');
        }
        if (insertionPoint < 0) {
            throw new IOException("Could not locate class terminator in " + path);
        }

        // toString() 由 strip_module_forward.sh 统一注入（inject_tostring），
        // 这里只负责 state_dict / load_state_dict，避免重复定义 toString()。
        StringBuilder sb = new StringBuilder(text.length() + injection.length() + 16);
        sb.append(text, 0, insertionPoint);
        sb.append('\n');
        sb.append(injection);
        sb.append(text.substring(insertionPoint));

        String result = sb.toString();
        Files.write(path, result.getBytes(StandardCharsets.UTF_8));
        System.out.println("ModuleMethodGenerator: injected state_dict into "
                + path.getFileName());
    }

    private static String buildModuleInjection() {
        return
            "  /** Instance wrapper that forwards to the global free function declared in global.torch. */\n" +
            "  public @ByVal StringTensorUMap state_dict() { return org.bytedeco.pytorch.global.torch.module_state_dict(this); }\n" +
            "\n" +
            "  public void load_state_dict(@ByRef StringTensorUMap stateDict) { org.bytedeco.pytorch.global.torch.module_load_state_dict_from_map(this, stateDict, true); }\n" +
            "  public void load_state_dict(@ByRef StringTensorUMap stateDict, @Cast(\"bool\") boolean strict) { org.bytedeco.pytorch.global.torch.module_load_state_dict_from_map(this, stateDict, strict); }\n";
    }

    private static String buildOptimizerInjection() {
        return
            "  /** Instance wrapper that forwards to the global free function declared in global.torch. */\n" +
            "  public @ByVal ExtraFilesMap state_dict() { return org.bytedeco.pytorch.global.torch.optimizer_state_dict(this); }\n" +
            "\n" +
            "  public void load_state_dict(@ByRef ExtraFilesMap stateDict) { org.bytedeco.pytorch.global.torch.optimizer_load_state_dict(this, stateDict); }\n";
    }
    private static String buildLRSchedulerInjection() {
        return
            "  /** Instance wrapper that forwards to the global free functions declared in global.torch. */\n" +
            "  public @ByVal ExtraFilesMap state_dict() { return org.bytedeco.pytorch.global.torch.lrscheduler_state_dict(this); }\n" +
            "\n" +
            "  public void load_state_dict(ExtraFilesMap stateDict) { org.bytedeco.pytorch.global.torch.lrscheduler_load_state_dict(this, stateDict); }\n";
    }
}
