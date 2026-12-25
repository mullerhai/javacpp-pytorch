/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.onnx.schema;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * 标记一个 Java 方法为某个 ONNX 算子的处理器。
 *
 * <p>被标注的方法必须符合固定签名：</p>
 * <pre>{@code
 * @OnnxOperator(op = "GRU", domain = "ai.onnx", since = 7)
 * public Tensor gru(Tensor[] inputs, Map<String, Object> attrs) { ... }
 * }</pre>
 *
 * <p>注册时（{@link ONNXOperatorRegistry#register(Object)}）会自动用
 * 官方 ONNX schema 校验：算子是否存在、since 版本是否与官方形态一致。
 * 校验不过会被拒绝并打印原因。</p>
 *
 * @see ONNXOperatorRegistry
 */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface OnnxOperator {

    /** 算子名（如 "GRU"）。 */
    String op();

    /** 算子域；默认 {@code ai.onnx}。 */
    String domain() default "ai.onnx";

    /** 该实现引入的 opset 版本；默认 1。 */
    int since() default 1;

    /** 是否要求官方 schema 存在（默认 true）。 */
    boolean requireSchema() default true;
}
