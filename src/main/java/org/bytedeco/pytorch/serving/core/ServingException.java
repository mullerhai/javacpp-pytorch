/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.serving.core;

/**
 * 模型服务层的受检异常。
 *
 * <p>与 {@link RuntimeException} 的区别：它明确区分「可重试」（如后端暂时不可用）
 * 与「不可重试」（如模型格式错误、输入校验失败）。</p>
 */
public class ServingException extends RuntimeException {

    /** 是否可以重试。 */
    private final boolean retryable;

    public ServingException(String message) {
        this(message, null, false);
    }

    public ServingException(String message, Throwable cause) {
        this(message, cause, false);
    }

    public ServingException(String message, Throwable cause, boolean retryable) {
        super(message, cause);
        this.retryable = retryable;
    }

    /** 该错误是否值得重试。 */
    public boolean isRetryable() {
        return retryable;
    }

    /** 创建一个「可重试」的服务异常。 */
    public static ServingException retryable(String message, Throwable cause) {
        return new ServingException(message, cause, true);
    }

    /** 创建一个「可重试」的服务异常。 */
    public static ServingException retryable(String message) {
        return new ServingException(message, null, true);
    }
}
