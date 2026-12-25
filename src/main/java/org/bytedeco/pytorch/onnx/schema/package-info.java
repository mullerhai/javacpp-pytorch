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

/**
 * Java 侧的 ONNX 算子 schema 映射层。
 *
 * <p>本包是「ONNX 导入 / 导出 / 加载 / 推理」四条通路共用的算子 schema
 * 来源，全部数据直接绑定 JavaCPP 的 ONNX 绑定：</p>
 * <ul>
 *   <li>{@code org.bytedeco:onnx} —— 官方 ONNX C++ 编译出来的
 *       {@code OpSchemaRegistry}（全量算子 schema，含历史版本）；</li>
 *   <li>{@code org.bytedeco:onnxruntime} —— ONNX Runtime 的 C++ API
 *       （{@code Ort::OpSchema}、{@code Ort::KernelRegistry}），
 *       用于 contrib 域算子的补充查询。</li>
 * </ul>
 *
 * <p>主要类：</p>
 * <ul>
 *   <li>{@link org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry} ——
 *       官方 schema 的 Java 快照注册表（按域 / 算子 / opset 查询）；</li>
 *   <li>{@link org.bytedeco.pytorch.onnx.schema.ONNXOpSchema} ——
 *       单个算子的 schema 快照；</li>
 *   <li>{@link org.bytedeco.pytorch.onnx.schema.ONNXAtenOpMap} ——
 *       ONNX → ATen 的映射表（{@code onnx_op_map.h} 的 Java 镜像，
 *       可与 C++ 表自动比对）；</li>
 *   <li>{@link org.bytedeco.pytorch.onnx.schema.ONNXSchemaValidator} ——
 *       用官方 schema 校验 ONNX 模型；</li>
 *   <li>{@link org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper} ——
 *       导入 / 导出 / 加载 / 推理四条通路的统一门面。</li>
 * </ul>
 *
 * <p><b>C++ 侧一律保留</b>：{@code onnx_aten_converter.h}、
 * {@code onnx_export_impl.h}、{@code onnx_import_impl.h}、
 * {@code onnx_op_map.h}、{@code onnx_schema_fallback.h}、
 * {@code onnx_schema_generated.h} 都继续负责实际的图构造。</p>
 */
package org.bytedeco.pytorch.onnx.schema;
