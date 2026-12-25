/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.llm.llamafactory.data.template;

import java.util.Collections;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Registry of named chat templates (alpaca / sharegpt / llama3 / qwen / chatml / glm4 / …).
 *
 * <p>Mirrors LLaMA-Factory {@code data/template.py} registrations. Hosts may
 * {@link #register(String, Template)} extra templates at runtime.
 */
public final class TemplateRegistry {

    private static final Map<String, Template> REGISTRY = new ConcurrentHashMap<>();

    static {
        // ---- Upstream v0.9.5 full 121-template registry ----
        register("alpaca", Template.builder("alpaca")
                .system("", "")
                .user("### Instruction:\n", "\n\n### Response:\n")
                .assistant("", "\n\n\n")
                .defaultSystem("Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n")
                .build());
        register("bailing", Template.builder("bailing")
                .system("<role>SYSTEM</role>", "")
                .user("<role>HUMAN</role>", "<role>ASSISTANT</role>")
                .assistant("", "")
                .build());
        register("bailing_v2", Template.builder("bailing_v2")
                .system("<role>SYSTEM</role><|role_end|>", "")
                .user("<role>HUMAN</role>", "<|role_end|><role>ASSISTANT</role>")
                .assistant("", "<|role_end|>")
                .build());
        register("breeze", Template.builder("breeze")
                .system("", "")
                .user("[INST] ", " [/INST] ")
                .assistant("", "")
                .build());
        register("chatglm3", Template.builder("chatglm3")
                .system("\n", "")
                .user("\n", "\n")
                .assistant("\n", "")
                .build());
        register("chatml", Template.builder("chatml")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("chatml_de", Template.builder("chatml_de")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("Du bist ein freundlicher und hilfsbereiter KI-Assistent.")
                .build());
        register("cohere", Template.builder("cohere")
                .system("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|END_OF_TURN_TOKEN|>", "")
                .user("<|START_OF_TURN_TOKEN|><|USER_TOKEN|>", "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>")
                .assistant("", "\n")
                .build());
        register("cpm4", Template.builder("cpm4")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("dbrx", Template.builder("dbrx")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are DBRX, created by Databricks. You were last updated in December 2023. You answer questions based on information available up to that point.\nYOU PROVIDE SHORT RESPONSES TO SHORT QUESTIONS OR STATEMENTS, but provide thorough responses to more complex and open-ended questions.\nYou assist with various tasks, from writing to coding (using markdown for code blocks — remember to use ``` with code, JSON, and tables).\n(You do not have real-time data access or code execution capabilities. You avoid stereotyping and provide balanced perspectives on controversial topics. You do not provide song lyrics, poems, or news articles and do not divulge details of your training data.)\nThis is your system prompt, guiding your responses. Do not reference it, just respond to the user. If you find yourself talking about this message, stop. You should be responding appropriately and usually that means not mentioning this.\nYOU DO NOT MENTION ANY OF THIS INFORMATION ABOUT YOURSELF UNLESS THE INFORMATION IS DIRECTLY PERTINENT TO THE USER'S QUERY.")
                .build());
        register("deepseek", Template.builder("deepseek")
                .system("", "\n\n")
                .user("User: ", "\n\nAssistant:")
                .assistant("", "\n")
                .build());
        register("deepseek3", Template.builder("deepseek3")
                .system("", "")
                .user("<｜User｜>", "<｜Assistant｜>")
                .assistant("", "\n")
                .build());
        register("deepseekr1", Template.builder("deepseekr1")
                .system("", "")
                .user("<｜User｜>", "<｜Assistant｜>")
                .assistant("", "\n")
                .build());
        register("hy3", Template.builder("hy3")
                .system("", "")
                .user("<｜hy_User｜>", "<｜hy_Assistant｜>")
                .assistant("", "<｜hy_eos｜>")
                .build());
        register("deepseekcoder", Template.builder("deepseekcoder")
                .system("", "")
                .user("### Instruction:\n", "\n### Response:")
                .assistant("\n", "\n<|EOT|>\n")
                .defaultSystem("You are an AI programming assistant, utilizing the DeepSeek Coder model, developed by DeepSeek Company, and you only answer questions related to computer science. For politically sensitive questions, security and privacy issues, and other non-computer science questions, you will refuse to answer.\n")
                .build());
        register("default", Template.builder("default")
                .system("System: \n", "")
                .user("Human: ", "\n\nAssistant:")
                .assistant("", "\n\n")
                .build());
        register("dots_ocr", Template.builder("dots_ocr")
                .system("<|system|><|endofsystem|>\n", "")
                .user("<|user|>", "<|endofuser|><|assistant|>")
                .assistant("", "<|endofassistant|>")
                .build());
        register("empty", Template.builder("empty")
                .system("", "")
                .user("", "")
                .assistant("", "")
                .build());
        register("ernie", Template.builder("ernie")
                .system("<|im_start|>system\n<|im_end|>\n\n", "")
                .user("<|im_start|>user\n", "<|im_end|>\n\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n\n")
                .defaultSystem("<global_setting>\nthink_mode=True\n</global_setting>")
                .build());
        register("ernie_nothink", Template.builder("ernie_nothink")
                .system("", "\n")
                .user("User: ", "\nAssistant: ")
                .assistant("", "<|end_of_sentence|>")
                .build());
        register("ernie_vl", Template.builder("ernie_vl")
                .system("", "\n")
                .user("User: ", "")
                .assistant("\nAssistant: ", "<|end_of_sentence|>")
                .build());
        register("exaone", Template.builder("exaone")
                .system("[|system|][|endofturn|]\n", "")
                .user("[|user|]", "\n[|assistant|]")
                .assistant("", "\n\n")
                .build());
        register("falcon", Template.builder("falcon")
                .system("", "")
                .user("User: ", "\nFalcon:")
                .assistant("", "\n")
                .build());
        register("falcon_h1", Template.builder("falcon_h1")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("fewshot", Template.builder("fewshot")
                .system("", "")
                .user("", "")
                .assistant("", "\n\n")
                .build());
        register("gemma", Template.builder("gemma")
                .system("", "\n\n")
                .user("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n")
                .assistant("", "<end_of_turn>\n")
                .build());
        register("gemma2", Template.builder("gemma2")
                .system("", "\n\n")
                .user("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n")
                .assistant("", "<end_of_turn>\n")
                .build());
        register("gemma3", Template.builder("gemma3")
                .system("", "\n\n")
                .user("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n")
                .assistant("", "<end_of_turn>\n")
                .build());
        register("gemma3n", Template.builder("gemma3n")
                .system("", "\n\n")
                .user("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n")
                .assistant("", "<end_of_turn>\n")
                .build());
        register("gemma4", Template.builder("gemma4")
                .system("<|turn>system\n<|think|><turn|>\n", "")
                .user("<|turn>user\n", "<turn|>\n<|turn>model\n")
                .assistant("", "<turn|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("gemma4n", Template.builder("gemma4n")
                .system("<|turn>system\n<|think|><turn|>\n", "")
                .user("<|turn>user\n", "<turn|>\n<|turn>model\n")
                .assistant("", "<turn|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("glm4", Template.builder("glm4")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("glm4_moe", Template.builder("glm4_moe")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("glm4v", Template.builder("glm4v")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("glm4_5v", Template.builder("glm4_5v")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("glm_ocr", Template.builder("glm_ocr")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("glm4_7", Template.builder("glm4_7")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("glmz1", Template.builder("glmz1")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .build());
        register("gpt_oss", Template.builder("gpt_oss")
                .system("<|start|>system<|message|><|end|>", "")
                .user("<|start|>user<|message|>", "<|end|><|start|>assistant")
                .assistant("", "")
                .defaultSystem("You are ChatGPT, a large language model trained by OpenAI.")
                .build());
        register("granite3", Template.builder("granite3")
                .system("<|start_of_role|>system<|end_of_role|><|end_of_text|>\n", "")
                .user("<|start_of_role|>user<|end_of_role|>", "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
                .assistant("", "<|end_of_text|>\n")
                .build());
        register("granite3_vision", Template.builder("granite3_vision")
                .system("<|system|>\n\n", "")
                .user("<|user|>\n", "\n<|assistant|>\n")
                .assistant("", "\n")
                .defaultSystem("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.")
                .build());
        register("granite4", Template.builder("granite4")
                .system("<|start_of_role|>system<|end_of_role|><|end_of_text|>\n", "")
                .user("<|start_of_role|>user<|end_of_role|>", "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
                .assistant("", "<|end_of_text|>\n")
                .defaultSystem("You are Granite, developed by IBM. You are a helpful AI assistant.")
                .build());
        register("index", Template.builder("index")
                .system("<unk>", "")
                .user("reserved_0", "reserved_1")
                .assistant("", "")
                .build());
        register("hunyuan", Template.builder("hunyuan")
                .system("", "<|extra_4|>")
                .user("", "<|extra_0|>")
                .assistant("", "<|eos|>")
                .build());
        register("hunyuan_small", Template.builder("hunyuan_small")
                .system("", "<｜hy_place▁holder▁no▁3｜>")
                .user("<｜hy_User｜>", "<｜hy_place▁holder▁no▁8｜>")
                .assistant("", "<｜hy_place▁holder▁no▁2｜>")
                .build());
        register("intern2", Template.builder("intern2")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are an AI assistant whose name is InternLM (书生·浦语).\n- InternLM (书生·浦语) is a conversational language model that is developed by Shanghai AI Laboratory (上海人工智能实验室). It is designed to be helpful, honest, and harmless.\n- InternLM (书生·浦语) can understand and communicate fluently in the language chosen by the user such as English and 中文.")
                .build());
        register("intern_vl", Template.builder("intern_vl")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。")
                .build());
        register("intern_s1", Template.builder("intern_s1")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("keye_vl", Template.builder("keye_vl")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("kimi_vl", Template.builder("kimi_vl")
                .system("<|im_system|>system<|im_middle|><|im_end|>", "")
                .user("<|im_user|>user<|im_middle|>", "<|im_end|><|im_assistant|>assistant<|im_middle|>")
                .assistant("", "<|im_end|>")
                .defaultSystem("You are a helpful assistant")
                .build());
        register("lfm2", Template.builder("lfm2")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful AI assistant.")
                .build());
        register("lfm2_vl", Template.builder("lfm2_vl")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful multimodal assistant by Liquid AI.")
                .build());
        register("llama2", Template.builder("llama2")
                .system("<<SYS>>\n\n<</SYS>>\n\n", "")
                .user("[INST] ", " [/INST]")
                .assistant("", "\n")
                .build());
        register("llama2_zh", Template.builder("llama2_zh")
                .system("<<SYS>>\n\n<</SYS>>\n\n", "")
                .user("[INST] ", " [/INST]")
                .assistant("", "\n")
                .defaultSystem("You are a helpful assistant. 你是一个乐于助人的助手。")
                .build());
        register("llama3", Template.builder("llama3")
                .system("<|start_header_id|>system<|end_header_id|>\n\n<|eot_id|>", "")
                .user("<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
                .assistant("", "<|eot_id|>")
                .build());
        register("llama4", Template.builder("llama4")
                .system("<|header_start|>system<|header_end|>\n\n<|eot|>", "")
                .user("<|header_start|>user<|header_end|>\n\n", "<|eot|><|header_start|>assistant<|header_end|>\n\n")
                .assistant("", "<|eot|>")
                .build());
        register("mllama", Template.builder("mllama")
                .system("<|start_header_id|>system<|end_header_id|>\n\n<|eot_id|>", "")
                .user("<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
                .assistant("", "<|eot_id|>")
                .build());
        register("moonlight", Template.builder("moonlight")
                .system("<|im_system|>system<|im_middle|><|im_end|>", "")
                .user("<|im_user|>user<|im_middle|>", "<|im_end|><|im_assistant|>assistant<|im_middle|>")
                .assistant("", "<|im_end|>")
                .defaultSystem("You are a helpful assistant provided by Moonshot-AI.")
                .build());
        register("llava", Template.builder("llava")
                .system("", "")
                .user("USER: ", " ASSISTANT:")
                .assistant("", "\n")
                .defaultSystem("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.")
                .build());
        register("llava_next", Template.builder("llava_next")
                .system("", "")
                .user("USER: ", " ASSISTANT:")
                .assistant("", "\n")
                .defaultSystem("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.")
                .build());
        register("llava_next_llama3", Template.builder("llava_next_llama3")
                .system("<|start_header_id|>system<|end_header_id|>\n\n<|eot_id|>", "")
                .user("<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
                .assistant("", "<|eot_id|>")
                .build());
        register("llava_next_mistral", Template.builder("llava_next_mistral")
                .system("", "\n\n")
                .user("[INST] ", "[/INST]")
                .assistant(" ", "\n")
                .build());
        register("llava_next_qwen", Template.builder("llava_next_qwen")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("llava_next_yi", Template.builder("llava_next_yi")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("llava_next_video", Template.builder("llava_next_video")
                .system("", "")
                .user("USER: ", " ASSISTANT:")
                .assistant("", "\n")
                .defaultSystem("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.")
                .build());
        register("llava_next_video_mistral", Template.builder("llava_next_video_mistral")
                .system("", "\n\n")
                .user("[INST] ", "[/INST]")
                .assistant(" ", "\n")
                .build());
        register("llava_next_video_yi", Template.builder("llava_next_video_yi")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("mimo", Template.builder("mimo")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("mimo_v2", Template.builder("mimo_v2")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are MiMo, a helpful AI assistant engineered by Xiaomi.")
                .build());
        register("mimo_vl", Template.builder("mimo_vl")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are MiMo, an AI assistant developed by Xiaomi.")
                .build());
        register("minicpm_v", Template.builder("minicpm_v")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("minicpm_v_4_6", Template.builder("minicpm_v_4_6")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("minicpm_o", Template.builder("minicpm_o")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant. You can accept audio and text input and output voice and text.")
                .build());
        register("minimax1", Template.builder("minimax1")
                .system("<beginning_of_sentence>system ai_setting=assistant\n<end_of_sentence>\n", "")
                .user("<beginning_of_sentence>user name=user\n", "<end_of_sentence>\n<beginning_of_sentence>ai name=assistant\n")
                .assistant("", "<end_of_sentence>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("minimax2", Template.builder("minimax2")
                .system("]~!b[]~b]system\n[e~[\n", "")
                .user("]~b]user\n", "[e~[\n]~b]ai\n")
                .assistant("", "[e~[\n")
                .defaultSystem("You are a helpful assistant. Your name is MiniMax-M2.1 and is built by MiniMax.")
                .build());
        register("ministral", Template.builder("ministral")
                .system("", "\n\n")
                .user("[INST]", "[/INST]")
                .assistant("", "\n")
                .build());
        register("mistral", Template.builder("mistral")
                .system("", "\n\n")
                .user("[INST] ", "[/INST]")
                .assistant(" ", "\n")
                .build());
        register("mistral_small", Template.builder("mistral_small")
                .system("[SYSTEM_PROMPT][/SYSTEM_PROMPT]", "")
                .user("[INST]", "[/INST]")
                .assistant("", "\n")
                .build());
        register("ministral3", Template.builder("ministral3")
                .system("", "\n\n")
                .user("[INST]", "[/INST]")
                .assistant("", "\n")
                .build());
        register("olmo", Template.builder("olmo")
                .system("", "")
                .user("<|user|>\n", "<|assistant|>\n")
                .assistant("", "\n")
                .build());
        register("openchat", Template.builder("openchat")
                .system("", "")
                .user("GPT4 Correct User: ", "\nGPT4 Correct Assistant:")
                .assistant("", "\n")
                .build());
        register("openchat-3.6", Template.builder("openchat-3.6")
                .system("", "")
                .user("<|start_header_id|>GPT4 Correct User<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>GPT4 Correct Assistant<|end_header_id|>\n\n")
                .assistant("", "\n")
                .build());
        register("opencoder", Template.builder("opencoder")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are OpenCoder, created by OpenCoder Team.")
                .build());
        register("paligemma", Template.builder("paligemma")
                .system("", "")
                .user("", "\n")
                .assistant("", "\n")
                .build());
        register("paligemma_chat", Template.builder("paligemma_chat")
                .system("", "")
                .user("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n")
                .assistant("", "<end_of_turn>\n")
                .build());
        register("phi", Template.builder("phi")
                .system("<|system|>\n<|end|>\n", "")
                .user("<|user|>\n", "<|end|>\n<|assistant|>\n")
                .assistant("", "<|end|>\n")
                .build());
        register("phi_small", Template.builder("phi_small")
                .system("<|system|>\n<|end|>\n", "")
                .user("<|user|>\n", "<|end|>\n<|assistant|>\n")
                .assistant("", "<|end|>\n")
                .build());
        register("phi4", Template.builder("phi4")
                .system("<|im_start|>system<|im_sep|><|im_end|>", "")
                .user("<|im_start|>user<|im_sep|>", "<|im_end|><|im_start|>assistant<|im_sep|>")
                .assistant("", "<|im_end|>")
                .build());
        register("phi4_mini", Template.builder("phi4_mini")
                .system("<|system|><|end|>", "")
                .user("<|user|>", "<|end|><|assistant|>")
                .assistant("", "<|end|>")
                .build());
        register("pixtral", Template.builder("pixtral")
                .system("", "\n\n")
                .user("[INST]", "[/INST]")
                .assistant("", "\n")
                .build());
        register("qwen", Template.builder("qwen")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
                .build());
        register("qwen3", Template.builder("qwen3")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen3_nothink", Template.builder("qwen3_nothink")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen2_audio", Template.builder("qwen2_audio")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("qwen2_omni", Template.builder("qwen2_omni")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("qwen3_omni", Template.builder("qwen3_omni")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen3_omni_nothink", Template.builder("qwen3_omni_nothink")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen2_vl", Template.builder("qwen2_vl")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("qwen3_vl", Template.builder("qwen3_vl")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen3_vl_nothink", Template.builder("qwen3_vl_nothink")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen3_5", Template.builder("qwen3_5")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen3_5_nothink", Template.builder("qwen3_5_nothink")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("qwen3_6", Template.builder("qwen3_6")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("sailor", Template.builder("sailor")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>question\n", "<|im_end|>\n<|im_start|>answer\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are an AI assistant named Sailor created by Sea AI Lab. Your answer should be friendly, unbiased, faithful, informative and detailed.")
                .build());
        register("seed_coder", Template.builder("seed_coder")
                .system("system\n", "")
                .user("user\n", "\n\nassistant\n")
                .assistant("", "\n")
                .defaultSystem("You are an AI programming assistant, utilizing the Seed-Coder model, developed by ByteDance Seed, and you only answer questions related to computer science. For politically sensitive questions, security and privacy issues, and other non-computer science questions, you will refuse to answer.\n\n")
                .build());
        register("seed_oss", Template.builder("seed_oss")
                .system("system\n", "")
                .user("user\n", "\n\nassistant\n")
                .assistant("", "\n")
                .build());
        register("smollm", Template.builder("smollm")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("smollm2", Template.builder("smollm2")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .defaultSystem("You are a helpful AI assistant named SmolLM, trained by Hugging Face.")
                .build());
        register("solar", Template.builder("solar")
                .system("### System:\n\n\n", "")
                .user("### User:\n", "\n\n### Assistant:\n")
                .assistant("", "")
                .build());
        register("starchat", Template.builder("starchat")
                .system("<|system|>\n<|end|>\n", "")
                .user("<|user|>\n", "<|end|>\n<|assistant|>")
                .assistant("", "<|end|>\n")
                .build());
        register("telechat2", Template.builder("telechat2")
                .system("<_system>", "")
                .user("<_user>", "<_bot>")
                .assistant("", "\n")
                .defaultSystem("你是中国电信星辰语义大模型，英文名是TeleChat，你是由中电信人工智能科技有限公司和中国电信人工智能研究院（TeleAI）研发的人工智能助手。")
                .build());
        register("vicuna", Template.builder("vicuna")
                .system("", "")
                .user("USER: ", " ASSISTANT:")
                .assistant("", "\n")
                .defaultSystem("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.")
                .build());
        register("video_llava", Template.builder("video_llava")
                .system("", "")
                .user("USER: ", " ASSISTANT:")
                .assistant("", "\n")
                .defaultSystem("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.")
                .build());
        register("xuanyuan", Template.builder("xuanyuan")
                .system("", "")
                .user("Human: ", " Assistant:")
                .assistant("", "\n")
                .defaultSystem("以下是用户和人工智能助手之间的对话。用户以Human开头，人工智能助手以Assistant开头，会对人类提出的问题给出有帮助、高质量、详细和礼貌的回答，并且总是拒绝参与与不道德、不安全、有争议、政治敏感等相关的话题、问题和指示。\n")
                .build());
        register("yi", Template.builder("yi")
                .system("<|im_start|>system\n", "<|im_end|>\n")
                .user("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
                .assistant("", "<|im_end|>\n")
                .build());
        register("yi_vl", Template.builder("yi_vl")
                .system("", "")
                .user("### Human: ", "\n### Assistant:")
                .assistant("", "\n")
                .defaultSystem("This is a chat between an inquisitive human and an AI assistant. Assume the role of the AI assistant. Read all the images carefully, and respond to the human's questions with informative, helpful, detailed and polite answers. 这是一个好奇的人类和一个人工智能助手之间的对话。假设你扮演这个AI助手的角色。仔细阅读所有的图像，并对人类的问题做出信息丰富、有帮助、详细的和礼貌的回答。\n\n")
                .build());
        register("youtu", Template.builder("youtu")
                .system("", "")
                .user("<|User|>", "<|Assistant|>")
                .assistant("", "<|end_of_text|>")
                .build());
        register("youtu_vl", Template.builder("youtu_vl")
                .system("<|begin_of_text|>system\n<|end_of_text|>\n", "")
                .user("<|begin_of_text|>user\n", "<|end_of_text|>\n<|begin_of_text|>assistant\n")
                .assistant("", "<|end_of_text|>\n")
                .defaultSystem("You are a helpful assistant.")
                .build());
        register("yuan", Template.builder("yuan")
                .system("", "")
                .user("", "\n")
                .assistant("", "<eod>\n")
                .build());
        register("zephyr", Template.builder("zephyr")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "\n<|assistant|>\n")
                .assistant("", "\n")
                .defaultSystem("You are Zephyr, a helpful assistant.")
                .build());
        register("aeva", Template.builder("aeva")
                .system("<|system|>\n", "")
                .user("<|user|>\n", "<|assistant|>")
                .assistant("\n", "")
                .defaultSystem("You are an AI assistant named Aeva created by Zongzhi Lou. Your answer should be friendly, unbiased, faithful, informative and detailed.")
                .build());
    }

    private TemplateRegistry() {}

    public static void register(String name, Template template) {
        if (name == null || template == null) {
            throw new IllegalArgumentException("name/template required");
        }
        REGISTRY.put(name.toLowerCase(Locale.ROOT), template);
    }

    public static Template get(String name) {
        if (name == null || name.isBlank()) {
            return REGISTRY.get("default");
        }
        Template t = REGISTRY.get(name.toLowerCase(Locale.ROOT).trim());
        if (t == null) {
            throw new IllegalArgumentException(
                    "Unknown template '" + name + "'; known=" + REGISTRY.keySet());
        }
        return t;
    }

    /** Resolve with fallback to default (never throws). */
    public static Template getOrDefault(String name) {
        try {
            return get(name);
        } catch (IllegalArgumentException e) {
            return REGISTRY.get("default");
        }
    }

    public static Set<String> names() {
        return Collections.unmodifiableSet(REGISTRY.keySet());
    }

    public static boolean contains(String name) {
        return name != null && REGISTRY.containsKey(name.toLowerCase(Locale.ROOT).trim());
    }
}
