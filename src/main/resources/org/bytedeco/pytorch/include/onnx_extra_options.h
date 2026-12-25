/*
 * ONNX 导出的通用扩展选项（extra options）。
 *
 * 单独成文件，避免 JavaCPP 解析层看到大量 C++ 模板。
 *
 * 设计要点
 * --------
 * Java 侧的 ExportOptions 会不断新增字段（external data、动态序列长度、
 * 量化参数……），每加一个就要改 native 函数签名 + 重新生成 JNI glue，
 * 成本高且容易破坏 ABI 兼容性。
 *
 * 所以这里用**一个字符串通道**承载所有扩展选项：
 *
 *     key=value;key2=value2;...
 *
 * Java 侧用 ExportOptions.encodeExtraOptions() 编码，C++ 侧用
 * parse_extra_options() 解析。格式保持简单、可读、可打印，便于调试。
 *
 * 值的编码规则：
 *   * 简单值（数字 / 布尔 / 短字符串）直接写；
 *   * 需要分号或等号的值用 URL 风格百分号转义（%3B / %3D）。
 */
#pragma once

#include <cstdint>
#include <map>
#include <sstream>
#include <string>

namespace torch::onnx {

// 百分号转义：把 ; = % 以及非 ASCII 字符编码掉。
inline std::string extra_encode_value(const std::string& raw) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                    c == '.' || c == '/' || c == '~';
        if (safe) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[(c >> 4) & 0xF]);
            out.push_back(hex[c & 0xF]);
        }
    }
    return out;
}

inline std::string extra_decode_value(const std::string& enc) {
    std::string out;
    out.reserve(enc.size());
    for (size_t i = 0; i < enc.size(); ++i) {
        if (enc[i] == '%' && i + 2 < enc.size()) {
            auto hexval = [](char h) -> int {
                if (h >= '0' && h <= '9') return h - '0';
                if (h >= 'A' && h <= 'F') return h - 'A' + 10;
                if (h >= 'a' && h <= 'f') return h - 'a' + 10;
                return -1;
            };
            int hi = hexval(enc[i + 1]);
            int lo = hexval(enc[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(enc[i]);
    }
    return out;
}

// 解析 "key=value;key2=value2" 形式的扩展选项。
inline std::map<std::string, std::string> parse_extra_options(const std::string& text) {
    std::map<std::string, std::string> out;
    if (text.empty()) return out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ';')) {
        if (item.empty()) continue;
        size_t eq = item.find('=');
        if (eq == std::string::npos) continue;
        std::string key = item.substr(0, eq);
        std::string val = item.substr(eq + 1);
        if (key.empty()) continue;
        out[key] = extra_decode_value(val);
    }
    return out;
}

// 取整数选项；不存在或格式不对时返回默认值。
inline int64_t extra_get_int(const std::map<std::string, std::string>& opts,
                              const std::string& key, int64_t def) {
    auto it = opts.find(key);
    if (it == opts.end()) return def;
    try {
        return std::stoll(it->second);
    } catch (...) {
        return def;
    }
}

// 取布尔选项（"1"/"true"/"yes" 为真）。
inline bool extra_get_bool(const std::map<std::string, std::string>& opts,
                           const std::string& key, bool def) {
    auto it = opts.find(key);
    if (it == opts.end()) return def;
    const std::string& v = it->second;
    return v == "1" || v == "true" || v == "yes" || v == "True";
}

// 取字符串选项。
inline std::string extra_get_str(const std::map<std::string, std::string>& opts,
                                 const std::string& key, const std::string& def = "") {
    auto it = opts.find(key);
    return it == opts.end() ? def : it->second;
}

}  // namespace torch::onnx
