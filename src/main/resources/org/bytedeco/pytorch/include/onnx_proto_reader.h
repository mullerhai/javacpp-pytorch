/*
 * 极简 protobuf wire-format 读取器（纯 C++，不依赖 protobuf 运行时）。
 *
 * 用途：读取 ONNX 的 ModelProto（protobuf 二进制），
 * 因为 libtorch 的 ONNX 导入器只在 libtorch_python（需要 Python）里提供，
 * 我们要在「纯 C++ / 纯 Java」路径下加载 ONNX，只能自己解析 protobuf。
 *
 * protobuf wire format:
 *   tag      = (field_number << 3) | wire_type
 *   wire_type: 0 = varint, 1 = 64bit, 2 = length-delimited, 5 = 32bit
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace torch {
namespace onnxpb {

// 读取异常。
class ProtoError : public std::runtime_error {
public:
    explicit ProtoError(const std::string& msg)
        : std::runtime_error("ONNX protobuf 解析失败: " + msg) {}
};

// 单个字段的原始内容。
struct Field {
    uint32_t number = 0;
    uint32_t wire_type = 0;
    uint64_t varint = 0;          // wire_type == 0
    uint32_t fixed32 = 0;         // wire_type == 5
    uint64_t fixed64 = 0;         // wire_type == 1
    const char* data = nullptr;   // wire_type == 2
    size_t size = 0;              // wire_type == 2
};

/**
 * protobuf 字节流读取器。
 *
 * 用法：
 *   ProtoReader r(bytes.data(), bytes.size());
 *   while (r.next(field)) {
 *     if (field.number == 1 && field.wire_type == 2) {
 *         std::string s(field.data, field.size);
 *     }
 *   }
 */
class ProtoReader {
public:
    ProtoReader(const char* data, size_t size)
        : ptr_(data), end_(data + size), begin_(data) {}

    // 读取下一个字段；返回 false 表示已到末尾。
    bool next(Field* out) {
        if (ptr_ >= end_) return false;
        uint64_t tag = read_varint();
        out->number = static_cast<uint32_t>(tag >> 3);
        out->wire_type = static_cast<uint32_t>(tag & 0x7);
        out->varint = 0;
        out->fixed32 = 0;
        out->fixed64 = 0;
        out->data = nullptr;
        out->size = 0;
        switch (out->wire_type) {
            case 0:
                out->varint = read_varint();
                break;
            case 1:
                if (end_ - ptr_ < 8) throw ProtoError("截断的 64 位字段");
                std::memcpy(&out->fixed64, ptr_, 8);
                ptr_ += 8;
                break;
            case 2: {
                uint64_t len = read_varint();
                if (static_cast<uint64_t>(end_ - ptr_) < len) {
                    throw ProtoError("截断的长度分隔字段");
                }
                out->data = ptr_;
                out->size = static_cast<size_t>(len);
                ptr_ += len;
                break;
            }
            case 5:
                if (end_ - ptr_ < 4) throw ProtoError("截断的 32 位字段");
                std::memcpy(&out->fixed32, ptr_, 4);
                ptr_ += 4;
                break;
            default:
                throw ProtoError(
                    "不支持的 wire type " + std::to_string(out->wire_type));
        }
        return true;
    }

    // 跳过当前字段（用于不关心的字段）。
    void skip() {}

    // 读取 varint。
    uint64_t read_varint() {
        uint64_t result = 0;
        int shift = 0;
        while (ptr_ < end_) {
            uint8_t byte = static_cast<uint8_t>(*ptr_++);
            result |= static_cast<uint64_t>(byte & 0x7F) << shift;
            if ((byte & 0x80) == 0) return result;
            shift += 7;
            if (shift > 63) throw ProtoError("varint 过长");
        }
        throw ProtoError("varint 被截断");
    }

    // 当前剩余字节数。
    size_t remaining() const { return static_cast<size_t>(end_ - ptr_); }

    // 创建一个子读取器（用于嵌套 message）。
    ProtoReader sub_reader(const Field& f) const {
        return ProtoReader(f.data, f.size);
    }

private:
    const char* ptr_;
    const char* end_;
    const char* begin_;
};

// ---- 便捷读取函数 -------------------------------------------------------

// 读取 packed repeated varint（wire_type 2）或单个 varint（wire_type 0）。
inline void read_repeated_varint(const Field& f, std::vector<uint64_t>* out) {
    out->clear();
    if (f.wire_type == 0) {
        out->push_back(f.varint);
        return;
    }
    ProtoReader r(f.data, f.size);
    while (r.remaining() > 0) {
        out->push_back(r.read_varint());
    }
}

// 读取 packed repeated int32（float_data 用）。
inline void read_repeated_float(const Field& f, std::vector<float>* out) {
    out->clear();
    if (f.wire_type == 5) {
        float v;
        std::memcpy(&v, &f.fixed32, 4);
        out->push_back(v);
        return;
    }
    if (f.wire_type == 2) {
        size_t n = f.size / 4;
        out->reserve(n);
        for (size_t i = 0; i < n; i++) {
            float v;
            std::memcpy(&v, f.data + i * 4, 4);
            out->push_back(v);
        }
    }
}

// 读取 length-delimited 的字符串。
inline std::string read_string(const Field& f) {
    return std::string(f.data, f.size);
}

}  // namespace onnxpb
}  // namespace torch
