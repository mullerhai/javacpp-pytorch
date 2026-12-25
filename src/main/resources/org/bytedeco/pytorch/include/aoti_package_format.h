/*
 * PT2 归档（.pt2）的布局常量与 JSON 元数据生成。
 *
 * ------------------------------------------------------------------
 * 与 Python 侧严格对齐
 * ------------------------------------------------------------------
 * Python 的 .pt2 由 torch.export.pt2_archive._package.PT2ArchiveWriter 写，
 * 归档内的路径常量定义在 torch/csrc/export/pt2_archive_constants.h
 * （Python 侧通过 torch._C._export.pt2_archive_constants 暴露）：
 *
 *     ARCHIVE_FORMAT_PATH   = "archive_format"
 *     ARCHIVE_FORMAT_VALUE  = "pt2"
 *     ARCHIVE_VERSION_PATH  = "archive_version"
 *     ARCHIVE_VERSION_VALUE = "0"
 *     AOTINDUCTOR_DIR       = "data/aotinductor/"
 *     CONSTANTS_DIR         = "data/constants/"
 *     WEIGHTS_DIR           = "data/weights/"
 *     MODELS_DIR            = "models/"
 *     SAMPLE_INPUTS_DIR     = "data/sample_inputs/"
 *     EXTRA_DIR             = "extra/"
 *     WEIGHTS_CONFIG_FILENAME_FORMAT = "data/weights/{}_weights_config.json"
 *     CONSTANTS_CONFIG_FILENAME_FORMAT = "data/constants/{}_constants_config.json"
 *     MODELS_FILENAME_FORMAT = "models/{}.json"
 *     SAMPLE_INPUTS_FILENAME_FORMAT = "data/sample_inputs/{}.pt"
 *
 * 归档根目录名：Python 用输出文件名去掉 ".pt2"（见
 * torch/_inductor/package/package.py 的 package_aoti ->
 * package_pt2 -> PT2ArchiveWriter，PyTorchFileWriter 会自动加一个
 * "<basename>/" 前缀）。C++ 侧必须做同样的事，否则
 * torch.export.pt2_archive.load_pt2() 找不到条目。
 *
 * ------------------------------------------------------------------
 * 关于 models/model.json（ExportedProgram JSON）
 * ------------------------------------------------------------------
 * Python 的 torch.export().save() 会额外写：
 *     models/model.json                       （ExportedProgram 的 JSON 序列化）
 *     data/sample_inputs/model.pt             （示例输入的 pickle）
 *     data/weights/model_weights_config.json
 *     data/constants/model_constants_config.json
 *
 * 但注意：**AOTI 包（package_aoti）不写这些**。Python 侧
 * torch._inductor.package.package_aoti(archive, aoti_files=...) 只写
 * AOTINDUCTOR_DIR 下的产物 + archive 头部的 5 个固定条目。
 * 参考实现见 torch/export/pt2_archive/_package.py 的
 * _package_aoti_files()。
 *
 * 而 torch.export.pt2_archive.load_pt2() 对 AOTI 包和 ExportedProgram 包
 * 是分别处理的：
 *     * models/ 下的 .json 存在 -> 走 _load_exported_programs（反序列化 EP）
 *     * data/aotinductor/ 下的条目 -> 走 _load_aoti（构造 AOTIModelPackageLoader）
 * 两者互不依赖，因此 AOTI 包**不需要** models/model.json。
 *
 * libtorch 的 C++ API 没有暴露 torch.export 的 ExportedProgram 生成器
 * （torch.export 是 Python-only），所以 C++ 侧无法产出与 Python 逐字节
 * 相同的 models/model.json。本模块提供：
 *     * AotiPackageMetadata  —— AOTI 包真正需要的元数据（JSON）
 *     * ExportProgramJson    —— torch.export 语义的等价描述（尽力而为）
 *
 * 详见 aoti_export_impl.h 中的使用说明。
 */
#pragma once

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace aoti_package {

// ---------------------------------------------------------------------------
// 归档布局常量（与 torch/csrc/export/pt2_archive_constants.h 一致）
// ---------------------------------------------------------------------------

/** 归档内记录 "pt2" 的路径。 */
inline constexpr const char* kArchiveFormatPath = "archive_format";
/** 归档内记录 "pt2" 的内容。 */
inline constexpr const char* kArchiveFormatValue = "pt2";
/** 归档版本号的路径。 */
inline constexpr const char* kArchiveVersionPath = "archive_version";
/** 归档版本号的值（当前规范版本）。 */
inline constexpr const char* kArchiveVersionValue = "0";
/** AOTInductor 产物目录。 */
inline constexpr const char* kAotinductorDir = "data/aotinductor/";
/** 常量目录。 */
inline constexpr const char* kConstantsDir = "data/constants/";
/** 权重目录。 */
inline constexpr const char* kWeightsDir = "data/weights/";
/** ExportedProgram JSON 目录。 */
inline constexpr const char* kModelsDir = "models/";
/** 示例输入目录。 */
inline constexpr const char* kSampleInputsDir = "data/sample_inputs/";
/** 额外文件目录。 */
inline constexpr const char* kExtraDir = "extra/";

/** 权重配置文件名模板。 */
inline constexpr const char* kWeightsConfigFormat =
    "data/weights/{}_weights_config.json";
/** 常量配置文件名模板。 */
inline constexpr const char* kConstantsConfigFormat =
    "data/constants/{}_constants_config.json";
/** ExportedProgram JSON 文件名模板。 */
inline constexpr const char* kModelsFilenameFormat = "models/{}.json";
/** 示例输入文件名模板。 */
inline constexpr const char* kSampleInputsFilenameFormat =
    "data/sample_inputs/{}.pt";

/** PyTorchFileWriter 写入的 zip 格式版本（写在 .data/version）。 */
inline constexpr const char* kDataVersion = "6\n";
/** 字节序标记。 */
inline constexpr const char* kByteOrder = "little";

/**
 * 归档根目录名。
 *
 * Python 的 PyTorchFileWriter 在写归档时，会给每条记录加一个
 * "<basename>/" 前缀，其中 basename 是输出文件名去掉扩展名。
 * 例如 package_path = "/tmp/model.pt2" -> 前缀 "model/"。
 *
 * C++ 侧复刻同样的规则，保证 Python 侧
 * torch.export.pt2_archive.load_pt2() 能正确遍历条目
 * （它按 "data/aotinductor/" 前缀切分模型名）。
 */
inline std::string archive_root_name(const std::string& pt2_path) {
    // 取最后一个 '/' 之后的部分。
    size_t slash = pt2_path.find_last_of("/\\");
    std::string base =
        (slash == std::string::npos) ? pt2_path : pt2_path.substr(slash + 1);
    // 去掉 ".pt2" 后缀。
    if (base.size() > 4 &&
        base.compare(base.size() - 4, 4, ".pt2") == 0) {
        base = base.substr(0, base.size() - 4);
    }
    if (base.empty()) base = "package";
    return base;
}

// ---------------------------------------------------------------------------
// 极简 JSON 序列化工具
// ---------------------------------------------------------------------------

/** JSON 字符串转义。 */
inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

/** 生成 JSON 字符串字面量（含引号）。 */
inline std::string json_str(const std::string& s) {
    return "\"" + json_escape(s) + "\"";
}

/** 生成 JSON 整数。 */
inline std::string json_int(int64_t v) {
    return std::to_string(v);
}

/** 生成 JSON 浮点数。 */
inline std::string json_double(double v) {
    std::ostringstream os;
    os.precision(17);
    os << v;
    return os.str();
}

/** 生成 JSON 布尔。 */
inline std::string json_bool(bool v) { return v ? "true" : "false"; }

/** 生成 JSON 数组（元素已序列化好）。 */
inline std::string json_array(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ", ";
        out += items[i];
    }
    out += "]";
    return out;
}

/** 生成 JSON 对象（key 已转义，value 已序列化好）。 */
inline std::string json_object(
    const std::vector<std::pair<std::string, std::string>>& kv) {
    std::string out = "{";
    for (size_t i = 0; i < kv.size(); ++i) {
        if (i) out += ", ";
        out += json_str(kv[i].first);
        out += ": ";
        out += kv[i].second;
    }
    out += "}";
    return out;
}

// ---------------------------------------------------------------------------
// AOTI 元数据（与 Python 的 <name>.wrapper_metadata.json 对齐）
// ---------------------------------------------------------------------------

/** 设备 / 平台信息（对应 Python 的 AOTI_DEVICE_KEY 等字段）。 */
struct DeviceInfo {
    std::string device_key = "cpu";
    std::string platform = "unknown";
    std::string machine = "unknown";
    std::string cpu_isa = "";
    std::string compute_capability = "";
};

/**
 * 序列化 wrapper_metadata.json。
 *
 * Python 侧由 torch/_inductor/runtime/compile_tasks.py 或
 * runtime wrapper 写出，字段顺序与格式完全固定：
 *   {"AOTI_DEVICE_KEY": "cpu", "AOTI_PLATFORM": "darwin",
 *    "AOTI_MACHINE": "arm64", "AOTI_CPU_ISA": "ASIMD",
 *    "AOTI_COMPUTE_CAPABILITY": ""}
 *
 * 注意空格：Python 用 json.dumps 默认分隔符（", " 与 ": "），
 * 这里必须保持一致，否则字节级比对会失败。
 */
inline std::string wrapper_metadata_json(const DeviceInfo& info) {
    std::vector<std::pair<std::string, std::string>> kv;
    kv.emplace_back("AOTI_DEVICE_KEY", json_str(info.device_key));
    kv.emplace_back("AOTI_PLATFORM", json_str(info.platform));
    kv.emplace_back("AOTI_MACHINE", json_str(info.machine));
    kv.emplace_back("AOTI_CPU_ISA", json_str(info.cpu_isa));
    kv.emplace_back("AOTI_COMPUTE_CAPABILITY",
                    json_str(info.compute_capability));
    return json_object(kv);
}

/**
 * 序列化 kernel_metadata.json。
 *
 * 字段与 wrapper_metadata.json 完全一致 —— Python 侧 Triton kernel 的
 * metadata 也是同一组设备信息（见
 * torch/_inductor/runtime/triton_heuristics.py 的 kernel metadata 写出）。
 */
inline std::string kernel_metadata_json(const DeviceInfo& info) {
    return wrapper_metadata_json(info);
}

// ---------------------------------------------------------------------------
// 权重 / 常量配置 JSON
// ---------------------------------------------------------------------------

/** 单个权重的元信息（对应 Python 的 TensorProperties）。 */
struct WeightEntry {
    /** 权重名（模块里的 FQN）。 */
    std::string name;
    /** 存放权重的文件名（相对 data/weights/）。 */
    std::string file;
    /** 形状。 */
    std::vector<int64_t> shape;
    /** 步长。 */
    std::vector<int64_t> stride;
    /** storage 偏移。 */
    int64_t offset = 0;
};

/**
 * 序列化 weights_config.json。
 *
 * 格式（见 torch/export/pt2_archive/_package.py 的
 * _package_aoti_files）：
 *   {"<weight_name>": ["<file>", [shape], [stride], <offset>], ...}
 *
 * 注意：JSON 数组没有 tuple，Python 的 json.dumps 把 tuple 也编码成
 * 数组，所以这里用 4 元素数组表达。
 */
inline std::string weights_config_json(
    const std::vector<WeightEntry>& entries) {
    std::vector<std::pair<std::string, std::string>> kv;
    for (const WeightEntry& e : entries) {
        std::vector<std::string> shape_items;
        for (int64_t s : e.shape) shape_items.push_back(json_int(s));
        std::vector<std::string> stride_items;
        for (int64_t s : e.stride) stride_items.push_back(json_int(s));

        std::vector<std::string> arr;
        arr.push_back(json_str(e.file));
        arr.push_back(json_array(shape_items));
        arr.push_back(json_array(stride_items));
        arr.push_back(json_int(e.offset));
        kv.emplace_back(e.name, json_array(arr));
    }
    return json_object(kv);
}

/**
 * 序列化 constants_config.json。
 *
 * Python 的 _package_constants 写的是
 *   {"config": {...}} 形式（空模型时就是 {"config": {}}）。
 * 见 /tmp 里的实测产物：b'{"config": {}}'。
 */
inline std::string constants_config_json(
    const std::vector<WeightEntry>& entries) {
    std::vector<std::pair<std::string, std::string>> kv;
    std::vector<std::pair<std::string, std::string>> inner;
    for (const WeightEntry& e : entries) {
        std::vector<std::string> arr;
        arr.push_back(json_str(e.file));
        std::vector<std::string> shape_items;
        for (int64_t s : e.shape) shape_items.push_back(json_int(s));
        arr.push_back(json_array(shape_items));
        inner.emplace_back(e.name, json_array(arr));
    }
    kv.emplace_back("config", json_object(inner));
    return json_object(kv);
}

// ---------------------------------------------------------------------------
// module_info.json（extra/ 目录，Python 的 torch.export.save 会写）
// ---------------------------------------------------------------------------

/** module_info.json 的内容。 */
struct ModuleInfo {
    std::string name = "model";
    std::string version = "2.15.0";
    std::string platform = "unknown";
    std::string arch = "unknown";
    std::string hash = "";
    std::string entrypoint = "";
};

/** 序列化 extra/module_info.json。 */
inline std::string module_info_json(const ModuleInfo& info) {
    std::vector<std::pair<std::string, std::string>> kv;
    kv.emplace_back("name", json_str(info.name));
    kv.emplace_back("version", json_str(info.version));
    kv.emplace_back("platform", json_str(info.platform));
    kv.emplace_back("arch", json_str(info.arch));
    kv.emplace_back("hash", json_str(info.hash));
    kv.emplace_back("entrypoint", json_str(info.entrypoint));
    return json_object(kv);
}

}  // namespace aoti_package
