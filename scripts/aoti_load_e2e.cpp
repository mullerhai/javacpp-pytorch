// AOTI .pt2 包的 C++ 端「加载 + 推理」验证程序。
//
// 用途：验证 Python 官方导出的 .pt2 能否被 C++ 端加载并推理
// （方向 B：Python -> C++ 交叉验证）。
//
// 做法：
//   1) 用 aoti_zip::Reader 解析 .pt2，列出条目；
//   2) 找到 data/aotinductor/<model>/ 下的 .wrapper.so，抽出到临时目录；
//   3) dlopen 该 .so，用 AOTI 的 C ABI 跑一次推理；
//   4) 与参考输出（.npy）比对数值。
//
// 用法: aoti_load_e2e <pt2路径> <参考npy目录>
#include "aoti_package_format.h"
#include "aoti_zip_writer.h"

#include <dlfcn.h>

#include <ATen/ATen.h>
#include <cstring>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// AOTI C ABI
using CreateFn = int (*)(void**, size_t, const char*, const char*);
using RunFn = int (*)(void*, at::Tensor**, size_t, at::Tensor**, size_t, void*,
                       void*);

// 读一个 .npy（float32，row-major）到 at::Tensor。
at::Tensor read_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法打开 npy: " + path);
    std::string data((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    if (data.size() < 10 || data.compare(0, 6, "\x93NUMPY") != 0) {
        throw std::runtime_error("不是合法的 npy: " + path);
    }
    // header 长度：v1 是 2 字节小端（offset 8），v2 是 4 字节（offset 8）
    // 数据起始位置：v1 = 10 + header_len，v2 = 12 + header_len
    size_t header_len = 0;
    size_t data_start = 0;
    unsigned char major = static_cast<unsigned char>(data[6]);
    if (major == 1) {
        header_len = static_cast<unsigned char>(data[8]) |
                     (static_cast<unsigned char>(data[9]) << 8);
        data_start = 10 + header_len;
    } else {
        header_len = static_cast<uint32_t>(
            static_cast<unsigned char>(data[8]) |
            (static_cast<unsigned char>(data[9]) << 8) |
            (static_cast<unsigned char>(data[10]) << 16) |
            (static_cast<unsigned char>(data[11]) << 24));
        data_start = 12 + header_len;
    }
    std::string header = data.substr(12, header_len);
    // 解析 shape: (2, 3)
    size_t sp = header.find("shape");
    if (sp == std::string::npos) {
        throw std::runtime_error("npy 缺少 shape: " + path);
    }
    size_t lp = header.find('(', sp);
    size_t rp = header.find(')', lp);
    std::vector<int64_t> shape;
    {
        std::string nums = header.substr(lp + 1, rp - lp - 1);
        std::stringstream ss(nums);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            // 去掉空格
            std::string t;
            for (char c : tok) {
                if (!std::isspace(static_cast<unsigned char>(c))) t += c;
            }
            if (!t.empty()) shape.push_back(std::stoll(t));
        }
    }
    size_t offset = data_start;
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    if (data.size() < offset + n * 4) {
        throw std::runtime_error("npy 数据长度不足: " + path);
    }
    float* buf = new float[n];
    std::memcpy(buf, data.data() + offset, n * 4);
    at::Tensor t = at::from_blob(buf, shape, at::TensorOptions().dtype(at::kFloat));
    return t.clone();  // 拷贝一份，buf 由 clone 接管不了，所以手动拷贝
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "用法: aoti_load_e2e <pt2路径> <参考npy目录>" << std::endl;
        return 1;
    }
    const std::string pt2 = argv[1];
    const std::string ref_dir = argv[2];

    try {
        // ---- 1. 解析 .pt2 ------------------------------------------
        std::cout << "=== 1. 解析 .pt2 ===" << std::endl;
        aoti_zip::Reader reader(pt2);
        for (const auto& n : reader.names()) std::cout << "  " << n << std::endl;

        // 找根目录与模型名
        std::string root = reader.names().front();
        size_t slash = root.find('/');
        root = (slash == std::string::npos) ? "" : root.substr(0, slash);

        std::string model_dir;
        std::string so_entry;
        std::string meta_entry;
        for (const auto& n : reader.names()) {
            std::string rel = n.substr(root.size() + 1);
            if (rel.find("data/aotinductor/") != 0) continue;
            if (rel.size() > 5 && rel.compare(rel.size() - 3, 3, ".so") == 0) {
                so_entry = n;
                size_t last = rel.find_last_of('/');
                model_dir = rel.substr(0, last);
            }
            if (rel.size() > 5 &&
                rel.find(".wrapper_metadata.json") != std::string::npos) {
                meta_entry = n;
            }
        }
        if (so_entry.empty()) {
            throw std::runtime_error(".pt2 里没有找到 .wrapper.so");
        }
        std::cout << "\n  根目录  = " << root << std::endl;
        std::cout << "  模型目录 = " << model_dir << std::endl;
        std::cout << "  .so 条目 = " << so_entry << std::endl;

        // ---- 2. 元数据 ---------------------------------------------
        std::cout << "\n=== 2. 元数据 ===" << std::endl;
        auto read_rel = [&](const std::string& rel) {
            return reader.read_string(root + "/" + rel);
        };
        std::cout << "  archive_format = "
                  << read_rel("archive_format") << std::endl;
        std::cout << "  archive_version = "
                  << read_rel("archive_version") << std::endl;
        std::cout << "  byteorder = " << read_rel("byteorder") << std::endl;
        std::string sid = read_rel(".data/serialization_id");
        std::cout << "  serialization_id = " << sid << " (len="
                  << sid.size() << ")" << std::endl;
        if (!meta_entry.empty()) {
            std::cout << "  wrapper_metadata = "
                      << reader.read_string(meta_entry) << std::endl;
        }

        // ---- 3. 抽出 .so 并 dlopen ----------------------------------
        std::cout << "\n=== 3. 抽出 .so + dlopen ===" << std::endl;
        std::vector<uint8_t> so_bytes = reader.read(so_entry);
        std::string so_path = "/tmp/aoti_load_e2e_model.so";
        {
            std::ofstream f(so_path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(so_bytes.data()),
                    static_cast<std::streamsize>(so_bytes.size()));
        }
        void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            throw std::runtime_error(std::string("dlopen 失败: ") + dlerror());
        }
        auto create_fn = reinterpret_cast<CreateFn>(
            dlsym(handle, "AOTInductorModelContainerCreateWithDevice"));
        auto run_fn =
            reinterpret_cast<RunFn>(dlsym(handle, "AOTInductorModelContainerRun"));
        if (!create_fn || !run_fn) {
            throw std::runtime_error(std::string("dlsym 失败: ") + dlerror());
        }

        // ---- 4. 推理 -----------------------------------------------
        std::cout << "\n=== 4. 推理 ===" << std::endl;
        at::Tensor x = read_npy(ref_dir + "/py_input.npy");
        at::Tensor ref_t = read_npy(ref_dir + "/py_expected.npy");
        std::cout << "  输入: " << x << std::endl;

        void* container = nullptr;
        int rc = create_fn(&container, 1, "cpu", nullptr);
        if (rc != 0) {
            throw std::runtime_error(
                "AOTInductorModelContainerCreateWithDevice 失败: " +
                std::to_string(rc));
        }
        // 输入句柄必须用 new 分配：AOTI 运行期会 steal 并 delete 它们。
        at::Tensor* in_handle = new at::Tensor(x.clone());
        at::Tensor* inputs[1] = {in_handle};
        // 输出句柄由运行期写入（运行期会 new 一个新的 at::Tensor）。
        at::Tensor* outputs[1] = {nullptr};
        rc = run_fn(container, inputs, 1, outputs, 1, nullptr, nullptr);
        if (rc != 0) {
            throw std::runtime_error("AOTInductorModelContainerRun 失败: " +
                                     std::to_string(rc));
        }
        at::Tensor out = *outputs[0];
        std::cout << "  C++ 加载 Python 包的推理输出: " << out << std::endl;
        std::cout << "  Python eager 参考输出: " << ref_t << std::endl;

        double worst = 0;
        auto o = out.contiguous();
        auto r = ref_t.contiguous();
        if (o.sizes() != r.sizes()) {
            throw std::runtime_error("输出形状不一致");
        }
        size_t n = o.numel();
        const float* op = o.data_ptr<float>();
        const float* rp = r.data_ptr<float>();
        for (size_t i = 0; i < n; i++) {
            double d = std::fabs(static_cast<double>(op[i]) -
                                 static_cast<double>(rp[i]));
            if (d > worst) worst = d;
        }
        std::cout << "  与 Python 参考的最大偏差: " << worst << std::endl;
        if (worst > 1e-4) {
            std::cout << "FAIL 数值不一致" << std::endl;
            return 1;
        }
        std::cout << "\nPASS 方向 B（C++ 加载 Python 官方 .pt2）通过"
                  << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cout << "FAIL 异常: " << e.what() << std::endl;
        return 1;
    }
}
