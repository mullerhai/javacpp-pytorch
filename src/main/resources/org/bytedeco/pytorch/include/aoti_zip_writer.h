/*
 * 纯 C++ ZIP 归档写入器（零外部依赖）。
 *
 * 用途：为 AOTInductor 的 `.pt2` 包提供归档能力。
 * `.pt2` 本质就是一个标准 ZIP 文件，Python 侧用
 * `torch._C.PyTorchFileWriter` 写，读取侧用 miniz 解压。
 * 本实现不依赖 miniz / zlib / libarchive，直接按 ZIP 规范写
 * "store"（不压缩）条目 —— 这是合法 ZIP，Python 的
 * `zipfile` / `torch.export.pt2_archive.load_pt2` 都能正常读。
 *
 * ZIP 结构（只实现本项目需要的部分）：
 *   [文件头记录区]  每个文件一条 local file header + 数据
 *   [中央目录]      每个文件一条 central directory header
 *   [EOCD]          end of central directory
 *
 * 兼容说明：
 *   * 使用 CRC-32（IEEE 多项式 0xEDB88320），与 ZIP 规范一致；
 *   * 支持 Zip64 之前的普通条目（< 4 GiB），足够 AOTI 产物；
 *   * 不写 data descriptor（标志位 bit3 = 0），所有大小在写头部时已知；
 *   * 通用位标记 bit11（UTF-8 文件名）置位，符合 Python zipfile 行为。
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <zlib.h>

namespace aoti_zip {

/** CRC-32（IEEE）查表法，ZIP 规范要求。 */
class Crc32 {
 public:
    static uint32_t compute(const uint8_t* data, size_t len) {
        static const uint32_t* table = table_instance();
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        }
        return crc ^ 0xFFFFFFFFu;
    }

    static uint32_t compute(const std::string& s) {
        return compute(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    /**
     * ★ 增量更新 ★
     *
     * <p>用于流式算 CRC（大文件不能一次性读进内存）。用法：</p>
     * <pre>
     * uint32_t crc = Crc32::init();
     * crc = Crc32::update(crc, buf, n);   // 反复调用
     * crc = Crc32::finalize(crc);
     * </pre>
     *
     * @param crc  上一次 update 返回的值（首次传 init() 的结果）
     * @param data 数据块
     * @param len  字节数
     * @return 中间状态（还**没有**做最后的异或）
     */
    static uint32_t init() {
        return 0xFFFFFFFFu;
    }

    static uint32_t update(uint32_t crc, const void* data, size_t len) {
        static const uint32_t* table = table_instance();
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
        }
        return crc;
    }

    /** 把中间状态收尾成最终 CRC。 */
    static uint32_t finalize(uint32_t crc) {
        return crc ^ 0xFFFFFFFFu;
    }

 private:
    static const uint32_t* table_instance() {
        static uint32_t table[256];
        static bool initialized = false;
        if (!initialized) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                }
                table[i] = c;
            }
            initialized = true;
        }
        return table;
    }
};

/** 单条归档记录。 */
struct Entry {
    std::string name;
    uint32_t crc32 = 0;
    uint32_t compressed_size = 0;
    uint32_t uncompressed_size = 0;
    uint16_t method = 0;  // 0 = store
    uint32_t local_header_offset = 0;
    /**
     * ★ ZIP64 扩展字段里的 64 位大小 / 偏移 ★
     *
     * <p>标准 ZIP 的偏移量是 32 位，上限 4GiB。大模型的 .pt2 轻松超过
     * 4GiB（权重本身就有 3GB+），必须走 ZIP64。</p>
     *
     * <p>只有真正超过 32 位上限的字段才写进 extra field，其余留 0
     * 表示「用 32 位字段里的值」。</p>
     */
    uint64_t uncompressed_size_64 = 0;
    uint64_t compressed_size_64 = 0;
    uint64_t local_header_offset_64 = 0;
    /** 该条目是否需要 ZIP64 扩展字段。 */
    bool needs_zip64 = false;

    /**
     * 中央目录里该条目的 ZIP64 extra field 长度。
     *
     * <p>格式：2 字节 header id + 2 字节数据大小 + 数据。
     * 数据按需包含 64 位的 uncompressed / compressed / offset。</p>
     */
    size_t zip64_central_extra_size() const {
        size_t n = 0;
        if (uncompressed_size_64 > 0xFFFFFFFFull ||
            compressed_size_64 > 0xFFFFFFFFull) {
            n += 16;
        }
        if (local_header_offset_64 > 0xFFFFFFFFull) {
            n += 8;
        }
        return n > 0 ? 4 + n : 0;
    }

    /**
     * local header 里 ZIP64 extra field 的长度。
     *
     * <p>local header 没有「偏移量」字段，所以只需要 64 位的大小
     * （uncompressed + compressed，共 16 字节数据）。</p>
     *
     * <p>★ 这个值必须和 write_local_header() 实际写出的字节数一致 ★
     * 否则 offset_ 的记账就会漂移 —— 偏移量一漂移，后面每个条目的
     * local header 位置就全错了，归档彻底损坏。</p>
     */
    size_t zip64_local_extra_size() const {
        const bool zip64_size =
            uncompressed_size_64 > 0xFFFFFFFFull ||
            compressed_size_64 > 0xFFFFFFFFull;
        return zip64_size ? 4 + 16 : 0;
    }
};

/**
 * ZIP 归档写入器。
 *
 * 用法：
 *     aoti_zip::Writer w("model.pt2");
 *     w.add_file("package/data/aotinductor/model/x.wrapper.so", bytes);
 *     w.close();
 */
class Writer {
 public:
    /** 流式读写用的块大小（1MB）。 */
    static constexpr size_t kStreamChunk = 1u * 1024u * 1024u;

    explicit Writer(const std::string& path)
        : path_(path),
          out_(path, std::ios::binary | std::ios::out | std::ios::trunc) {
        if (!out_) {
            throw std::runtime_error("无法创建 ZIP 文件: " + path);
        }
    }

    /** 追加一个文件条目（store 模式，不压缩）。 */
    void add_file(const std::string& name, const std::vector<uint8_t>& data) {
        add_file(name, data.data(), data.size());
    }

    /**
     * ★ 从磁盘文件追加一个条目（流式，不把内容读进内存）★
     *
     * <p>大模型的 {@code .wrapper.so} 能到 2GB 以上，用
     * {@code add_file(name, read_file(path))} 会把它整个读进堆内存，
     * 再写一遍 —— 峰值 4GB。在 16GB 机器上与前面的常量 / 归档缓冲叠加，
     * 就是把系统推入 swap 风暴的直接原因。</p>
     *
     * <p>这里改成：分块读文件，边算 CRC32 边写盘，内存占用恒定在
     * 一个 1MB 缓冲。</p>
     *
     * @param name 归档内的条目名
     * @param path 磁盘源文件路径
     */
    void add_file_from_disk(const std::string& name, const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("无法读取文件以加入 ZIP: " + path);
        }
        // 先算出文件大小（ZIP 的 store 模式要求 uncompressed_size 已知）。
        in.seekg(0, std::ios::end);
        std::streamoff sz = in.tellg();
        in.seekg(0, std::ios::beg);
        if (sz < 0) {
            throw std::runtime_error("无法确定文件大小: " + path);
        }
        // CRC32 必须先算一遍（ZIP 的 local header 里要写 CRC），
        // 所以分两趟：先扫一遍算 CRC，再写一遍。
        uint32_t crc = Crc32::init();
        {
            std::vector<char> buf(kStreamChunk);
            while (in) {
                in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                std::streamsize got = in.gcount();
                if (got > 0) {
                    crc = Crc32::update(crc, buf.data(), static_cast<size_t>(got));
                }
            }
            in.clear();
            in.seekg(0, std::ios::beg);
        }
        crc = Crc32::finalize(crc);

        Entry e;
        e.name = name;
        e.method = 0;
        e.uncompressed_size = static_cast<uint32_t>(sz);
        e.compressed_size = static_cast<uint32_t>(sz);
        e.crc32 = crc;
        e.local_header_offset = static_cast<uint32_t>(offset_);
        // ★ ZIP64：大文件用 64 位长度，32 位字段填 0xffffffff ★
        e.uncompressed_size_64 = static_cast<uint64_t>(sz);
        e.compressed_size_64 = static_cast<uint64_t>(sz);
        e.local_header_offset_64 = offset_;
        e.needs_zip64 = (sz > 0xFFFFFFFFull) || (offset_ > 0xFFFFFFFFull);

        write_local_header(e);
        {
            std::vector<char> buf(kStreamChunk);
            while (in) {
                in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                std::streamsize got = in.gcount();
                if (got > 0) {
                    out_.write(buf.data(), got);
                }
            }
        }
        // ★ 记账必须与 write_local_header() 实际写出的字节数完全一致 ★
        // 30 = local header 固定长度，+ name，+ 数据，+ ZIP64 extra field。
        offset_ += 30 + e.name.size() + static_cast<size_t>(sz)
                + e.zip64_local_extra_size();
        entries_.push_back(e);
    }

    /** 追加一个文件条目（store 模式，不压缩）。 */
    void add_file(const std::string& name, const uint8_t* data, size_t size) {
        Entry e;
        e.name = name;
        e.method = 0;
        e.uncompressed_size = static_cast<uint32_t>(size);
        e.compressed_size = static_cast<uint32_t>(size);
        e.crc32 = Crc32::compute(data, size);
        e.local_header_offset = static_cast<uint32_t>(offset_);
        // ★ ZIP64 ★
        e.uncompressed_size_64 = static_cast<uint64_t>(size);
        e.compressed_size_64 = static_cast<uint64_t>(size);
        e.local_header_offset_64 = offset_;
        e.needs_zip64 = (size > 0xFFFFFFFFull) || (offset_ > 0xFFFFFFFFull);

        write_local_header(e);
        if (size > 0) {
            out_.write(reinterpret_cast<const char*>(data),
                       static_cast<std::streamsize>(size));
        }
        offset_ += 30 + e.name.size() + size + e.zip64_local_extra_size();

        entries_.push_back(e);
    }

    /** 追加一个文本条目。 */
    void add_string(const std::string& name, const std::string& content) {
        add_file(name, reinterpret_cast<const uint8_t*>(content.data()),
                 content.size());
    }

    /** 写中央目录 + EOCD，并关闭文件。 */
    void close() {
        const uint64_t cd_offset = offset_;
        for (const Entry& e : entries_) {
            write_central_header(e);
            offset_ += 46 + e.name.size() + e.zip64_central_extra_size();
        }
        const uint64_t cd_size = offset_ - cd_offset;

        // ★ ZIP64 EOCD ★
        //
        // 标准 EOCD 的 32 位字段装不下 >4GiB 的归档（中央目录偏移 / 大小），
        // 必须额外写一条 ZIP64 EOCD 记录 + 一条 ZIP64 EOCD locator，
        // 并在标准 EOCD 里把对应字段填 0xffffffff。
        const bool need_zip64 =
            cd_offset > 0xFFFFFFFFull || cd_size > 0xFFFFFFFFull;

        if (need_zip64) {
            const uint64_t zip64_eocd_offset = offset_;

            // ZIP64 EOCD record（56 字节）
            uint8_t z[56];
            std::memset(z, 0, sizeof(z));
            put_u32(z + 0, 0x06064b50);  // zip64 end of central dir signature
            put_u64(z + 4, 44);          // size of zip64 EOCD record - 12
            put_u16(z + 12, 45);         // version made by
            put_u16(z + 14, 45);         // version needed
            put_u32(z + 16, 0);          // disk number
            put_u32(z + 20, 0);          // disk with central dir
            put_u64(z + 24, entries_.size());  // entries on this disk
            put_u64(z + 32, entries_.size());  // total entries
            put_u64(z + 40, cd_size);    // central directory size
            put_u64(z + 48, cd_offset);  // central directory offset
            out_.write(reinterpret_cast<const char*>(z), sizeof(z));
            offset_ += sizeof(z);

            // ZIP64 EOCD locator（20 字节）
            uint8_t loc[20];
            std::memset(loc, 0, sizeof(loc));
            put_u32(loc + 0, 0x07064b50);  // zip64 EOCD locator signature
            put_u32(loc + 4, 0);           // disk with zip64 EOCD
            put_u64(loc + 8, zip64_eocd_offset);  // offset of zip64 EOCD
            put_u32(loc + 16, 1);          // total number of disks
            out_.write(reinterpret_cast<const char*>(loc), sizeof(loc));
            offset_ += sizeof(loc);
        }

        // EOCD（22 字节）
        //
        //   偏移 0  : 签名 0x06054b50（4 字节）
        //   偏移 4  : 磁盘号（2）
        //   偏移 6  : 中央目录起始磁盘号（2）
        //   偏移 8  : 本磁盘条目数（2）
        //   偏移 10 : 总条目数（2）
        //   偏移 12 : 中央目录大小（4）
        //   偏移 16 : 中央目录偏移（4）
        //   偏移 20 : 注释长度（2）
        uint8_t eocd[22];
        std::memset(eocd, 0, sizeof(eocd));
        put_u32(eocd + 0, 0x06054b50);  // end of central directory signature
        put_u16(eocd + 4, 0);       // 磁盘号
        put_u16(eocd + 6, 0);       // 中央目录起始磁盘号
        // 条目数超过 65535 时填 0xffff（真实值在 ZIP64 EOCD 里）。
        put_u16(eocd + 8, entries_.size() > 0xFFFFu
                ? 0xFFFFu : static_cast<uint16_t>(entries_.size()));
        put_u16(eocd + 10, entries_.size() > 0xFFFFu
                ? 0xFFFFu : static_cast<uint16_t>(entries_.size()));
        put_u32(eocd + 12, cd_size > 0xFFFFFFFFull
                ? 0xFFFFFFFFu : static_cast<uint32_t>(cd_size));
        put_u32(eocd + 16, cd_offset > 0xFFFFFFFFull
                ? 0xFFFFFFFFu : static_cast<uint32_t>(cd_offset));
        put_u16(eocd + 20, 0);      // 注释长度
        out_.write(reinterpret_cast<const char*>(eocd), sizeof(eocd));
        offset_ += sizeof(eocd);

        out_.flush();
        if (!out_) {
            throw std::runtime_error("写 ZIP 文件失败");
        }
        out_.close();

        // ★ 归档完整性自检 ★
        //
        // offset_ 是「记账值」，out_ 的真实文件位置是「实际值」。
        // 两者一旦不一致，说明中间的记账逻辑有 bug（历史上就踩过：
        // local header 的 ZIP64 extra field 长度算错，导致 offset_ 漂移
        // 4GiB，归档彻底损坏，而且症状是「文件莫名变大 4GiB」）。
        //
        // 这里主动比对，把问题在生成阶段就暴露出来，而不是等到推理时
        // 才报 "Failed to initialize zip archive"。
        {
            std::error_code ec;
            const uintmax_t real = std::filesystem::file_size(path_, ec);
            if (!ec && real != offset_) {
                throw std::runtime_error(
                    "ZIP 归档大小与记账不一致：实际 " +
                    std::to_string(real) + " 字节，记账 " +
                    std::to_string(offset_) +
                    " 字节（差 " +
                    std::to_string(static_cast<long long>(real) -
                                   static_cast<long long>(offset_)) +
                    " 字节）。归档已损坏。");
            }
        }
    }

    ~Writer() {
        if (out_.is_open()) {
            // 异常路径下尽量把中央目录补上，避免产生损坏归档。
            try {
                close();
            } catch (...) {
            }
        }
    }

 private:
    static void put_u16(uint8_t* p, uint16_t v) {
        p[0] = static_cast<uint8_t>(v & 0xFF);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    }

    static void put_u32(uint8_t* p, uint32_t v) {
        p[0] = static_cast<uint8_t>(v & 0xFF);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
    }

    static void put_u64(uint8_t* p, uint64_t v) {
        put_u32(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
        put_u32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
    }

    void write_local_header(const Entry& e) {
        // ZIP64：local header 里写 64 位大小（偏移量不在这里）。
        const bool zip64_size =
            e.uncompressed_size_64 > 0xFFFFFFFFull ||
            e.compressed_size_64 > 0xFFFFFFFFull;
        const uint16_t extra_len = zip64_size ? 20 : 0;

        uint8_t h[30];
        std::memset(h, 0, sizeof(h));
        put_u32(h + 0, 0x04034b50);  // local file header signature
        put_u16(h + 4, 45);          // version needed to extract (4.5 = ZIP64)
        // bit11 = UTF-8 文件名
        put_u16(h + 6, 0x0800);
        put_u16(h + 8, e.method);    // compression method
        put_u16(h + 10, 0);          // last mod time
        put_u16(h + 12, 0x21);       // last mod date (1996-01-01，最小合法值)
        put_u32(h + 14, e.crc32);
        // ★ 超过 32 位上限时，32 位字段填 0xffffffff，实际值在 ZIP64 extra 里 ★
        put_u32(h + 18, zip64_size ? 0xFFFFFFFFu : e.compressed_size);
        put_u32(h + 22, zip64_size ? 0xFFFFFFFFu : e.uncompressed_size);
        put_u16(h + 26, static_cast<uint16_t>(e.name.size()));
        put_u16(h + 28, extra_len);  // extra field length
        out_.write(reinterpret_cast<const char*>(h), sizeof(h));
        out_.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
        if (zip64_size) {
            uint8_t z[20];
            std::memset(z, 0, sizeof(z));
            put_u16(z + 0, 0x0001);   // ZIP64 extra field header id
            put_u16(z + 2, 16);       // 该 extra field 的数据大小
            put_u64(z + 4, e.uncompressed_size_64);
            put_u64(z + 12, e.compressed_size_64);
            out_.write(reinterpret_cast<const char*>(z), sizeof(z));
        }
    }

    void write_central_header(const Entry& e) {
        // ZIP64：中央目录里还要放 64 位偏移。
        const bool zip64_size =
            e.uncompressed_size_64 > 0xFFFFFFFFull ||
            e.compressed_size_64 > 0xFFFFFFFFull;
        const bool zip64_offset = e.local_header_offset_64 > 0xFFFFFFFFull;
        // 中央目录的 extra field：uncompressed + compressed + offset。
        uint16_t zip64_data_len = 0;
        if (zip64_size) zip64_data_len += 16;
        if (zip64_offset) zip64_data_len += 8;
        const uint16_t extra_len = zip64_data_len > 0
            ? static_cast<uint16_t>(4 + zip64_data_len) : 0;

        uint8_t h[46];
        std::memset(h, 0, sizeof(h));
        put_u32(h + 0, 0x02014b50);  // central directory header signature
        put_u16(h + 4, 45);          // version made by (4.5 = ZIP64)
        put_u16(h + 6, 45);          // version needed
        put_u16(h + 8, 0x0800);      // bit11 = UTF-8
        put_u16(h + 10, e.method);
        put_u16(h + 12, 0);          // mod time
        put_u16(h + 14, 0x21);       // mod date
        put_u32(h + 16, e.crc32);
        put_u32(h + 20, zip64_size ? 0xFFFFFFFFu : e.compressed_size);
        put_u32(h + 24, zip64_size ? 0xFFFFFFFFu : e.uncompressed_size);
        put_u16(h + 28, static_cast<uint16_t>(e.name.size()));
        put_u16(h + 30, extra_len);  // extra length
        put_u16(h + 32, 0);          // comment length
        put_u16(h + 34, 0);          // disk number start
        put_u16(h + 36, 0);          // internal attributes
        put_u32(h + 38, 0);          // external attributes
        put_u32(h + 42, zip64_offset ? 0xFFFFFFFFu : e.local_header_offset);
        out_.write(reinterpret_cast<const char*>(h), sizeof(h));
        out_.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
        if (zip64_data_len > 0) {
            std::vector<uint8_t> z(4 + zip64_data_len, 0);
            put_u16(z.data() + 0, 0x0001);   // ZIP64 extra field header id
            put_u16(z.data() + 2, zip64_data_len);
            size_t p = 4;
            if (zip64_size) {
                put_u64(z.data() + p, e.uncompressed_size_64);
                p += 8;
                put_u64(z.data() + p, e.compressed_size_64);
                p += 8;
            }
            if (zip64_offset) {
                put_u64(z.data() + p, e.local_header_offset_64);
                p += 8;
            }
            out_.write(reinterpret_cast<const char*>(z.data()),
                       static_cast<std::streamsize>(z.size()));
        }
    }

    std::ofstream out_;
    std::string path_;
    std::vector<Entry> entries_;
    uint64_t offset_ = 0;
};

/**
 * 最小 ZIP 归档读取器（支持 store 与 deflate 两种方法）。
 *
 * 用途：读取 .pt2 包以校验包结构、提取文本条目。
 * Python 的 zipfile 用 deflate 压缩，C++ 侧写出的 .pt2 用 store，
 * 因此这里必须同时支持 deflate —— 依赖 zlib（libtorch 已经链接了它）。
 */
class Reader {
 public:
    explicit Reader(const std::string& path) : path_(path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("无法打开 ZIP 文件: " + path);
        }
        data_.assign(std::istreambuf_iterator<char>(f),
                     std::istreambuf_iterator<char>());
        parse();
    }

    /** 条目名列表（按中央目录顺序）。 */
    const std::vector<std::string>& names() const { return names_; }

    /** 是否包含指定条目。 */
    bool has(const std::string& name) const {
        for (const auto& e : entries_) {
            if (e.name == name) return true;
        }
        return false;
    }

    /** 读取条目内容。条目不存在时抛异常。 */
    std::vector<uint8_t> read(const std::string& name) const {
        for (const auto& e : entries_) {
            if (e.name != name) continue;
            return read_entry(e);
        }
        throw std::runtime_error("ZIP 中不存在条目: " + name);
    }

    /** 读取条目内容为字符串。 */
    std::string read_string(const std::string& name) const {
        std::vector<uint8_t> b = read(name);
        return std::string(b.begin(), b.end());
    }

 private:
    struct RawEntry {
        std::string name;
        uint16_t method = 0;
        uint32_t crc32 = 0;
        uint32_t compressed_size = 0;
        uint32_t uncompressed_size = 0;
        uint32_t local_header_offset = 0;
    };

    static uint16_t get_u16(const uint8_t* p) {
        return static_cast<uint16_t>(p[0] | (p[1] << 8));
    }
    static uint32_t get_u32(const uint8_t* p) {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    void parse() {
        // 从尾部找 EOCD（0x06054b50），允许最多 64 KiB 注释。
        if (data_.size() < 22) {
            throw std::runtime_error("ZIP 文件太小: " + path_);
        }
        size_t eocd = SIZE_MAX;
        size_t limit = data_.size() >= (22 + 65535)
                           ? data_.size() - (22 + 65535)
                           : 0;
        for (size_t i = data_.size() - 22 + 1; i-- > limit;) {
            if (get_u32(&data_[i]) == 0x06054b50) {
                eocd = i;
                break;
            }
        }
        if (eocd == SIZE_MAX) {
            throw std::runtime_error("ZIP 找不到中央目录结束记录: " + path_);
        }
        uint16_t count = get_u16(&data_[eocd + 10]);
        uint32_t cd_offset = get_u32(&data_[eocd + 16]);

        size_t p = cd_offset;
        for (uint16_t i = 0; i < count; ++i) {
            if (p + 46 > data_.size()) break;
            if (get_u32(&data_[p]) != 0x02014b50) break;
            RawEntry e;
            e.method = get_u16(&data_[p + 10]);
            e.crc32 = get_u32(&data_[p + 16]);
            e.compressed_size = get_u32(&data_[p + 20]);
            e.uncompressed_size = get_u32(&data_[p + 24]);
            uint16_t name_len = get_u16(&data_[p + 28]);
            uint16_t extra_len = get_u16(&data_[p + 30]);
            uint16_t comment_len = get_u16(&data_[p + 32]);
            e.local_header_offset = get_u32(&data_[p + 42]);
            e.name.assign(reinterpret_cast<const char*>(&data_[p + 46]), name_len);
            entries_.push_back(e);
            names_.push_back(e.name);
            p += 46 + name_len + extra_len + comment_len;
        }
    }

    std::vector<uint8_t> read_entry(const RawEntry& e) const {
        size_t p = e.local_header_offset;
        if (p + 30 > data_.size() || get_u32(&data_[p]) != 0x04034b50) {
            throw std::runtime_error("ZIP 条目头损坏: " + e.name);
        }
        uint16_t name_len = get_u16(&data_[p + 26]);
        uint16_t extra_len = get_u16(&data_[p + 28]);
        size_t data_off = p + 30 + name_len + extra_len;
        if (data_off + e.compressed_size > data_.size()) {
            throw std::runtime_error("ZIP 条目数据越界: " + e.name);
        }
        const uint8_t* src = &data_[data_off];

        if (e.method == 0) {  // store
            return std::vector<uint8_t>(src, src + e.compressed_size);
        }
        if (e.method == 8) {  // deflate
            z_stream zs;
            std::memset(&zs, 0, sizeof(zs));
            zs.next_in = const_cast<Bytef*>(src);
            zs.avail_in = e.compressed_size;
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
                throw std::runtime_error("inflateInit2 失败: " + e.name);
            }
            std::vector<uint8_t> out(e.uncompressed_size);
            zs.next_out = out.data();
            zs.avail_out = e.uncompressed_size;
            int rc = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            if (rc != Z_STREAM_END && rc != Z_OK) {
                throw std::runtime_error("inflate 失败: " + e.name);
            }
            return out;
        }
        throw std::runtime_error("不支持的 ZIP 压缩方法 " +
                                 std::to_string(e.method) + ": " + e.name);
    }

    std::string path_;
    std::vector<uint8_t> data_;
    std::vector<RawEntry> entries_;
    std::vector<std::string> names_;
};

}  // namespace aoti_zip
