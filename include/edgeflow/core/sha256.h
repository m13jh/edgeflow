#pragma once

#include "edgeflow/core/status.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace edgeflow {

class Sha256 {
public:
    static constexpr std::size_t kDigestBytes = 32;
    static constexpr std::size_t kBlockBytes = 64;

    Sha256() noexcept;
    // 重置哈希器到 FIPS 180-4 初始状态, 支持同一实例复用
    void Reset() noexcept;
    // 增量喂入一段连续字节
    void Update(const void* data, std::size_t size) noexcept;
    // 完成尾部填充并返回 32 字节二进制摘要
    std::array<std::uint8_t, kDigestBytes> Finalize() noexcept;
    // 完成尾部填充并返回 64 位小写十六进制摘要字符串
    std::string FinalizeHex();

private:
    void TransformBlock(const std::uint8_t block[kBlockBytes]) noexcept;
    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, kBlockBytes> buffer_{};
    std::size_t buffer_len_ = 0;
    std::uint64_t total_bits_ = 0;
    bool finalized_ = false;
};

// 计算内存缓冲区的 64 位小写十六进制 SHA-256
std::string ComputeSha256Hex(const void* data, std::size_t size);
// 按 64 KiB 分块流式计算磁盘普通文件的 SHA-256, 避免一次性分配大块内存
Status ComputeFileSha256Hex(const std::string& path, std::string& out_hex);
// 校验并规范化用户传入的期望 SHA-256 字符串
Status NormalizeSha256Hex(std::string_view input, std::string& out_lower_hex);

} // namespace edgeflow