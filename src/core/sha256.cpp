#include "edgeflow/core/sha256.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace edgeflow {
namespace {
namespace fs = std::filesystem;

// FIPS 180-4 Section 4.2.2: SHA-256 的 64 轮常数, 前 64 个质数立方根的小数部分前 32 位
constexpr std::array<std::uint32_t, 64> kK = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

/**
 * 32 位无符号整数循环右移, 1 <= n < 32
 */
constexpr std::uint32_t Rotr(std::uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32 - n));
}

/**
 *
 */
constexpr std::uint32_t Ch(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
    return (x & y) ^ (~x & z);
}

constexpr std::uint32_t Maj(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
    return (x & y) ^ (x & z) ^ (y & z);
}

constexpr std::uint32_t BigSigma0(std::uint32_t x) noexcept {
    return Rotr(x, 2u) ^ Rotr(x, 13u) ^ Rotr(x, 22u);
}

constexpr std::uint32_t BigSigma1(std::uint32_t x) noexcept {
    return Rotr(x, 6u) ^ Rotr(x, 11u) ^ Rotr(x, 25u);
}

constexpr std::uint32_t SmallSigma0(std::uint32_t x) noexcept {
    return Rotr(x, 7u) ^ Rotr(x, 18u) ^ (x >> 3u);
}

constexpr std::uint32_t SmallSigma1(std::uint32_t x) noexcept {
    return Rotr(x, 17u) ^ Rotr(x, 19u) ^ (x >> 10u);
}

/**
 * 按大端序把 4 个字节拼成 uint32_t
 */
constexpr std::uint32_t LoadBigEndian32(const std::uint8_t* bytes) noexcept {
    return (static_cast<std::uint32_t>(bytes[0]) << 24u) |
           (static_cast<std::uint32_t>(bytes[1]) << 16u) |
           (static_cast<std::uint32_t>(bytes[2]) << 8u) |
           static_cast<std::uint32_t>(bytes[3]);
}

} // namespace

Sha256::Sha256() noexcept {
    Reset();
}

/**
 * 重置哈希器到 FIPS 180-4 初始状态, 支持同一实例复用
 */
void Sha256::Reset() noexcept {
    // FIPS 180-4 Section 5.3.3: 前 8 个质数平方根的小数部分前 32 位
    state_ = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    buffer_.fill(0);
    buffer_len_ = 0;
    total_bits_ = 0;
    finalized_ = false;
}

/**
 * 增量喂入一段连续字节
 */
void Sha256::Update(const void* data, std::size_t size) noexcept {
    if (finalized_ || data == nullptr || size == 0) {
        return;
    }
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    total_bits_ += static_cast<std::uint64_t>(size) * 8u;
    // 1. 若上次有未满 64 字节的残留数据, 优先凑满一个完整块
    if (buffer_len_ > 0) {
        const std::size_t need = kBlockBytes - buffer_len_;
        if (size < need) {
            std::memcpy(buffer_.data() + buffer_len_, bytes, size);
            buffer_len_ += size;
            return;
        }
        std::memcpy(buffer_.data() + buffer_len_, bytes, need);
        TransformBlock(buffer_.data());
        bytes += need;
        size -= need;
        buffer_len_ = 0;
    }
    // 2. 对齐的完整 64 字节块直接在输入缓冲区上压缩, 避免多余拷贝
    while (size >= kBlockBytes) {
        TransformBlock(bytes);
        bytes += kBlockBytes;
        size -= kBlockBytes;
    }
    // 3. 缓存末尾不足 64 字节的零头
    if (size > 0) {
        std::memcpy(buffer_.data(), bytes, size);
        buffer_len_ = size;
    }
}

std::array<std::uint8_t, Sha256::kDigestBytes> Sha256::Finalize() noexcept {
    if (!finalized_) {
        // 1. 先追加比特 '1'（即字节 0x80）；此时 buffer_len_ 范围从 [0, 63] 变为 [1, 64]
        buffer_[buffer_len_++] = 0x80u;
        // 2. 若剩余空间不足 8 字节存放 64 位总比特数（即 buffer_len_ > 56）, 先补 0 压缩当前块
        if (buffer_len_ > 56) {
            std::fill(buffer_.begin() + buffer_len_, buffer_.end(), std::uint8_t{ 0 });
            TransformBlock(buffer_.data());
            buffer_len_ = 0;
        }
        // 3. 将 [buffer_len_ .. 55] 填 0，并在末尾 [56 .. 63] 按大端序写入 64 位 total_bits_
        std::fill(buffer_.begin() + buffer_len_, buffer_.begin() + 56, std::uint8_t{ 0 });
        for (std::size_t i = 0; i < 8; ++i) {
            buffer_[56 + i] = static_cast<std::uint8_t>((total_bits_ >> ((7 - i) * 8)) & 0xffu);
        }
        TransformBlock(buffer_.data());
        // 清理敏感中间缓存并标记完成, 使多次 Finalize() 保持幂等
        buffer_.fill(0);
        buffer_len_ = 0;
        finalized_ = true;
    }
    // 4. 将 8 个 uint32_t 状态字按大端序拆解为 32 字节摘要
    std::array<std::uint8_t, kDigestBytes> digest{};
    for (std::size_t i = 0; i < state_.size(); ++i) {
        digest[i * 4 + 0] = static_cast<std::uint8_t>((state_[i] >> 24u) & 0xffu);
        digest[i * 4 + 1] = static_cast<std::uint8_t>((state_[i] >> 16u) & 0xffu);
        digest[i * 4 + 2] = static_cast<std::uint8_t>((state_[i] >> 8u) & 0xffu);
        digest[i * 4 + 3] = static_cast<std::uint8_t>(state_[i] & 0xffu);
    }
    return digest;
}

std::string Sha256::FinalizeHex() {
    constexpr char kHexDigits[] = "0123456789abcdef";
    const auto digest = Finalize();
    std::string hex(kDigestBytes * 2, '\0');
    for (std::size_t i = 0; i < kDigestBytes; ++i) {
        hex[i * 2 + 0] = kHexDigits[(digest[i] >> 4u) & 0x0fu];
        hex[i * 2 + 1] = kHexDigits[digest[i] & 0x0fu];
    }
    return hex;
}

void Sha256::TransformBlock(const std::uint8_t block[kBlockBytes]) noexcept {
    // 1. 构造消息调度表 w[0..63]
    std::uint32_t w[64];
    for (std::size_t i = 0; i < 16; ++i) {
        w[i] = LoadBigEndian32(block + i * 4);
    }
    for (std::size_t i = 16; i < 64; ++i) {
        w[i] = SmallSigma1(w[i - 2]) + w[i - 7] + SmallSigma0(w[i - 15]) + w[i - 16];
    }
    // 2. 初始化工作寄存器 a..h 并执行 64 轮压缩
    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t i = 0; i < 64; ++i) {
        const std::uint32_t t1 = h + BigSigma1(e) + Ch(e, f, g) + kK[i] + w[i];
        const std::uint32_t t2 = BigSigma0(a) + Maj(a, b, c);
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    // 3. 累加回哈希状态
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

/**
 * 计算 Sha256, 数据内容加载在内存中时调用
 */
std::string ComputeSha256Hex(const void* data, std::size_t size) {
    if (data == nullptr && size > 0) {
        return "";
    }
    Sha256 hasher;
    hasher.Update(data, size);
    return hasher.FinalizeHex();
}

/**
 * 计算 Sha256, 需要读取文件时使用
 */
Status ComputeFileSha256Hex(const std::string& path, std::string& out_hex) {
    if (path.empty()) {
        out_hex.clear();
        return Status::InvalidArgument("file path must not be empty");
    }
    try {
        const fs::path fs_path(path);
        std::error_code ec;
        // 1. 检查路径是否存在
        const bool exists = fs::exists(fs_path, ec);
        if (ec) {
            out_hex.clear();
            return Status::IoError("cannot stat file '" + path + "': " + ec.message());
        }
        if (!exists) {
            out_hex.clear();
            return Status::NotFound("file does not exist: " + path);
        }
        // 2. 检查是否为普通文件, 拦截 /tmp 等目录或设备节点
        const bool regular = fs::is_regular_file(fs_path, ec);
        if (ec) {
            out_hex.clear();
            return Status::IoError("cannot inspect file '" + path + "': " + ec.message());
        }
        if (!regular) {
            out_hex.clear();
            return Status::InvalidArgument("path is not a regular file: " + path);
        }
        // 3. 按 64 KiB 分块流式读取并更新 SHA-256
        std::ifstream in(fs_path, std::ios::binary);
        if (!in.is_open() || !in) {
            out_hex.clear();
            return Status::IoError("cannot open file: " + path);
        }
        Sha256 hasher;
        std::array<char, 65536> chunk{};
        while (in) {
            in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            const std::streamsize bytes_read = in.gcount();
            if (bytes_read > 0) {
                hasher.Update(chunk.data(), static_cast<std::size_t>(bytes_read));
            }
            if (in.bad() || (in.fail() && !in.eof())) {
                out_hex.clear();
                return Status::IoError("error while reading file: " + path);
            }
        }
        out_hex = hasher.FinalizeHex();
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        out_hex.clear();
        return Status::RuntimeError("out of memory");
    }
}

/**
 * 全部转为小写
 */
Status NormalizeSha256Hex(std::string_view input, std::string& out_lower_hex) {
    constexpr std::size_t kExpectedHexLen = Sha256::kDigestBytes * 2;
    if (input.size() != kExpectedHexLen) {
        out_lower_hex.clear();
        return Status::InvalidArgument("SHA-256 hex string must be exactly 64 characters");
    }
    // 先构造到局部变量, 保证调用方传入 NormalizeSha256Hex(s, s) 自引用时依然安全
    std::string normalized(kExpectedHexLen, '\0');
    for (std::size_t i = 0; i < kExpectedHexLen; ++i) {
        const char ch = input[i];
        if (ch >= '0' && ch <= '9') {
            normalized[i] = ch;
        } else if (ch >= 'a' && ch <= 'f') {
            normalized[i] = ch;
        } else if (ch >= 'A' && ch <= 'F') {
            normalized[i] = static_cast<char>(ch - 'A' + 'a');
        } else {
            out_lower_hex.clear();
            return Status::InvalidArgument("SHA-256 hex string contains non-hexadecimal character at index " + std::to_string(i));
        }
    }
    out_lower_hex = std::move(normalized);
    return Status::Ok();
}

} // namespace edgeflow