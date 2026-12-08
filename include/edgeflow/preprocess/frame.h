#pragma once

#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace edgeflow {

// 像素格式
enum class PixelFormat {
    Unknown = 0,
    RGB888,   // R8 G8 B8
    BGR888,   // B8 G8 R8
    RGBA8888, // R8 G8 B8 A8
    NV12,     // Y U V
};

// 布局描述
struct FrameDesc {
    std::uint32_t width = 0;                   // 宽度（像素）
    std::uint32_t height = 0;                  // 高度（像素）
    PixelFormat format = PixelFormat::Unknown; // 像素格式
    // 填 0 表示紧凑无填充, 按 MinRowBytes 算, 填非 0 时表示行尾有对齐填充, 比如 RGA/V4L2 常见的 16 字节对齐, 必须 >= MinRowBytes
    std::uint32_t stride_bytes = 0; // 单行字节步长
    // // 仅 NV12 使用, UV 平面起始偏移, 0 表示 stride_bytes * height
    std::uint32_t uv_offset_bytes = 0;

    // 把 stride_bytes == 0 展开为 MinRowBytes, 若显式传入值 < MinRowBytes 返回 0
    std::size_t EffectiveStrideBytes() const noexcept;
    // 仅 NV12 有效
    std::size_t EffectiveUvOffsetBytes() const noexcept;
    // RGB/BGR/RGBA: stride * height; NV12: uv_offset + stride * (height / 2)
    std::size_t RequiredByteSize() const noexcept;
    Status Validate() const;
};

// 像素格式名称
const char* PixelFormatName(PixelFormat fmt) noexcept;

// 最小行字节数
// RGB888 / BGR888: width * 3
// RGBA8888: width * 4
// NV12：width, (Y 平面一行 width 字节；UV 平面是交错存储的 U, V, U, V...，每行也是 width 字节，只是行数减半为 height / 2)
std::size_t PixelFormatMinRowBytes(PixelFormat fmt, std::uint32_t width) noexcept;

class Frame {
public:
    Frame() = default;
    ~Frame() = default;
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;

    // 移动构造
    Frame(Frame&& other) noexcept
        : desc_(std::move(other.desc_)),
          memory_type_(std::exchange(other.memory_type_, MemoryType::Host)),
          timestamp_ns_(std::exchange(other.timestamp_ns_, 0)),
          dma_fd_(std::exchange(other.dma_fd_, -1)),
          byte_size_(std::exchange(other.byte_size_, 0)),
          mutable_data_(std::exchange(other.mutable_data_, nullptr)),
          const_data_(std::exchange(other.const_data_, nullptr)),
          owner_(std::move(other.owner_)) {
        other.desc_ = {};
    }

    // 移动赋值
    Frame& operator=(Frame&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        desc_ = std::move(other.desc_);
        memory_type_ = std::exchange(other.memory_type_, MemoryType::Host);
        timestamp_ns_ = std::exchange(other.timestamp_ns_, 0);
        dma_fd_ = std::exchange(other.dma_fd_, -1);
        byte_size_ = std::exchange(other.byte_size_, 0);
        mutable_data_ = std::exchange(other.mutable_data_, nullptr);
        const_data_ = std::exchange(other.const_data_, nullptr);
        owner_ = std::move(other.owner_);
        other.desc_ = {};
        return *this;
    }

    Status Validate() const;
    // 只分配内存, 不需要外部数据
    static Status AllocateHost(
        FrameDesc desc,
        Frame& out,
        std::uint64_t timestamp_ns = 0
    );

    // 分配内存, 并且复制外部数据
    static Status FromBytes(
        FrameDesc desc,
        const void* src,
        std::size_t byte_size,
        Frame& out,
        std::uint64_t timestamp_ns = 0
    );

    // 构造只读零拷贝 Host 视图
    static Status FromHostView(
        FrameDesc desc,
        const void* data,
        std::size_t byte_size,
        Frame& out,
        std::uint64_t timestamp_ns = 0
    );

    // 封装外部可写 Host 缓冲与可选所有权句柄, 供 BufferPool 自定义释放器自动归还槽位
    static Status FromExternalHost(
        FrameDesc desc,
        void* data,
        std::size_t byte_size,
        std::shared_ptr<void> owner,
        Frame& out,
        std::uint64_t timestamp_ns = 0
    );

    static Status FromExternalDmaBuf(
        FrameDesc desc,
        int fd,
        std::size_t byte_size,
        std::shared_ptr<void> owner,
        Frame& out,
        std::uint64_t timestamp_ns = 0
    );

    const FrameDesc& Desc() const noexcept {
        return desc_;
    }

    std::uint32_t Width() const noexcept {
        return desc_.width;
    }

    std::uint32_t Height() const noexcept {
        return desc_.height;
    }

    PixelFormat Format() const noexcept {
        return desc_.format;
    }

    std::size_t StrideBytes() const noexcept {
        return desc_.EffectiveStrideBytes();
    }

    MemoryType GetMemoryType() const noexcept {
        return memory_type_;
    }

    std::uint64_t TimestampNs() const noexcept {
        return timestamp_ns_;
    }

    void SetTimestampNs(std::uint64_t timestamp_ns) noexcept {
        timestamp_ns_ = timestamp_ns;
    }

    int DmaFd() const noexcept {
        return dma_fd_;
    }

    std::size_t SizeBytes() const noexcept;

    bool IsOwned() const noexcept {
        return owner_ != nullptr;
    }

    bool IsWritable() const noexcept {
        return mutable_data_ != nullptr && HasValidHostStorage();
    }

    const std::uint8_t* Data() const noexcept {
        return HasValidHostStorage() ? static_cast<const std::uint8_t*>(const_data_) : nullptr;
    }

    std::uint8_t* MutableData() noexcept {
        return IsWritable() ? static_cast<std::uint8_t*>(mutable_data_) : nullptr;
    }

    // 返回 NV12 的 UV 平面起始只读指针; 非 NV12 或非法帧返回 nullptr
    const std::uint8_t* UvData() const noexcept;

    // 返回 NV12 的 UV 平面起始可写指针; 非 NV12、只读视图或非法帧返回 nullptr
    std::uint8_t* MutableUvData() noexcept;

private:
    static Status NormalizeDesc(FrameDesc& desc, std::size_t& required_bytes);
    bool HasValidHostStorage() const noexcept;
    bool HasValidDmaStorage() const noexcept;

    FrameDesc desc_;
    MemoryType memory_type_ = MemoryType::Host;
    std::uint64_t timestamp_ns_ = 0;
    int dma_fd_ = -1;
    std::size_t byte_size_ = 0; // 缓冲区大小
    void* mutable_data_ = nullptr;
    const void* const_data_ = nullptr;
    std::shared_ptr<void> owner_;
};

} // namespace edgeflow