#include "edgeflow/preprocess/frame.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>

namespace edgeflow {
namespace {

bool MulOverflow(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return false;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        return true;
    }
    out = a * b;
    return false;
}

bool AddOverflow(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return true;
    }
    out = a + b;
    return false;
}

/**
 * 分配 Host 内存
 */
std::shared_ptr<void> AllocateHostBuffer(std::size_t bytes, bool zero_init) {
    std::uint8_t* raw = zero_init ? new std::uint8_t[bytes]{} : new std::uint8_t[bytes];
    return std::shared_ptr<void>(raw, [](void* ptr) {
        delete[] static_cast<std::uint8_t*>(ptr);
    });
}

} // namespace

const char* PixelFormatName(PixelFormat fmt) noexcept {
    switch (fmt) {
    case PixelFormat::RGB888:
        return "RGB888";
    case PixelFormat::BGR888:
        return "BGR888";
    case PixelFormat::RGBA8888:
        return "RGBA8888";
    case PixelFormat::NV12:
        return "NV12";
    default:
        return "Unknown";
    }
}

/**
 * 计算一行最少需要多少字节
 */
std::size_t PixelFormatMinRowBytes(PixelFormat fmt, std::uint32_t width) noexcept {
    if (width == 0) {
        return 0;
    }
    std::size_t factor = 0;
    switch (fmt) {
    case PixelFormat::RGB888:
    case PixelFormat::BGR888:
        factor = 3;
        break;
    case PixelFormat::RGBA8888:
        factor = 4;
        break;
    case PixelFormat::NV12:
        factor = 1;
        break;
    default:
        return 0;
    }
    std::size_t row_bytes = 0;
    if (MulOverflow(static_cast<std::size_t>(width), factor, row_bytes)) {
        return 0;
    }
    return row_bytes;
}

/**
 * 对齐后一行的字节数
 */
std::size_t FrameDesc::EffectiveStrideBytes() const noexcept {
    const std::size_t min_row = PixelFormatMinRowBytes(format, width);
    if (min_row == 0) {
        return 0;
    }
    // stride_bytes 为填充后每行的字节数, 为 0 表示不填充
    if (stride_bytes == 0) {
        return min_row;
    }
    if (static_cast<std::size_t>(stride_bytes) < min_row) {
        return 0;
    }
    return static_cast<std::size_t>(stride_bytes);
}

/**
 * 计算 UV 黑白区域字节数
 */
std::size_t FrameDesc::EffectiveUvOffsetBytes() const noexcept {
    // 宽高为偶数, 且高不为 0
    if (format != PixelFormat::NV12 || height == 0 || (width % 2) != 0 || (height % 2) != 0) {
        return 0;
    }
    const std::size_t stride = EffectiveStrideBytes();
    if (stride == 0) {
        return 0;
    }
    std::size_t y_bytes = 0;
    if (MulOverflow(stride, static_cast<std::size_t>(height), y_bytes)) {
        return 0;
    }
    if (uv_offset_bytes == 0) {
        return y_bytes;
    }
    if (static_cast<std::size_t>(uv_offset_bytes) < y_bytes) {
        return 0;
    }
    return static_cast<std::size_t>(uv_offset_bytes);
}

/**
 * 计算图像字节数
 */
std::size_t FrameDesc::RequiredByteSize() const noexcept {
    if (width == 0 || height == 0 || format == PixelFormat::Unknown) {
        return 0;
    }
    const std::size_t stride = EffectiveStrideBytes();
    if (stride == 0) {
        return 0;
    }
    if (format == PixelFormat::NV12) {
        const std::size_t uv_offset = EffectiveUvOffsetBytes();
        if (uv_offset == 0) {
            return 0;
        }
        std::size_t uv_bytes = 0;
        // UV 平面为色彩, 大小为 stride * height / 2
        if (MulOverflow(stride, static_cast<std::size_t>(height / 2), uv_bytes)) {
            return 0;
        }
        std::size_t total = 0;
        if (AddOverflow(uv_offset, uv_bytes, total)) {
            return 0;
        }
        return total;
    }
    if (uv_offset_bytes != 0) {
        return 0;
    }
    std::size_t total = 0;
    if (MulOverflow(stride, static_cast<std::size_t>(height), total)) {
        return 0;
    }
    return total;
}

Status FrameDesc::Validate() const {
    if (width == 0 || height == 0) {
        return Status::InvalidArgument("Frame width and height must be non-zero");
    }
    if (format == PixelFormat::Unknown) {
        return Status::InvalidArgument("Frame pixel format must not be Unknown");
    }
    const std::size_t min_row = PixelFormatMinRowBytes(format, width);
    if (min_row == 0 || min_row > std::numeric_limits<std::uint32_t>::max()) {
        return Status::InvalidArgument("Frame row byte size overflow");
    }
    if (stride_bytes != 0 && static_cast<std::size_t>(stride_bytes) < min_row) {
        return Status::InvalidArgument("Frame stride_bytes is smaller than minimum row size");
    }
    if (format == PixelFormat::NV12) {
        if ((width % 2) != 0 || (height % 2) != 0) {
            return Status::InvalidArgument("NV12 frame width and height must be even");
        }
        const std::size_t stride = EffectiveStrideBytes();
        std::size_t y_bytes = 0;
        if (MulOverflow(stride, static_cast<std::size_t>(height), y_bytes) || y_bytes > std::numeric_limits<std::uint32_t>::max()) {
            return Status::InvalidArgument("NV12 Y plane byte size overflow");
        }
        if (uv_offset_bytes != 0 && static_cast<std::size_t>(uv_offset_bytes) < y_bytes) {
            return Status::InvalidArgument("NV12 uv_offset_bytes overlaps Y plane");
        }
    } else if (uv_offset_bytes != 0) {
        return Status::InvalidArgument("uv_offset_bytes is only valid for NV12 frames");
    }
    if (RequiredByteSize() == 0) {
        return Status::InvalidArgument("Frame total byte size overflow");
    }
    return Status::Ok();
}

/**
 * 计算回填 stride_bytes 和 uv_offset_bytes, 调用方只填 width 等常规变量
 */
Status Frame::NormalizeDesc(FrameDesc& desc, std::size_t& required_bytes) {
    Status status = desc.Validate();
    if (!status.ok()) {
        return status;
    }
    // 计算 stride 和 vu_offset
    const std::size_t stride = desc.EffectiveStrideBytes();
    if (stride == 0 || stride > std::numeric_limits<std::uint32_t>::max()) {
        return Status::InvalidArgument("Frame stride_bytes overflow");
    }
    desc.stride_bytes = static_cast<std::uint32_t>(stride);
    if (desc.format == PixelFormat::NV12) {
        const std::size_t uv_offset = desc.EffectiveUvOffsetBytes();
        if (uv_offset == 0 || uv_offset > std::numeric_limits<std::uint32_t>::max()) {
            return Status::InvalidArgument("NV12 uv_offset_bytes overflow");
        }
        desc.uv_offset_bytes = static_cast<std::uint32_t>(uv_offset);
    }
    required_bytes = desc.RequiredByteSize();
    if (required_bytes == 0) {
        return Status::InvalidArgument("Invalid frame byte size");
    }
    return Status::Ok();
}

/**
 * 判断是否有合法的存储空间
 */
bool Frame::HasValidHostStorage() const noexcept {
    if (memory_type_ != MemoryType::Host || const_data_ == nullptr || dma_fd_ != -1) {
        return false;
    }
    if (mutable_data_ != nullptr && mutable_data_ != const_data_) {
        return false;
    }
    const std::size_t required = desc_.RequiredByteSize();
    // 缓冲区大小 >= 图像字节数
    return required != 0 && byte_size_ >= required;
}

/**
 * 判断是否有合法的存储空间
 */
bool Frame::HasValidDmaStorage() const noexcept {
    const std::size_t required = desc_.RequiredByteSize();
    if (memory_type_ != MemoryType::DmaBuf || required == 0 || byte_size_ < required || dma_fd_ < 0) {
        return false;
    }
    return true;
}

Status Frame::Validate() const {
    Status status = desc_.Validate();
    if (!status.ok()) {
        return status;
    }
    if (memory_type_ == MemoryType::DmaBuf) {
        if (!HasValidDmaStorage()) {
            return Status::InvalidArgument("Invalid DMA-BUF fd or insufficient byte size");
        }
        return Status::Ok();
    } else if (memory_type_ == MemoryType::Host) {
        if (!HasValidHostStorage()) {
            return Status::InvalidArgument("Frame host storage is null or smaller than required size");
        }
    } else {
        return Status::Unsupported("Only Host and DmaBuf frame memory is currently supported");
    }
    return Status::Ok();
}

Status Frame::AllocateHost(
    FrameDesc desc,
    Frame& out,
    std::uint64_t timestamp_ns
) {
    std::size_t required_bytes = 0;
    Status status = NormalizeDesc(desc, required_bytes);
    if (!status.ok()) {
        return status;
    }
    try {
        Frame tmp;
        tmp.owner_ = AllocateHostBuffer(required_bytes, /*zero_init=*/true);
        tmp.desc_ = desc;
        tmp.memory_type_ = MemoryType::Host;
        tmp.timestamp_ns_ = timestamp_ns;
        tmp.dma_fd_ = -1;
        tmp.byte_size_ = required_bytes;
        tmp.mutable_data_ = tmp.owner_.get();
        tmp.const_data_ = tmp.owner_.get();
        out = std::move(tmp);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

Status Frame::FromBytes(
    FrameDesc desc,
    const void* src,
    std::size_t byte_size,
    Frame& out,
    std::uint64_t timestamp_ns
) {
    std::size_t required_bytes = 0;
    Status status = NormalizeDesc(desc, required_bytes);
    if (!status.ok()) {
        return status;
    }
    if (src == nullptr || byte_size != required_bytes) {
        return Status::InvalidArgument("Invalid frame source pointer or byte size");
    }
    try {
        Frame tmp;
        tmp.owner_ = AllocateHostBuffer(required_bytes, /*zero_init=*/false);
        std::memcpy(tmp.owner_.get(), src, required_bytes);
        tmp.desc_ = desc;
        tmp.memory_type_ = MemoryType::Host;
        tmp.timestamp_ns_ = timestamp_ns;
        tmp.dma_fd_ = -1;
        tmp.byte_size_ = required_bytes;
        tmp.mutable_data_ = tmp.owner_.get();
        tmp.const_data_ = tmp.owner_.get();
        out = std::move(tmp);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

Status Frame::FromHostView(
    FrameDesc desc,
    const void* data,
    std::size_t byte_size,
    Frame& out,
    std::uint64_t timestamp_ns
) {
    std::size_t required_bytes = 0;
    Status status = NormalizeDesc(desc, required_bytes);
    if (!status.ok()) {
        return status;
    }
    // 数据存在 data 里面, data 大小要 >= required_bytes 才存的下
    if (data == nullptr || byte_size < required_bytes) {
        return Status::InvalidArgument("Invalid frame view pointer or insufficient byte size");
    }
    Frame tmp;
    tmp.desc_ = desc;
    tmp.memory_type_ = MemoryType::Host;
    tmp.timestamp_ns_ = timestamp_ns;
    tmp.dma_fd_ = -1;
    tmp.byte_size_ = byte_size;
    tmp.mutable_data_ = nullptr; // 只读 mutable_data 为 nullptr
    tmp.const_data_ = data;
    out = std::move(tmp);
    return Status::Ok();
}

/**
 * 把外部已经分配好的 CPU 内存直接包装成一个 Frame 对象, 不拷贝像素数据
 */
Status Frame::FromExternalHost(
    FrameDesc desc,
    void* data,
    std::size_t byte_size,
    std::shared_ptr<void> owner,
    Frame& out,
    std::uint64_t timestamp_ns
) {
    std::size_t required_bytes = 0;
    Status status = NormalizeDesc(desc, required_bytes);
    if (!status.ok()) {
        return status;
    }
    if (data == nullptr || byte_size < required_bytes) {
        return Status::InvalidArgument("Invalid external frame pointer or insufficient byte size");
    }
    Frame tmp;
    tmp.desc_ = desc;
    tmp.memory_type_ = MemoryType::Host;
    tmp.timestamp_ns_ = timestamp_ns;
    tmp.dma_fd_ = -1;
    tmp.byte_size_ = byte_size;
    tmp.mutable_data_ = data;
    tmp.const_data_ = data;
    tmp.owner_ = std::move(owner);
    out = std::move(tmp);
    return Status::Ok();
}

/**
 * DmaBuf 内存包装为 Frame
 */
Status Frame::FromExternalDmaBuf(
    FrameDesc desc,
    int fd,
    std::size_t byte_size,
    std::shared_ptr<void> owner,
    Frame& out,
    std::uint64_t timestamp_ns
) {
    std::size_t required_bytes = 0;
    Status status = NormalizeDesc(desc, required_bytes);
    if (!status.ok()) {
        return status;
    }
    if (fd < 0 || byte_size < required_bytes) {
        return Status::InvalidArgument("Invalid DMA-BUF fd or insufficient byte size");
    }
    Frame tmp;
    tmp.desc_ = desc;
    tmp.memory_type_ = MemoryType::DmaBuf;
    tmp.timestamp_ns_ = timestamp_ns;
    tmp.dma_fd_ = fd;
    tmp.byte_size_ = byte_size;
    tmp.owner_ = std::move(owner);
    out = std::move(tmp);
    return Status::Ok();
}

/**
 * 获取只读 UV 平面起始地址
 */
const std::uint8_t* Frame::UvData() const noexcept {
    if (desc_.format != PixelFormat::NV12 || !HasValidHostStorage()) {
        return nullptr;
    }
    const std::size_t uv_offset = desc_.EffectiveUvOffsetBytes();
    if (uv_offset == 0 || uv_offset >= byte_size_) {
        return nullptr;
    }
    return static_cast<const std::uint8_t*>(const_data_) + uv_offset;
}

/**
 * 获取可读可写 UV 平面起始地址
 */
std::uint8_t* Frame::MutableUvData() noexcept {
    if (desc_.format != PixelFormat::NV12 || !IsWritable()) {
        return nullptr;
    }
    const std::size_t uv_offset = desc_.EffectiveUvOffsetBytes();
    if (uv_offset == 0 || uv_offset >= byte_size_) {
        return nullptr;
    }
    return static_cast<std::uint8_t*>(mutable_data_) + uv_offset;
}

std::size_t Frame::SizeBytes() const noexcept {
    if (memory_type_ == MemoryType::Host) {
        return const_data_ != nullptr ? byte_size_ : 0;
    } else if (memory_type_ == MemoryType::DmaBuf) {
        return dma_fd_ >= 0 ? byte_size_ : 0;
    }
    return 0;
}

} // namespace edgeflow