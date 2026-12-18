#include "edgeflow/preprocess/rga_preprocessor.h"
#include "edgeflow/core/status.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <linux/dma-buf.h>
#include <memory>
#include <mutex>
#include <rga/im2d_buffer.h>
#include <rga/im2d_common.h>
#include <rga/im2d_single.h>
#include <rga/im2d_type.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <utility>

namespace edgeflow {
namespace {

// RAII 资源管理
class ScopedRgaHandle {
public:
    explicit ScopedRgaHandle(rga_buffer_handle_t handle) noexcept
        : handle_(handle) {}

    ~ScopedRgaHandle() {
        if (handle_ != 0) {
            releasebuffer_handle(handle_);
        }
    }

    ScopedRgaHandle(const ScopedRgaHandle&) = delete;
    ScopedRgaHandle& operator=(const ScopedRgaHandle&) = delete;
    ScopedRgaHandle(ScopedRgaHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, 0)) {}
    ScopedRgaHandle& operator=(ScopedRgaHandle&& other) noexcept {
        if (this != &other) {
            if (handle_ != 0) {
                releasebuffer_handle(handle_);
            }
            handle_ = std::exchange(other.handle_, 0);
        }
        return *this;
    }

    rga_buffer_handle_t Get() const noexcept {
        return handle_;
    }

private:
    rga_buffer_handle_t handle_;
};

bool CanUseRga(const Frame& src, const PreprocessConfig& config, const LetterboxInfo& info) {
    // 输入输出缩放大于 2 像素, 小于 8192 像素, 缩放倍数 不超过 16 倍
    const auto valid_axis = [](std::uint32_t input, std::uint32_t resized, std::uint32_t output) {
        return input >= 2 && input <= 8192 && output >= 2 && output <= 8192 &&
               resized >= 2 && resized * 16 >= input && resized <= input * 16;
    };
    // RGA2_PRO 双线性缩放不支持一轴缩小同时另一轴放大 (例如 100x60 -> 64x64 Stretch),
    // 驱动层 imcheck_t 不会拦截而是在 improcess 阶段报错并刷屏日志, 因此在前置校验直接转交 CPU
    const bool mixed_scale_direction =
        (src.Width() > info.resized_width && src.Height() < info.resized_height) ||
        (src.Width() < info.resized_width && src.Height() > info.resized_height);
    // 必须是 NHWC, 因为 RGA 输出是交替排列的
    // 如果需要 NCHW, 就交给 CpuPreprocessor 处理
    // RGA 要求 4 字节对齐, 所以输出图像 config.dst_width * 3 % 4 != 0
    if (config.dst_layout != TensorFormat::NHWC ||
        !valid_axis(src.Width(), info.resized_width, config.dst_width) ||
        !valid_axis(src.Height(), info.resized_height, config.dst_height) ||
        mixed_scale_direction ||
        (config.dst_width * 3) % 4 != 0 || src.SizeBytes() > INT_MAX ||
        (src.GetMemoryType() != MemoryType::Host && src.GetMemoryType() != MemoryType::DmaBuf)) {
        return false;
    }
    // 输入图像, 填充后也要满足 4 字节对齐
    const auto stride = src.StrideBytes();
    if (stride % 4 != 0) {
        return false;
    }
    switch (src.Format()) {
    case PixelFormat::RGB888:
    case PixelFormat::BGR888:
        // RGA 以像素为单位
        return stride % 3 == 0;
    case PixelFormat::RGBA8888:
        return true;
    case PixelFormat::NV12: {
        const auto offset = src.Desc().EffectiveUvOffsetBytes();
        // 判断 UV 平面是否从一个完整行的起始位置开始
        // 判断 Y 平面的存储高度是不是偶数
        return offset % stride == 0 && (offset / stride) % 2 == 0;
    }
    default:
        return false;
    }
}

int RgaFormat(PixelFormat format) {
    switch (format) {
    case PixelFormat::RGB888:
        return RK_FORMAT_RGB_888;
    case PixelFormat::BGR888:
        return RK_FORMAT_BGR_888;
    case PixelFormat::RGBA8888:
        return RK_FORMAT_RGBA_8888;
    case PixelFormat::NV12:
        return RK_FORMAT_YCbCr_420_SP;
    default:
        return RK_FORMAT_UNKNOWN;
    }
}

// 调用 RGA 完成填充
IM_STATUS FillBorders(rga_buffer_t dst, im_rect content, const PreprocessConfig& config) {
    im_rect borders[4]{};
    int count = 0;
    // content 图像有效的内容
    const int right = content.x + content.width;
    const int bottom = content.y + content.height;
    // 计算 4 个要填充的矩形框
    if (content.x > 0) {
        borders[count++] = { 0, 0, content.x, dst.height };
    }
    if (right < dst.width) {
        borders[count++] = { right, 0, dst.width - right, dst.height };
    }
    if (content.y > 0) {
        borders[count++] = { 0, 0, dst.width, content.y };
    }
    if (bottom < dst.height) {
        borders[count++] = { 0, bottom, dst.width, dst.height - bottom };
    }
    if (count == 0) {
        return IM_STATUS_SUCCESS;
    }
    const auto& pad = config.pad_value;
    // imfillArray 接收 0xAABBGGRR，pad_value 按目标通道顺序排列。
    const int red = config.dst_format == PixelFormat::RGB888 ? 0 : 2;
    const auto color = 0xff000000u | (pad[2 - red] << 16) | (pad[1] << 8) | pad[red];
    return imfillArray(dst, borders, count, color);
}

Status RunRga(const Frame& src, const PreprocessConfig& config, const LetterboxInfo& info, Tensor& dst) {
    // RK3576 双路 1080p NV12 DMA -> 224 Letterbox (上补 49 行) 实测偶发像素错位
    // 仅此组合串行提交 RGA, 不改变几何, 不回退 CPU, 分类 Stretch 与 640 检测仍并行
    static std::mutex nv12_letterbox_mutex;
    std::unique_lock<std::mutex> lock(nv12_letterbox_mutex, std::defer_lock);
    if (src.GetMemoryType() == MemoryType::DmaBuf && dst.GetMemoryType() == MemoryType::DmaBuf &&
        src.Format() == PixelFormat::NV12 && src.Width() == 1920 && src.Height() == 1080 &&
        config.dst_width == 224 && config.dst_height == 224 && info.pad_top == 49) {
        lock.lock();
    }
    const int bytes = static_cast<int>(src.SizeBytes());
    ScopedRgaHandle input(
        src.GetMemoryType() == MemoryType::DmaBuf
            ? importbuffer_fd(src.DmaFd(), bytes)                                    // DmaBuf 内存
            : importbuffer_virtualaddr(const_cast<std::uint8_t*>(src.Data()), bytes) // Host 内存
    );
    if (!input.Get()) {
        return Status::Unsupported("RGA input import failed");
    }
    // 当前 EdgeFlow 的输出 Tensor 使用 Host 内存, 所以直接使用
    const auto dst_bytes = static_cast<int>(dst.SizeBytes());
    ScopedRgaHandle output(
        dst.GetMemoryType() == MemoryType::DmaBuf
            ? importbuffer_fd(dst.DmaFd(), dst_bytes)
            : importbuffer_virtualaddr(dst.RawMutableData(), dst_bytes)
    );
    if (!output.Get()) {
        return Status::Unsupported("RGA output import failed");
    }
    const bool nv12 = src.Format() == PixelFormat::NV12;
    // RGA 按像素处理, 多少像素
    const int wstride = src.StrideBytes() / PixelFormatMinRowBytes(src.Format(), 1);
    // UV 可能会有行填充, 计算高度
    const int hstride = nv12 ? src.Desc().EffectiveUvOffsetBytes() / src.StrideBytes() : src.Height();
    // 封装图像描述
    auto src_buf = wrapbuffer_handle(input.Get(), src.Width(), src.Height(), RgaFormat(src.Format()), wstride, hstride);
    auto dst_buf = wrapbuffer_handle(output.Get(), config.dst_width, config.dst_height, RgaFormat(config.dst_format));
    if (nv12) {
        // UV 进行色彩转换
        imsetColorSpace(&src_buf, IM_YUV_TO_RGB_BT601_LIMIT);
    }
    // 源矩阵和目标矩阵
    const im_rect srect{ 0, 0, src_buf.width, src_buf.height };
    const im_rect drect{
        static_cast<int>(info.pad_left), static_cast<int>(info.pad_top), static_cast<int>(info.resized_width), static_cast<int>(info.resized_height)
    };
    if (imcheck_t(src_buf, dst_buf, {}, srect, drect, {}, IM_SYNC) != IM_STATUS_NOERROR) {
        return Status::Unsupported("RGA imcheck failed");
    }
    // Letterbox 模式要进行填充
    if (config.resize_mode == ResizeMode::Letterbox && FillBorders(dst_buf, drect, config) != IM_STATUS_SUCCESS) {
        return Status::Unsupported("RGA border fill failed");
    }
    im_opt_t options{};
    // 双线性插值
    options.interp = IM_INTERP(IM_INTERP_LINEAR, IM_INTERP_LINEAR);
    // 进行缩放
    if (improcess(src_buf, dst_buf, {}, srect, drect, {}, -1, nullptr, &options, IM_SYNC) != IM_STATUS_SUCCESS) {
        return Status::Unsupported("RGA improcess failed");
    }
    return Status::Ok();
}

// 同步 CPU 缓存和 DmaBuf 内存
bool SyncRead(int fd, std::uint64_t phase) {
    dma_buf_sync request{ DMA_BUF_SYNC_READ | phase };
    int result;
    do {
        result = ioctl(fd, DMA_BUF_IOCTL_SYNC, &request);
    } while (result < 0 && (errno == EINTR || errno == EAGAIN));
    return result == 0;
}

Status RunCpu(const Frame& src, const PreprocessConfig& config, Tensor& dst, LetterboxInfo* info) {
    CpuPreprocessor cpu;
    if (src.GetMemoryType() == MemoryType::Host) {
        return cpu.Run(src, config, dst, info);
    }
    // 输入图像是 DMA-BUF 类型, 那么 Frame 可能只保存了一个文件描述符
    // CPU 不能直接通过 fd 访问像素数据, 因此需要使用 mmap 将这块 DMA-BUF 内存映射到当前进程的虚拟地址空间
    const int fd = src.DmaFd();
    const auto bytes = src.Desc().RequiredByteSize();
    // 内存映射
    void* data = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) {
        return Status::IoError("Cannot map DMA-BUF for CPU fallback");
    }
    bool reading = false;
    auto cleanup = [&](void* addr) {
        if (reading) {
            SyncRead(fd, DMA_BUF_SYNC_END);
        }
        munmap(addr, bytes);
    };
    // RAII 用完自动结束内存映射
    std::unique_ptr<void, decltype(cleanup)> mapping(data, cleanup);
    Frame view;
    Status status = Frame::FromHostView(src.Desc(), data, bytes, view, src.TimestampNs());
    if (!status.ok()) {
        return status;
    }
    reading = SyncRead(fd, DMA_BUF_SYNC_START);
    if (!reading) {
        return Status::IoError("DMA-BUF read sync start failed");
    }
    status = cpu.Run(view, config, dst, info);
    if (!SyncRead(fd, DMA_BUF_SYNC_END)) {
        return Status::IoError("DMA-BUF read sync end failed");
    }
    reading = false;
    return status;
}

} // namespace

Status RgaPreprocessor::Run(
    const Frame& src,
    const PreprocessConfig& config,
    Tensor& dst,
    LetterboxInfo* out_info
) {
    Status status = src.Validate();
    if (!status.ok()) {
        return status;
    }
    LetterboxInfo info;
    status = ComputeLetterboxInfo(src.Width(), src.Height(), config, info);
    if (!status.ok()) {
        return status;
    }
    // rga 失败策略
    auto fallback = [&](Status reason, Tensor& target) {
        // DMA 目标不能静默回退, 调用方应显式改用 Host 后重试
        if (!options_.allow_cpu_fallback || target.GetMemoryType() == MemoryType::DmaBuf) {
            return reason;
        }
        cpu_fallbacks_.fetch_add(1, std::memory_order_relaxed);
        return RunCpu(src, config, target, &info);
    };
    if (CanUseRga(src, config, info)) {
        Tensor allocated;
        TensorDesc desc;
        status = config.BuildOutputTensorDesc(desc);
        if (!status.ok()) {
            return status;
        }
        // 判断内存是否可复用, 而不用删除了重新申请
        const bool reuse = CanReuseOutput(dst, desc);
        // 当使用 DmaBuf 封装 Tensor 时, 会有 RGA 和 Tensor 都使用 DmaBuf
        // 防止 RGA 对同一块内存原地又读又写
        if (
            dst.GetMemoryType() == MemoryType::DmaBuf &&
            (!reuse || dst.DmaFd() == src.DmaFd())
        ) {
            return Status::InvalidArgument("DMA-BUF destination mismatches model or aliases source");
        }
        if (!reuse) {
            status = Tensor::AllocateUninitialized(std::move(desc), allocated);
            if (!status.ok()) {
                return status;
            }
        }
        Tensor& target = reuse ? dst : allocated;
        status = RunRga(src, config, info, target);
        if (status.ok()) {
            rga_runs_.fetch_add(1, std::memory_order_relaxed);
        } else {
            // 复用已经分配的输出，CPU 会覆盖整张图，包括可能已填充的边框。
            status = fallback(std::move(status), target);
        }
        if (status.ok() && !reuse) {
            dst = std::move(allocated);
        }
    } else {
        status = fallback(Status::Unsupported("Frame or layout does not meet RGA constraints"), dst);
    }
    // out_info 为是否需要缩放几何信息, YOLO 需要, MobileNet 不需要
    if (status.ok() && out_info) {
        *out_info = info;
    }
    return status;
}

} // namespace edgeflow