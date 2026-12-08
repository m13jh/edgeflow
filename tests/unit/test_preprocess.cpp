#include "edgeflow/metrics/preprocess_benchmark.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

// 轻量断言宏: Release 模式下也不会被 NDEBUG 屏蔽
#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

bool Near(float a, float b, float eps = 1e-4f) noexcept {
    return std::fabs(a - b) <= eps;
}

bool ByteNear(std::uint8_t actual, std::uint8_t expected, int tol = 1) noexcept {
    return std::abs(static_cast<int>(actual) - static_cast<int>(expected)) <= tol;
}

std::array<std::uint8_t, 3> ReadPixel(
    const edgeflow::Tensor& tensor,
    std::uint32_t x,
    std::uint32_t y
) noexcept {
    const auto& desc = tensor.Desc();
    const std::uint8_t* data = tensor.Data<std::uint8_t>();
    if (desc.fmt == edgeflow::TensorFormat::NHWC) {
        const std::uint32_t w = desc.dims[2];
        const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 3;
        return { data[off], data[off + 1], data[off + 2] };
    }
    const std::uint32_t h = desc.dims[2];
    const std::uint32_t w = desc.dims[3];
    const std::size_t plane = static_cast<std::size_t>(w) * h;
    const std::size_t off = static_cast<std::size_t>(y) * w + x;
    return { data[off], data[plane + off], data[2 * plane + off] };
}

/**
 * 1. 测试 PixelFormat 辅助函数与 FrameDesc 布局校验 (紧凑/对齐 stride/NV12 uv_offset/边界溢出)
 */
void TestFrameDescAndPixelFormat() {
    using namespace edgeflow;

    CHECK(std::string_view(PixelFormatName(PixelFormat::Unknown)) == "Unknown");
    CHECK(std::string_view(PixelFormatName(PixelFormat::RGB888)) == "RGB888");
    CHECK(std::string_view(PixelFormatName(PixelFormat::BGR888)) == "BGR888");
    CHECK(std::string_view(PixelFormatName(PixelFormat::RGBA8888)) == "RGBA8888");
    CHECK(std::string_view(PixelFormatName(PixelFormat::NV12)) == "NV12");

    CHECK(PixelFormatMinRowBytes(PixelFormat::Unknown, 10) == 0);
    CHECK(PixelFormatMinRowBytes(PixelFormat::RGB888, 0) == 0);
    CHECK(PixelFormatMinRowBytes(PixelFormat::RGB888, 10) == 30);
    CHECK(PixelFormatMinRowBytes(PixelFormat::BGR888, 10) == 30);
    CHECK(PixelFormatMinRowBytes(PixelFormat::RGBA8888, 10) == 40);
    CHECK(PixelFormatMinRowBytes(PixelFormat::NV12, 10) == 10);

    // 紧凑 RGB888 / 对齐步长 BGR888 / 紧凑 RGBA8888
    {
        FrameDesc rgb{ 10, 4, PixelFormat::RGB888, 0, 0 };
        CHECK(rgb.Validate().ok());
        CHECK(rgb.EffectiveStrideBytes() == 30);
        CHECK(rgb.EffectiveUvOffsetBytes() == 0);
        CHECK(rgb.RequiredByteSize() == 120);

        FrameDesc bgr_aligned{ 10, 4, PixelFormat::BGR888, 32, 0 };
        CHECK(bgr_aligned.Validate().ok());
        CHECK(bgr_aligned.EffectiveStrideBytes() == 32);
        CHECK(bgr_aligned.RequiredByteSize() == 128);

        FrameDesc rgba{ 8, 6, PixelFormat::RGBA8888, 0, 0 };
        CHECK(rgba.Validate().ok());
        CHECK(rgba.EffectiveStrideBytes() == 32);
        CHECK(rgba.RequiredByteSize() == 192);
    }

    // 紧凑 NV12 与模拟 MPP/RGA hstride 对齐的 NV12
    {
        FrameDesc compact_nv12{ 16, 8, PixelFormat::NV12, 0, 0 };
        CHECK(compact_nv12.Validate().ok());
        CHECK(compact_nv12.EffectiveStrideBytes() == 16);
        CHECK(compact_nv12.EffectiveUvOffsetBytes() == 128);
        CHECK(compact_nv12.RequiredByteSize() == 192);

        FrameDesc aligned_nv12{ 10, 6, PixelFormat::NV12, 16, 128 };
        CHECK(aligned_nv12.Validate().ok());
        CHECK(aligned_nv12.EffectiveStrideBytes() == 16);
        CHECK(aligned_nv12.EffectiveUvOffsetBytes() == 128);
        CHECK(aligned_nv12.RequiredByteSize() == 176);
    }

    // 非法描述拦截
    const auto check_invalid = [](const FrameDesc& desc) {
        CHECK(desc.Validate().code() == ErrorCode::InvalidArgument);
    };
    check_invalid({ 0, 4, PixelFormat::RGB888, 0, 0 });
    check_invalid({ 4, 0, PixelFormat::RGB888, 0, 0 });
    check_invalid({ 4, 4, PixelFormat::Unknown, 0, 0 });
    check_invalid({ 10, 4, PixelFormat::RGB888, 29, 0 });
    check_invalid({ 10, 4, PixelFormat::RGB888, 0, 120 });
    check_invalid({ 7, 4, PixelFormat::NV12, 0, 0 });
    check_invalid({ 8, 5, PixelFormat::NV12, 0, 0 });
    check_invalid({ 8, 4, PixelFormat::NV12, 8, 30 });
    check_invalid({ std::numeric_limits<std::uint32_t>::max(), 2, PixelFormat::RGB888, 0, 0 });
}

/**
 * 2. 测试 Frame 生命周期: AllocateHost / FromBytes / FromHostView / FromExternalHost 与移动语义
 */
void TestFrameLifecycleAndOwnership() {
    using namespace edgeflow;

    // 默认空帧安全状态
    Frame empty;
    CHECK(!empty.Validate().ok());
    CHECK(empty.Data() == nullptr);
    CHECK(empty.MutableData() == nullptr);
    CHECK(empty.UvData() == nullptr);
    CHECK(empty.SizeBytes() == 0);
    CHECK(empty.TimestampNs() == 0);
    CHECK(empty.DmaFd() == -1);
    CHECK(!empty.IsOwned());
    CHECK(!empty.IsWritable());

    // AllocateHost 清零分配与描述归一化
    Frame rgb_frame;
    CHECK(Frame::AllocateHost({ 4, 3, PixelFormat::RGB888, 0, 0 }, rgb_frame, 123456ULL).ok());
    CHECK(rgb_frame.Validate().ok());
    CHECK(rgb_frame.Desc().stride_bytes == 12);
    CHECK(rgb_frame.StrideBytes() == 12);
    CHECK(rgb_frame.SizeBytes() == 36);
    CHECK(rgb_frame.TimestampNs() == 123456ULL);
    CHECK(rgb_frame.IsOwned());
    CHECK(rgb_frame.IsWritable());
    CHECK(rgb_frame.UvData() == nullptr);
    CHECK(std::all_of(rgb_frame.Data(), rgb_frame.Data() + rgb_frame.SizeBytes(), [](std::uint8_t b) {
        return b == 0;
    }));

    // NV12 UV 平面指针验证
    Frame nv12_frame;
    CHECK(Frame::AllocateHost({ 10, 6, PixelFormat::NV12, 16, 128 }, nv12_frame).ok());
    CHECK(nv12_frame.Validate().ok());
    CHECK(nv12_frame.UvData() == nv12_frame.Data() + 128);
    CHECK(nv12_frame.MutableUvData() == nv12_frame.MutableData() + 128);

    // FromBytes 精确拷贝与强保证
    std::vector<std::uint8_t> pixels(36);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<std::uint8_t>(i + 1);
    }
    Frame copied;
    CHECK(Frame::FromBytes({ 4, 3, PixelFormat::RGB888, 0, 0 }, pixels.data(), pixels.size(), copied, 999ULL).ok());
    CHECK(copied.Data() != pixels.data());
    CHECK(std::memcmp(copied.Data(), pixels.data(), pixels.size()) == 0);

    const std::uint8_t* prev_ptr = copied.Data();
    CHECK(Frame::FromBytes({ 4, 3, PixelFormat::RGB888, 0, 0 }, nullptr, 36, copied).code() == ErrorCode::InvalidArgument);
    CHECK(Frame::FromBytes({ 4, 3, PixelFormat::RGB888, 0, 0 }, pixels.data(), 35, copied).code() == ErrorCode::InvalidArgument);
    CHECK(copied.Validate().ok());
    CHECK(copied.Data() == prev_ptr);

    // FromHostView 零拷贝只读视图
    std::vector<std::uint8_t> backing(256, 0x5A);
    Frame view;
    CHECK(Frame::FromHostView({ 16, 8, PixelFormat::NV12, 0, 0 }, backing.data(), backing.size(), view, 42ULL).ok());
    CHECK(view.Validate().ok());
    CHECK(!view.IsOwned());
    CHECK(!view.IsWritable());
    CHECK(view.Data() == backing.data());
    CHECK(view.MutableData() == nullptr);
    CHECK(view.UvData() == backing.data() + 128);
    CHECK(view.MutableUvData() == nullptr);
    CHECK(Frame::FromHostView({ 16, 8, PixelFormat::NV12, 0, 0 }, backing.data(), 191, view).code() == ErrorCode::InvalidArgument);

    // FromExternalHost 模拟 BufferPool 自定义释放器自动归还 + 移动语义
    int pool_returned_count = 0;
    std::vector<std::uint8_t> slot_buf(64, 0);
    {
        std::shared_ptr<void> pool_token(
            slot_buf.data(),
            [&pool_returned_count](void*) noexcept {
                ++pool_returned_count;
            }
        );
        Frame pooled;
        CHECK(
            Frame::FromExternalHost(
                { 4, 4, PixelFormat::RGBA8888, 0, 0 },
                slot_buf.data(),
                slot_buf.size(),
                std::move(pool_token),
                pooled,
                777ULL
            )
                .ok()
        );
        CHECK(pooled.IsOwned() && pooled.IsWritable());
        pooled.MutableData()[0] = 0xAB;
        CHECK(slot_buf[0] == 0xAB);

        Frame moved_ctor(std::move(pooled));
        CHECK(!pooled.Validate().ok() && !pooled.IsOwned() && pooled.DmaFd() == -1);
        CHECK(moved_ctor.Validate().ok() && moved_ctor.Data() == slot_buf.data());
        CHECK(pool_returned_count == 0);

        Frame moved_assign;
        moved_assign = std::move(moved_ctor);
        CHECK(!moved_ctor.Validate().ok());
        CHECK(moved_assign.Validate().ok() && moved_assign.TimestampNs() == 777ULL);
        CHECK(pool_returned_count == 0);
    }
    CHECK(pool_returned_count == 1);

    // FromExternalDmaBuf 封装、参数校验、所有权托管与移动语义 (离线不依赖真实设备节点)
    int dma_owner_released = 0;
    {
        std::shared_ptr<void> dma_owner(
            reinterpret_cast<void*>(0x1),
            [&dma_owner_released](void*) noexcept {
                ++dma_owner_released;
            }
        );
        Frame dma_frame;
        CHECK(
            Frame::FromExternalDmaBuf(
                { 16, 8, PixelFormat::NV12, 0, 0 },
                42,
                256,
                dma_owner,
                dma_frame,
                888ULL
            )
                .ok()
        );
        CHECK(dma_frame.Validate().ok());
        CHECK(dma_frame.GetMemoryType() == MemoryType::DmaBuf);
        CHECK(dma_frame.DmaFd() == 42);
        CHECK(dma_frame.SizeBytes() == 256);
        CHECK(dma_frame.StrideBytes() == 16);
        CHECK(dma_frame.TimestampNs() == 888ULL);
        CHECK(dma_frame.IsOwned());
        CHECK(!dma_frame.IsWritable());
        CHECK(dma_frame.Data() == nullptr);
        CHECK(dma_frame.MutableData() == nullptr);
        CHECK(dma_frame.UvData() == nullptr);
        CHECK(dma_frame.MutableUvData() == nullptr);

        // 非法 fd 或字节数不足时保持强异常安全, 不破坏已有对象
        CHECK(
            Frame::FromExternalDmaBuf({ 16, 8, PixelFormat::NV12, 0, 0 }, -1, 256, nullptr, dma_frame).code() ==
            ErrorCode::InvalidArgument
        );
        CHECK(
            Frame::FromExternalDmaBuf({ 16, 8, PixelFormat::NV12, 0, 0 }, 42, 191, nullptr, dma_frame).code() ==
            ErrorCode::InvalidArgument
        );
        CHECK(dma_frame.Validate().ok() && dma_frame.DmaFd() == 42 && dma_frame.SizeBytes() == 256);

        // CpuPreprocessor 直接面对 DmaBuf 帧必须明确返回 Unsupported
        CpuPreprocessor cpu;
        PreprocessConfig cfg;
        cfg.dst_width = 8;
        cfg.dst_height = 8;
        Tensor dummy_dst;
        CHECK(cpu.Run(dma_frame, cfg, dummy_dst).code() == ErrorCode::Unsupported);

        Frame moved_dma(std::move(dma_frame));
        CHECK(!dma_frame.Validate().ok() && dma_frame.DmaFd() == -1 && dma_frame.SizeBytes() == 0);
        CHECK(moved_dma.Validate().ok() && moved_dma.DmaFd() == 42 && moved_dma.SizeBytes() == 256);
        dma_owner.reset();
        CHECK(dma_owner_released == 0);
    }
    CHECK(dma_owner_released == 1);
}

/**
 * 3. 测试 PreprocessConfig、ComputeLetterboxInfo 与 MapDetectionsToOriginal 坐标反算
 */
void TestPreprocessConfigLetterboxAndBoxMapping() {
    using namespace edgeflow;

    CHECK(std::string_view(ResizeModeName(ResizeMode::Stretch)) == "stretch");
    CHECK(std::string_view(ResizeModeName(ResizeMode::Letterbox)) == "letterbox");

    // 配置与输出 TensorDesc 校验
    {
        PreprocessConfig cfg;
        cfg.dst_width = 640;
        cfg.dst_height = 480;
        cfg.dst_format = PixelFormat::RGB888;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.output_name = "images";
        TensorDesc desc;
        CHECK(cfg.BuildOutputTensorDesc(desc).ok());
        CHECK(desc.name == "images");
        CHECK(desc.dtype == DataType::UInt8);
        CHECK(desc.fmt == TensorFormat::NHWC);
        CHECK(desc.dims == (std::vector<std::uint32_t>{ 1, 480, 640, 3 }));

        cfg.dst_format = PixelFormat::BGR888;
        cfg.dst_layout = TensorFormat::NCHW;
        CHECK(cfg.BuildOutputTensorDesc(desc).ok());
        CHECK(desc.dims == (std::vector<std::uint32_t>{ 1, 3, 480, 640 }));

        cfg.dst_format = PixelFormat::NV12;
        CHECK(cfg.Validate().code() == ErrorCode::InvalidArgument);
        cfg.dst_format = PixelFormat::RGB888;
        cfg.dst_layout = TensorFormat::NC1HWC2;
        CHECK(cfg.Validate().code() == ErrorCode::InvalidArgument);
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.dst_width = 100000;
        cfg.dst_height = 100000;
        CHECK(cfg.Validate().code() == ErrorCode::InvalidArgument);
    }

    // Letterbox 宽图 / 竖图 / 非整除 / 极端细长图 / Stretch 几何计算
    PreprocessConfig cfg;
    cfg.dst_width = 640;
    cfg.dst_height = 640;
    cfg.resize_mode = ResizeMode::Letterbox;

    LetterboxInfo wide_info;
    CHECK(ComputeLetterboxInfo(1280, 720, cfg, wide_info).ok());
    CHECK(wide_info.resized_width == 640 && wide_info.resized_height == 360);
    CHECK(wide_info.pad_left == 0 && wide_info.pad_top == 140);
    CHECK(Near(wide_info.scale_x, 0.5f) && Near(wide_info.scale_y, 0.5f));

    LetterboxInfo tall_info;
    CHECK(ComputeLetterboxInfo(720, 1280, cfg, tall_info).ok());
    CHECK(tall_info.resized_width == 360 && tall_info.resized_height == 640);
    CHECK(tall_info.pad_left == 140 && tall_info.pad_top == 0);

    LetterboxInfo non_div_info;
    CHECK(ComputeLetterboxInfo(1000, 333, cfg, non_div_info).ok());
    CHECK(non_div_info.resized_width == 640 && non_div_info.resized_height == 213);
    CHECK(Near(non_div_info.scale_y, 213.0f / 333.0f));

    LetterboxInfo extreme_info;
    CHECK(ComputeLetterboxInfo(10000, 1, cfg, extreme_info).ok());
    CHECK(extreme_info.resized_width == 640 && extreme_info.resized_height == 1);
    CHECK(extreme_info.scale_y > 0.0f);

    // 坐标反算: 正常框 + 跨灰边裁剪 + 完全落灰边剔除
    std::vector<Detection> dets{
        Detection{ 5, 0.92f, 50.0f, 190.0f, 350.0f, 440.0f },
        Detection{ 0, 0.80f, -10.0f, 100.0f, 650.0f, 520.0f },
        Detection{ 2, 0.30f, 10.0f, 10.0f, 100.0f, 130.0f },
        Detection{ 2, 0.30f, 10.0f, 510.0f, 100.0f, 620.0f },
    };
    CHECK(MapDetectionsToOriginal(wide_info, dets).ok());
    CHECK(dets.size() == 2);
    if (dets.size() == 2) {
        CHECK(Near(dets[0].x1, 100.0f) && Near(dets[0].y1, 100.0f));
        CHECK(Near(dets[0].x2, 700.0f) && Near(dets[0].y2, 600.0f));
        CHECK(Near(dets[1].x1, 0.0f) && Near(dets[1].y1, 0.0f));
        CHECK(Near(dets[1].x2, 1280.0f) && Near(dets[1].y2, 720.0f));
    }

    // Stretch 坐标反算
    PreprocessConfig stretch_cfg;
    stretch_cfg.dst_width = 320;
    stretch_cfg.dst_height = 360;
    stretch_cfg.resize_mode = ResizeMode::Stretch;
    LetterboxInfo stretch_info;
    CHECK(ComputeLetterboxInfo(1280, 720, stretch_cfg, stretch_info).ok());
    std::vector<Detection> stretch_dets{ Detection{ 16, 0.88f, 40.0f, 90.0f, 160.0f, 270.0f } };
    CHECK(MapDetectionsToOriginal(stretch_info, stretch_dets).ok());
    CHECK(stretch_dets.size() == 1);
    if (stretch_dets.size() == 1) {
        CHECK(Near(stretch_dets[0].x1, 160.0f) && Near(stretch_dets[0].y1, 180.0f));
        CHECK(Near(stretch_dets[0].x2, 640.0f) && Near(stretch_dets[0].y2, 540.0f));
    }

    // NaN 坐标与非法 LetterboxInfo 强保证
    stretch_dets.push_back(Detection{ 1, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 10.0f, 10.0f });
    CHECK(MapDetectionsToOriginal(stretch_info, stretch_dets).code() == ErrorCode::InvalidArgument);
    CHECK(stretch_dets.size() == 2 && Near(stretch_dets[0].x1, 160.0f));

    LetterboxInfo bad_info = wide_info;
    bad_info.scale_x = 0.0f;
    CHECK(MapDetectionsToOriginal(bad_info, dets).code() == ErrorCode::InvalidArgument);
    CHECK(dets.size() == 2);
}

/**
 * 4. 测试 CpuPreprocessor 快路径、色彩转换 (BGR/RGBA/NV12)、NHWC/NCHW、Stretch/Letterbox 与缓冲复用
 */
void TestCpuPreprocessorEndToEnd() {
    using namespace edgeflow;

    std::unique_ptr<IPreprocessor> proc = std::make_unique<CpuPreprocessor>();
    CHECK(std::string_view(proc->Name()) == "cpu");

    // 4.1 同尺寸无损快路径 + 行尾对齐 stride 剥离
    {
        constexpr std::uint32_t kW = 4;
        constexpr std::uint32_t kH = 3;
        constexpr std::uint32_t kStride = 16;
        std::vector<std::uint8_t> padded(kH * kStride, 0xEE);
        std::vector<std::uint8_t> expected(kH * kW * 3);
        for (std::uint32_t y = 0; y < kH; ++y) {
            for (std::uint32_t x = 0; x < kW * 3; ++x) {
                const auto val = static_cast<std::uint8_t>(y * 40 + x + 1);
                padded[y * kStride + x] = val;
                expected[y * kW * 3 + x] = val;
            }
        }
        Frame src;
        CHECK(Frame::FromHostView({ kW, kH, PixelFormat::RGB888, kStride, 0 }, padded.data(), padded.size(), src).ok());

        PreprocessConfig cfg;
        cfg.dst_width = kW;
        cfg.dst_height = kH;
        cfg.dst_format = PixelFormat::RGB888;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.output_name = "images";

        Tensor dst;
        LetterboxInfo info;
        CHECK(proc->Run(src, cfg, dst, &info).ok());
        CHECK(dst.Desc().name == "images");
        CHECK(dst.SizeBytes() == expected.size());
        CHECK(std::memcmp(dst.Data<std::uint8_t>(), expected.data(), expected.size()) == 0);
        CHECK(info.pad_left == 0 && info.pad_top == 0);
    }

    // 4.2 BGR888 / RGBA8888 色彩转换与 NHWC / NCHW 布局
    {
        std::vector<std::uint8_t> bgr{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 };
        Frame bgr_frame;
        CHECK(Frame::FromHostView({ 2, 2, PixelFormat::BGR888, 0, 0 }, bgr.data(), bgr.size(), bgr_frame).ok());

        for (TensorFormat layout : { TensorFormat::NHWC, TensorFormat::NCHW }) {
            PreprocessConfig cfg;
            cfg.dst_width = 2;
            cfg.dst_height = 2;
            cfg.dst_format = PixelFormat::RGB888;
            cfg.dst_layout = layout;
            cfg.resize_mode = ResizeMode::Stretch;
            Tensor dst;
            CHECK(proc->Run(bgr_frame, cfg, dst).ok());
            CHECK((ReadPixel(dst, 0, 0) == std::array<std::uint8_t, 3>{ 30, 20, 10 }));
            CHECK((ReadPixel(dst, 1, 1) == std::array<std::uint8_t, 3>{ 120, 110, 100 }));
        }

        std::vector<std::uint8_t> rgba{ 11, 22, 33, 255, 44, 55, 66, 128, 77, 88, 99, 0, 111, 122, 133, 200 };
        Frame rgba_frame;
        CHECK(Frame::FromHostView({ 2, 2, PixelFormat::RGBA8888, 0, 0 }, rgba.data(), rgba.size(), rgba_frame).ok());

        PreprocessConfig cfg;
        cfg.dst_width = 2;
        cfg.dst_height = 2;
        cfg.dst_format = PixelFormat::BGR888;
        cfg.dst_layout = TensorFormat::NCHW;
        Tensor dst;
        CHECK(proc->Run(rgba_frame, cfg, dst).ok());
        CHECK((ReadPixel(dst, 0, 0) == std::array<std::uint8_t, 3>{ 33, 22, 11 }));
        CHECK((ReadPixel(dst, 1, 1) == std::array<std::uint8_t, 3>{ 133, 122, 111 }));
    }

    // 4.3 带对齐 stride 与 uv_offset_bytes 的 NV12 BT.601 标准 5 色向量 + 放大滚换行缓存
    {
        struct YuvCase {
            std::uint8_t y;
            std::uint8_t u;
            std::uint8_t v;
            std::array<std::uint8_t, 3> rgb;
        };
        const std::array<YuvCase, 5> cases = { {
            { 16, 128, 128, { 0, 0, 0 } },
            { 235, 128, 128, { 255, 255, 255 } },
            { 81, 90, 240, { 255, 0, 0 } },
            { 145, 54, 34, { 0, 255, 0 } },
            { 41, 240, 110, { 0, 0, 255 } },
        } };
        for (const auto& tc : cases) {
            Frame nv12;
            CHECK(Frame::AllocateHost({ 10, 6, PixelFormat::NV12, 16, 128 }, nv12).ok());
            for (std::uint32_t y = 0; y < 6; ++y) {
                std::memset(nv12.MutableData() + y * 16, tc.y, 10);
            }
            for (std::uint32_t y = 0; y < 3; ++y) {
                for (std::uint32_t x = 0; x < 10; x += 2) {
                    nv12.MutableUvData()[y * 16 + x] = tc.u;
                    nv12.MutableUvData()[y * 16 + x + 1] = tc.v;
                }
            }
            PreprocessConfig cfg;
            cfg.dst_width = 4;
            cfg.dst_height = 4;
            cfg.dst_format = PixelFormat::RGB888;
            cfg.resize_mode = ResizeMode::Stretch;
            Tensor dst;
            CHECK(proc->Run(nv12, cfg, dst).ok());
            const auto px = ReadPixel(dst, 2, 2);
            CHECK(ByteNear(px[0], tc.rgb[0], 2));
            CHECK(ByteNear(px[1], tc.rgb[1], 2));
            CHECK(ByteNear(px[2], tc.rgb[2], 2));
        }

        // 2x2 NV12 -> 6x6 BGR888 NCHW 放大路径
        Frame small_nv12;
        CHECK(Frame::AllocateHost({ 2, 2, PixelFormat::NV12, 0, 0 }, small_nv12).ok());
        std::memset(small_nv12.MutableData(), 81, 4);
        small_nv12.MutableUvData()[0] = 90;
        small_nv12.MutableUvData()[1] = 240;
        PreprocessConfig up_cfg;
        up_cfg.dst_width = 6;
        up_cfg.dst_height = 6;
        up_cfg.dst_format = PixelFormat::BGR888;
        up_cfg.dst_layout = TensorFormat::NCHW;
        up_cfg.resize_mode = ResizeMode::Stretch;
        Tensor up_dst;
        CHECK(proc->Run(small_nv12, up_cfg, up_dst).ok());
        const auto up_px = ReadPixel(up_dst, 3, 4);
        CHECK(ByteNear(up_px[0], 0, 2) && ByteNear(up_px[1], 0, 2) && ByteNear(up_px[2], 255, 2));
    }

    // 4.4 渐变双线性精度、1x1 极端缩放与宽图/竖图 Letterbox 灰边
    {
        std::vector<std::uint8_t> grad{ 0, 0, 0, 200, 200, 200, 0, 0, 0, 200, 200, 200 };
        Frame grad_frame;
        CHECK(Frame::FromHostView({ 2, 2, PixelFormat::RGB888, 0, 0 }, grad.data(), grad.size(), grad_frame).ok());
        PreprocessConfig cfg;
        cfg.dst_width = 4;
        cfg.dst_height = 2;
        cfg.resize_mode = ResizeMode::Stretch;
        Tensor dst;
        CHECK(proc->Run(grad_frame, cfg, dst).ok());
        CHECK(ReadPixel(dst, 0, 0)[0] == 0);
        CHECK(ReadPixel(dst, 1, 0)[0] == 50);
        CHECK(ReadPixel(dst, 2, 0)[0] == 150);
        CHECK(ReadPixel(dst, 3, 0)[0] == 200);

        std::array<std::uint8_t, 3> one_px{ 7, 88, 199 };
        Frame one_frame;
        CHECK(Frame::FromHostView({ 1, 1, PixelFormat::RGB888, 0, 0 }, one_px.data(), one_px.size(), one_frame).ok());
        cfg.dst_width = 3;
        cfg.dst_height = 3;
        CHECK(proc->Run(one_frame, cfg, dst).ok());
        CHECK(ReadPixel(dst, 0, 0) == one_px && ReadPixel(dst, 2, 2) == one_px);

        // 宽图 16x8 -> 8x8 Letterbox (上下灰边 114)
        Frame wide;
        CHECK(Frame::AllocateHost({ 16, 8, PixelFormat::RGB888, 0, 0 }, wide).ok());
        for (std::size_t i = 0; i < 16U * 8U; ++i) {
            wide.MutableData()[i * 3 + 0] = 20;
            wide.MutableData()[i * 3 + 1] = 210;
            wide.MutableData()[i * 3 + 2] = 40;
        }
        PreprocessConfig lb_cfg;
        lb_cfg.dst_width = 8;
        lb_cfg.dst_height = 8;
        lb_cfg.resize_mode = ResizeMode::Letterbox;
        lb_cfg.pad_value = { 114, 114, 114 };
        LetterboxInfo info;
        CHECK(proc->Run(wide, lb_cfg, dst, &info).ok());
        CHECK(info.pad_top == 2 && info.resized_height == 4);
        const std::array<std::uint8_t, 3> gray{ 114, 114, 114 };
        const std::array<std::uint8_t, 3> green{ 20, 210, 40 };
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                CHECK(ReadPixel(dst, x, y) == ((y >= 2 && y < 6) ? green : gray));
            }
        }

        // 竖图 8x16 -> 8x8 Letterbox 非对称填充值, 验证 NHWC & NCHW
        Frame tall;
        CHECK(Frame::AllocateHost({ 8, 16, PixelFormat::RGB888, 0, 0 }, tall).ok());
        for (std::size_t i = 0; i < 8U * 16U; ++i) {
            tall.MutableData()[i * 3 + 0] = 200;
            tall.MutableData()[i * 3 + 1] = 50;
            tall.MutableData()[i * 3 + 2] = 90;
        }
        const std::array<std::uint8_t, 3> custom_pad{ 10, 20, 30 };
        const std::array<std::uint8_t, 3> active_px{ 200, 50, 90 };
        lb_cfg.pad_value = custom_pad;
        for (TensorFormat layout : { TensorFormat::NHWC, TensorFormat::NCHW }) {
            lb_cfg.dst_layout = layout;
            CHECK(proc->Run(tall, lb_cfg, dst, &info).ok());
            CHECK(info.pad_left == 2 && info.resized_width == 4);
            for (std::uint32_t y = 0; y < 8; ++y) {
                for (std::uint32_t x = 0; x < 8; ++x) {
                    CHECK(ReadPixel(dst, x, y) == ((x >= 2 && x < 6) ? active_px : custom_pad));
                }
            }
        }
    }

    // 4.5 输出 Tensor 原地复用指针不变 + 错误路径强保证
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 12, 8, PixelFormat::RGB888, 0, 0 }, src).ok());
        PreprocessConfig cfg;
        cfg.dst_width = 6;
        cfg.dst_height = 6;
        cfg.output_name = "images";

        Tensor dst;
        LetterboxInfo info;
        CHECK(proc->Run(src, cfg, dst, &info).ok());
        const void* first_ptr = dst.RawData();
        CHECK(first_ptr != nullptr);
        for (int i = 0; i < 5; ++i) {
            CHECK(proc->Run(src, cfg, dst, &info).ok());
            CHECK(dst.RawData() == first_ptr);
        }

        // 错误调用不破坏已有 dst 与 info
        Frame empty_src;
        CHECK(proc->Run(empty_src, cfg, dst, &info).code() == ErrorCode::InvalidArgument);
        CHECK(dst.RawData() == first_ptr && info.src_width == 12);

        cfg.dst_width = 0;
        CHECK(proc->Run(src, cfg, dst, &info).code() == ErrorCode::InvalidArgument);
        CHECK(dst.RawData() == first_ptr && info.src_width == 12);
    }
}

/**
 * 5. 测试预处理压测引擎: ComputePixelError / RunSinglePreprocessBenchmark /
 *    ComputePreprocessComparison / PreprocessBenchmarkReport::to_json
 */
void TestPreprocessBenchmarkEngine() {
    using namespace edgeflow;

    // 5.1 ComputePixelError: 精准校验完全一致、内容区单点偏差、双边灰边污染、NCHW 布局与非法输入
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 32, 16, PixelFormat::RGB888, 0, 0 }, src).ok());
        for (std::size_t i = 0; i < 32U * 16U; ++i) {
            src.MutableData()[i * 3 + 0] = static_cast<std::uint8_t>((i * 7) & 0xff);
            src.MutableData()[i * 3 + 1] = static_cast<std::uint8_t>((i * 13) & 0xff);
            src.MutableData()[i * 3 + 2] = static_cast<std::uint8_t>((i * 19) & 0xff);
        }

        CpuPreprocessor cpu;
        for (TensorFormat layout : { TensorFormat::NHWC, TensorFormat::NCHW }) {
            PreprocessConfig cfg;
            cfg.dst_width = 16;
            cfg.dst_height = 16;
            cfg.dst_format = PixelFormat::RGB888;
            cfg.dst_layout = layout;
            cfg.resize_mode = ResizeMode::Letterbox;
            cfg.pad_value = { 10, 114, 220 };

            Tensor ref_dst;
            Tensor act_dst;
            LetterboxInfo ref_info{};
            LetterboxInfo act_info{};
            CHECK(cpu.Run(src, cfg, ref_dst, &ref_info).ok());
            CHECK(cpu.Run(src, cfg, act_dst, &act_info).ok());
            CHECK(ref_info.pad_top == 4 && ref_info.resized_height == 8);

            PixelErrorMetrics err;
            CHECK(ComputePixelError(act_dst, ref_dst, act_info, ref_info, cfg.pad_value, err).ok());
            CHECK(err.letterbox_match);
            CHECK(err.compared_bytes == 16U * 16U * 3U);
            CHECK(Near(static_cast<float>(err.mae), 0.0f));
            CHECK(err.max_diff == 0);
            CHECK(err.border_max_diff == 0);

            // 内容区 (x=8, y=8) 通道 1 扰动 +12, 边框仍为 0
            std::uint8_t* act_bytes = act_dst.MutableData<std::uint8_t>();
            const std::size_t plane = 16U * 16U;
            const std::size_t active_idx = (layout == TensorFormat::NHWC) ? ((8U * 16U + 8U) * 3U + 1U) : (plane + 8U * 16U + 8U);
            act_bytes[active_idx] = static_cast<std::uint8_t>(
                act_bytes[active_idx] <= 243 ? act_bytes[active_idx] + 12 : act_bytes[active_idx] - 12
            );
            CHECK(ComputePixelError(act_dst, ref_dst, act_info, ref_info, cfg.pad_value, err).ok());
            CHECK(err.max_diff == 12);
            CHECK(err.border_max_diff == 0);
            CHECK(std::fabs(err.mae - (12.0 / static_cast<double>(err.compared_bytes))) < 1e-9);

            // 同时把两边顶部边框像素 (0, 0) 通道 0 改为错误值, 验证即使 actual==reference 也能抓出 border_max_diff
            const std::size_t border_idx = 0;
            act_bytes[border_idx] = 25;
            ref_dst.MutableData<std::uint8_t>()[border_idx] = 25;
            CHECK(ComputePixelError(act_dst, ref_dst, act_info, ref_info, cfg.pad_value, err).ok());
            CHECK(err.border_max_diff == 15);

            // 几何信息不一致时 letterbox_match 必须为 false
            LetterboxInfo mismatched_info = act_info;
            mismatched_info.pad_top = 3;
            mismatched_info.resized_height = 9;
            CHECK(ComputePixelError(act_dst, ref_dst, mismatched_info, ref_info, cfg.pad_value, err).ok());
            CHECK(!err.letterbox_match);
        }

        // 非法张量拦截: 类型不是 UInt8 或尺寸不匹配
        Tensor f32_tensor;
        CHECK(Tensor::Allocate(TensorDesc{ "f", { 1, 16, 16, 3 }, DataType::Float32, TensorFormat::NHWC }, f32_tensor).ok());
        LetterboxInfo info{};
        PreprocessConfig cfg;
        cfg.dst_width = 16;
        cfg.dst_height = 16;
        CHECK(ComputeLetterboxInfo(32, 16, cfg, info).ok());
        PixelErrorMetrics err;
        CHECK(ComputePixelError(f32_tensor, f32_tensor, info, info, cfg.pad_value, err).code() == ErrorCode::InvalidArgument);
    }

    // 5.2 RunSinglePreprocessBenchmark: 计数、Tensor 原地复用、FD 零泄漏与中途失败传播
    {
        class CountingPreprocessor final : public IPreprocessor {
        public:
            explicit CountingPreprocessor(std::size_t fail_on_call = 0)
                : fail_on_call_(fail_on_call) {}

            const char* Name() const noexcept override {
                return "mock_cpu";
            }

            Status Run(const Frame& src, const PreprocessConfig& config, Tensor& dst, LetterboxInfo* out_info) override {
                ++calls_;
                if (fail_on_call_ != 0 && calls_ == fail_on_call_) {
                    return Status::RuntimeError("injected preprocess failure");
                }
                Status st = cpu_.Run(src, config, dst, out_info);
                if (st.ok()) {
                    const void* ptr = dst.RawData();
                    if (first_ptr_ == nullptr) {
                        first_ptr_ = ptr;
                    } else if (ptr != first_ptr_) {
                        pointer_changed_ = true;
                    }
                }
                return st;
            }

            std::size_t calls() const noexcept {
                return calls_;
            }
            bool pointer_changed() const noexcept {
                return pointer_changed_;
            }

        private:
            CpuPreprocessor cpu_;
            std::size_t fail_on_call_ = 0;
            std::size_t calls_ = 0;
            const void* first_ptr_ = nullptr;
            bool pointer_changed_ = false;
        };

        Frame src;
        CHECK(Frame::AllocateHost({ 64, 48, PixelFormat::RGB888, 0, 0 }, src).ok());
        PreprocessConfig cfg;
        cfg.dst_width = 32;
        cfg.dst_height = 32;
        cfg.resize_mode = ResizeMode::Letterbox;

        CountingPreprocessor counter;
        PreprocessBackendResult res;
        Tensor last_dst;
        LetterboxInfo info{};

        // timed_runs == 0 必须拦截
        CHECK(RunSinglePreprocessBenchmark(counter, src, cfg, 2, 0, res).code() == ErrorCode::InvalidArgument);
        CHECK(counter.calls() == 0);

        // 正常预热 2 + 正式 6 轮
        CHECK(RunSinglePreprocessBenchmark(counter, src, cfg, 2, 6, res, &last_dst, &info).ok());
        CHECK(counter.calls() == 8);
        CHECK(!counter.pointer_changed());
        CHECK(res.name == "mock_cpu");
        CHECK(res.latency.count == 6);
        CHECK(res.total_wall_ms > 0.0);
        CHECK(res.wall_throughput_fps > 0.0);
        CHECK(res.process_delta.open_fds_delta == 0);
        CHECK(last_dst.Validate().ok() && last_dst.SizeBytes() == 32U * 32U * 3U);
        CHECK(info.src_width == 64 && info.dst_width == 32);

        // 正式阶段中途报错必须向上传播且不污染原结果
        CountingPreprocessor failing(/*fail_on_call=*/4);
        PreprocessBackendResult untouched = res;
        CHECK(RunSinglePreprocessBenchmark(failing, src, cfg, 2, 5, untouched).code() == ErrorCode::RuntimeError);
        CHECK(failing.calls() == 4);
        CHECK(untouched.latency.count == 6);
    }

    // 5.3 ComputePreprocessComparison 与 PreprocessBenchmarkReport::to_json()
    {
        PreprocessBackendResult cpu_res;
        cpu_res.name = "cpu";
        cpu_res.total_wall_ms = 100.0;
        cpu_res.wall_throughput_fps = 100.0;
        cpu_res.latency.mean_ms = 10.0;
        cpu_res.latency.p50_ms = 9.0;
        cpu_res.process_delta.cpu_usage_pct = 98.5;

        PreprocessBackendResult rga_res;
        rga_res.name = "rga";
        rga_res.total_wall_ms = 10.0;
        rga_res.wall_throughput_fps = 1000.0;
        rga_res.latency.mean_ms = 1.0;
        rga_res.latency.p50_ms = 0.9;
        rga_res.process_delta.cpu_usage_pct = 12.5;
        rga_res.rga_runs = 200;
        rga_res.cpu_fallbacks = 0;

        PixelErrorMetrics err;
        err.mae = 0.42;
        err.max_diff = 2;
        err.border_max_diff = 0;
        err.compared_bytes = 1228800;
        err.letterbox_match = true;

        const PreprocessComparison cmp = ComputePreprocessComparison(cpu_res, rga_res, err);
        CHECK(Near(static_cast<float>(cmp.speedup_mean), 10.0f));
        CHECK(Near(static_cast<float>(cmp.speedup_p50), 10.0f));
        CHECK(Near(static_cast<float>(cmp.speedup_fps), 10.0f));
        CHECK(Near(static_cast<float>(cmp.cpu_usage_diff_pct), 86.0f));
        CHECK(cmp.pixel_error.max_diff == 2 && cmp.pixel_error.letterbox_match);

        // 零分母安全保护
        PreprocessBackendResult zero_rga = rga_res;
        zero_rga.latency.mean_ms = 0.0;
        zero_rga.latency.p50_ms = 0.0;
        PreprocessBackendResult zero_cpu = cpu_res;
        zero_cpu.wall_throughput_fps = 0.0;
        const PreprocessComparison zero_cmp = ComputePreprocessComparison(zero_cpu, zero_rga, err);
        CHECK(zero_cmp.speedup_mean == 0.0 && zero_cmp.speedup_p50 == 0.0 && zero_cmp.speedup_fps == 0.0);

        // 单后端 JSON（仅 CPU）不得输出 "rga" 或 "comparison"
        PreprocessBenchmarkReport report;
        report.options.requested_backends = "cpu";
        report.options.config.pad_value = { 114, 114, 114 };
        CHECK(ComputeLetterboxInfo(1920, 1080, report.options.config, report.geometry).ok());
        report.cpu = cpu_res;
        const std::string cpu_only_json = report.to_json();
        CHECK(cpu_only_json.find("\"cpu\":") != std::string::npos);
        CHECK(cpu_only_json.find("\"rga\":") == std::string::npos);
        CHECK(cpu_only_json.find("\"comparison\":") == std::string::npos);
        CHECK(cpu_only_json.find("\"pad_value\": [114, 114, 114]") != std::string::npos);

        // 双后端 JSON（CPU + RGA + comparison）
        report.options.requested_backends = "both";
        report.rga = rga_res;
        report.comparison = cmp;
        const std::string full_json = report.to_json();
        CHECK(full_json.find("\"cpu\":") != std::string::npos);
        CHECK(full_json.find("\"rga\":") != std::string::npos);
        CHECK(full_json.find("\"rga_runs\": 200") != std::string::npos);
        CHECK(full_json.find("\"cpu_fallbacks\": 0") != std::string::npos);
        CHECK(full_json.find("\"comparison\":") != std::string::npos);
        CHECK(full_json.find("\"letterbox_match\": true") != std::string::npos);
        CHECK(full_json.find("\"telemetry\":") != std::string::npos);
    }
}

} // namespace

int main() {
    TestFrameDescAndPixelFormat();
    TestFrameLifecycleAndOwnership();
    TestPreprocessConfigLetterboxAndBoxMapping();
    TestCpuPreprocessorEndToEnd();
    TestPreprocessBenchmarkEngine();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_preprocess_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " check(s) failed\n";
    return 1;
}
