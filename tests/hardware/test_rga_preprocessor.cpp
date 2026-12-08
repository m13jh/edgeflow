#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/status.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"
#include "edgeflow/preprocess/rga_preprocessor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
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

bool HasBoardRga() noexcept {
    return ::access("/dev/rga", R_OK | W_OK) == 0;
}

bool HasBoardDmaHeap() noexcept {
    return ::access(edgeflow::DmaBufAllocator::kDefaultHeapPath, R_OK | W_OK) == 0;
}

/**
 * 刷新 Linux 内核 CONFIG_SPLIT_RSS_COUNTING 的线程本地 RSS 缓存 (task->rss_stat -> mm->rss_stat)
 */
void FlushKernelRssCounters() noexcept {
    const long page_size_raw = ::sysconf(_SC_PAGESIZE);
    const std::size_t page_size = (page_size_raw > 0) ? static_cast<std::size_t>(page_size_raw) : 4096U;
    void* page = ::mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) {
        return;
    }
    *static_cast<volatile std::uint8_t*>(page) = 1;
    (void)::munmap(page, page_size);
}

edgeflow::Status CollectSyncedProcessSample(edgeflow::ProcessSample& out) {
    FlushKernelRssCounters();
    return edgeflow::ProcessProbe::CollectSelf(out);
}

edgeflow::Status CollectBaselineProcessSample(edgeflow::ProcessSample& out) {
    edgeflow::ProcessSample warmup{};
    const edgeflow::Status status = edgeflow::ProcessProbe::CollectSelf(warmup);
    if (!status.ok()) {
        return status;
    }
    return CollectSyncedProcessSample(out);
}

struct DiffMetrics {
    double mae = 0.0;
    int max_diff = 0;
    int border_max_diff = 0;
    bool comparable = false;
};

std::array<std::uint8_t, 3> ReadNhwcPixel(
    const edgeflow::Tensor& tensor,
    std::uint32_t x,
    std::uint32_t y
) noexcept {
    const std::uint32_t w = tensor.Desc().dims[2];
    const auto* data = tensor.Data<std::uint8_t>();
    const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 3;
    return { data[off], data[off + 1], data[off + 2] };
}

DiffMetrics CompareOutputs(
    const edgeflow::Tensor& actual,
    const edgeflow::Tensor& expected,
    const edgeflow::LetterboxInfo& info,
    const std::array<std::uint8_t, 3>& pad_value
) noexcept {
    DiffMetrics out{};
    if (actual.Desc().dims != expected.Desc().dims ||
        actual.Desc().dtype != expected.Desc().dtype ||
        actual.Desc().fmt != expected.Desc().fmt ||
        actual.SizeBytes() != expected.SizeBytes() ||
        actual.Data<std::uint8_t>() == nullptr ||
        expected.Data<std::uint8_t>() == nullptr) {
        return out;
    }
    const auto* a = actual.Data<std::uint8_t>();
    const auto* b = expected.Data<std::uint8_t>();
    const std::size_t total_bytes = actual.SizeBytes();
    std::uint64_t sum_abs = 0;
    for (std::size_t i = 0; i < total_bytes; ++i) {
        const int diff = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        sum_abs += static_cast<std::uint64_t>(diff);
        out.max_diff = std::max(out.max_diff, diff);
    }
    out.mae = total_bytes > 0 ? static_cast<double>(sum_abs) / static_cast<double>(total_bytes) : 0.0;

    if (actual.Desc().fmt == edgeflow::TensorFormat::NHWC) {
        for (std::uint32_t y = 0; y < info.dst_height; ++y) {
            for (std::uint32_t x = 0; x < info.dst_width; ++x) {
                const bool in_content =
                    x >= info.pad_left && x < info.pad_left + info.resized_width &&
                    y >= info.pad_top && y < info.pad_top + info.resized_height;
                if (in_content) {
                    continue;
                }
                const auto px = ReadNhwcPixel(actual, x, y);
                for (std::size_t c = 0; c < 3; ++c) {
                    const int diff = std::abs(static_cast<int>(px[c]) - static_cast<int>(pad_value[c]));
                    out.border_max_diff = std::max(out.border_max_diff, diff);
                }
            }
        }
    }
    out.comparable = true;
    return out;
}

/**
 * 生成平滑二维渐变图像，便于量化对比双线性缩放与色彩转换精度；
 * 若 stride 存在行尾填充，则填入 0xEE 脏字节以验证硬件不会越界读入 padding
 */
void FillSmoothTestPattern(edgeflow::Frame& frame) noexcept {
    using namespace edgeflow;
    const std::uint32_t w = frame.Width();
    const std::uint32_t h = frame.Height();
    const std::size_t stride = frame.StrideBytes();
    std::uint8_t* data = frame.MutableData();
    if (data == nullptr) {
        return;
    }

    if (frame.Format() == PixelFormat::NV12) {
        std::memset(data, 0xEE, frame.SizeBytes());
        std::uint8_t* uv = frame.MutableUvData();
        for (std::uint32_t y = 0; y < h; ++y) {
            std::uint8_t* y_row = data + static_cast<std::size_t>(y) * stride;
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::uint32_t val = 24U + ((x * 180U) / std::max(1U, w - 1)) / 2U +
                                          ((y * 180U) / std::max(1U, h - 1)) / 2U;
                y_row[x] = static_cast<std::uint8_t>(std::clamp(val, 16U, 235U));
            }
        }
        for (std::uint32_t y = 0; y < h / 2; ++y) {
            std::uint8_t* uv_row = uv + static_cast<std::size_t>(y) * stride;
            for (std::uint32_t x = 0; x < w; x += 2) {
                const std::uint32_t u = 48U + (x * 160U) / std::max(1U, w - 1);
                const std::uint32_t v = 48U + (y * 160U) / std::max(1U, (h / 2) - 1);
                uv_row[x] = static_cast<std::uint8_t>(std::clamp(u, 16U, 240U));
                uv_row[x + 1] = static_cast<std::uint8_t>(std::clamp(v, 16U, 240U));
            }
        }
        return;
    }

    std::memset(data, 0xEE, frame.SizeBytes());
    for (std::uint32_t y = 0; y < h; ++y) {
        std::uint8_t* row = data + static_cast<std::size_t>(y) * stride;
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::uint8_t r = static_cast<std::uint8_t>((x * 255U) / std::max(1U, w - 1));
            const std::uint8_t g = static_cast<std::uint8_t>((y * 255U) / std::max(1U, h - 1));
            const std::uint8_t b = static_cast<std::uint8_t>(((x + y) * 127U) / std::max(1U, w + h - 2));
            if (frame.Format() == PixelFormat::RGB888) {
                row[x * 3 + 0] = r;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = b;
            } else if (frame.Format() == PixelFormat::BGR888) {
                row[x * 3 + 0] = b;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = r;
            } else if (frame.Format() == PixelFormat::RGBA8888) {
                row[x * 4 + 0] = r;
                row[x * 4 + 1] = g;
                row[x * 4 + 2] = b;
                row[x * 4 + 3] = 255;
            }
        }
    }
}

void RunStrictAccuracyCase(
    const char* label,
    const edgeflow::FrameDesc& src_desc,
    const edgeflow::PreprocessConfig& cfg,
    double max_allowed_mae,
    int max_allowed_diff
) {
    using namespace edgeflow;

    Frame src;
    CHECK(Frame::AllocateHost(src_desc, src).ok());
    FillSmoothTestPattern(src);

    CpuPreprocessor cpu;
    RgaPreprocessor rga(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/false });
    CHECK(std::string_view(rga.Name()) == "rga");

    Tensor cpu_dst;
    Tensor rga_dst;
    LetterboxInfo cpu_info{};
    LetterboxInfo rga_info{};

    const Status cpu_st = cpu.Run(src, cfg, cpu_dst, &cpu_info);
    CHECK(cpu_st.ok());
    const Status rga_st = rga.Run(src, cfg, rga_dst, &rga_info);
    if (!rga_st.ok()) {
        std::cerr << "[FAIL] " << label << ": RGA Run failed: " << rga_st.message() << '\n';
    }
    CHECK(rga_st.ok());

    const RgaPreprocessorStats stats = rga.Stats();
    CHECK(stats.rga_runs == 1);
    CHECK(stats.cpu_fallbacks == 0);
    if (!cpu_st.ok() || !rga_st.ok()) {
        return;
    }

    CHECK(rga_info.src_width == cpu_info.src_width && rga_info.src_height == cpu_info.src_height);
    CHECK(rga_info.resized_width == cpu_info.resized_width && rga_info.resized_height == cpu_info.resized_height);
    CHECK(rga_info.pad_left == cpu_info.pad_left && rga_info.pad_top == cpu_info.pad_top);

    const DiffMetrics diff = CompareOutputs(rga_dst, cpu_dst, rga_info, cfg.pad_value);
    std::cout << "[INFO] RGA vs CPU [" << label << "]: "
              << std::fixed << std::setprecision(3)
              << "MAE=" << diff.mae
              << ", max_diff=" << diff.max_diff
              << ", border_max_diff=" << diff.border_max_diff << '\n';
    CHECK(diff.comparable);
    CHECK(diff.border_max_diff == 0);
    CHECK(diff.mae <= max_allowed_mae);
    CHECK(diff.max_diff <= max_allowed_diff);
}

/**
 * 1. 严格 RGA 硬件路径精度对照 (allow_cpu_fallback = false):
 *    覆盖 RGB/BGR/RGBA/NV12、Stretch/Letterbox、非对称 pad_value 通道顺序、
 *    对齐 stride、上/下采样、Tensor 原地复用与非法输入保护
 */
void TestRgaAccuracyAgainstCpuStrict() {
    using namespace edgeflow;

    // 1.1 典型分辨率 RGB888 -> RGB888 (Stretch & Letterbox)
    {
        PreprocessConfig cfg;
        cfg.dst_width = 640;
        cfg.dst_height = 640;
        cfg.dst_format = PixelFormat::RGB888;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.resize_mode = ResizeMode::Letterbox;
        cfg.pad_value = { 114, 114, 114 };
        cfg.output_name = "images";
        RunStrictAccuracyCase("RGB888 1920x1080->640x640 letterbox", { 1920, 1080, PixelFormat::RGB888, 0, 0 }, cfg, 1.5, 4);

        cfg.dst_width = 224;
        cfg.dst_height = 224;
        cfg.resize_mode = ResizeMode::Stretch;
        RunStrictAccuracyCase("RGB888 1280x720->224x224 stretch", { 1280, 720, PixelFormat::RGB888, 0, 0 }, cfg, 1.5, 4);
    }

    // 1.2 非对称 pad_value 验证 RGB888 与 BGR888 的 imfillArray 通道字节序 (横图上下边 + 竖图左右边)
    {
        PreprocessConfig cfg;
        cfg.dst_width = 64;
        cfg.dst_height = 64;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.resize_mode = ResizeMode::Letterbox;
        cfg.pad_value = { 10, 120, 230 };

        cfg.dst_format = PixelFormat::RGB888;
        RunStrictAccuracyCase("RGB888 wide->64x64 asymmetric pad RGB", { 128, 64, PixelFormat::RGB888, 0, 0 }, cfg, 1.5, 4);
        RunStrictAccuracyCase("RGB888 tall->64x64 asymmetric pad RGB", { 64, 128, PixelFormat::RGB888, 0, 0 }, cfg, 1.5, 4);

        cfg.dst_format = PixelFormat::BGR888;
        RunStrictAccuracyCase("RGB888 wide->64x64 asymmetric pad BGR", { 128, 64, PixelFormat::RGB888, 0, 0 }, cfg, 1.5, 4);
        RunStrictAccuracyCase("BGR888 tall->64x64 asymmetric pad BGR", { 64, 128, PixelFormat::BGR888, 0, 0 }, cfg, 1.5, 4);
    }

    // 1.3 BGR888 / RGBA8888 / 上采样 / 行对齐 stride 含尾部脏字节
    {
        PreprocessConfig cfg;
        cfg.dst_width = 320;
        cfg.dst_height = 320;
        cfg.dst_format = PixelFormat::RGB888;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.resize_mode = ResizeMode::Stretch;
        RunStrictAccuracyCase("BGR888 640x480->320x320 RGB stretch", { 640, 480, PixelFormat::BGR888, 0, 0 }, cfg, 1.5, 4);
        RunStrictAccuracyCase("RGBA8888 640x480->320x320 RGB stretch", { 640, 480, PixelFormat::RGBA8888, 0, 0 }, cfg, 1.5, 4);

        cfg.dst_format = PixelFormat::BGR888;
        cfg.resize_mode = ResizeMode::Letterbox;
        cfg.pad_value = { 17, 89, 203 };
        RunStrictAccuracyCase("RGBA8888 160x120->320x320 BGR upscale", { 160, 120, PixelFormat::RGBA8888, 0, 0 }, cfg, 1.5, 4);

        // 带行尾对齐填充的 RGB888 (width=120 -> min_row=360, stride=384=128*3) 和 RGBA8888
        cfg.dst_width = 64;
        cfg.dst_height = 64;
        cfg.dst_format = PixelFormat::RGB888;
        cfg.resize_mode = ResizeMode::Stretch;
        RunStrictAccuracyCase("RGB888 aligned stride=384->64x64", { 120, 80, PixelFormat::RGB888, 384, 0 }, cfg, 1.5, 4);
        RunStrictAccuracyCase("RGBA8888 aligned stride=448->64x64", { 100, 80, PixelFormat::RGBA8888, 448, 0 }, cfg, 1.5, 4);
    }

    // 1.4 NV12 -> RGB888 & BGR888 (BT.601 Limited Range 色域对齐)
    {
        PreprocessConfig cfg;
        cfg.dst_width = 320;
        cfg.dst_height = 320;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.resize_mode = ResizeMode::Letterbox;
        cfg.pad_value = { 114, 114, 114 };

        cfg.dst_format = PixelFormat::RGB888;
        RunStrictAccuracyCase("NV12 640x480->320x320 RGB letterbox", { 640, 480, PixelFormat::NV12, 0, 0 }, cfg, 2.5, 8);

        cfg.dst_format = PixelFormat::BGR888;
        cfg.resize_mode = ResizeMode::Stretch;
        RunStrictAccuracyCase("NV12 1280x720->320x320 BGR stretch", { 1280, 720, PixelFormat::NV12, 0, 0 }, cfg, 2.5, 8);
    }

    // 1.5 输出 Tensor 原地复用指针不变 + 非法参数强保证
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 128, 96, PixelFormat::RGB888, 0, 0 }, src).ok());
        FillSmoothTestPattern(src);

        PreprocessConfig cfg;
        cfg.dst_width = 64;
        cfg.dst_height = 64;
        cfg.dst_format = PixelFormat::RGB888;
        cfg.dst_layout = TensorFormat::NHWC;
        cfg.resize_mode = ResizeMode::Letterbox;
        cfg.output_name = "images";

        RgaPreprocessor rga(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/false });
        Tensor dst;
        LetterboxInfo info{};
        CHECK(rga.Run(src, cfg, dst, &info).ok());
        const void* const first_ptr = dst.RawData();
        CHECK(first_ptr != nullptr);
        CHECK(rga.Stats().rga_runs == 1);

        for (int i = 0; i < 4; ++i) {
            CHECK(rga.Run(src, cfg, dst, &info).ok());
            CHECK(dst.RawData() == first_ptr);
        }
        CHECK(rga.Stats().rga_runs == 5);
        CHECK(rga.Stats().cpu_fallbacks == 0);

        // 非法输入不得污染现有 dst、info 与统计计数
        Frame empty;
        CHECK(rga.Run(empty, cfg, dst, &info).code() == ErrorCode::InvalidArgument);
        CHECK(dst.RawData() == first_ptr && info.src_width == 128);
        CHECK(rga.Stats().rga_runs == 5 && rga.Stats().cpu_fallbacks == 0);
    }
}

/**
 * 2. DMA-BUF 输入直通 RGA (importbuffer_fd) + BufferPool 生命周期自动归还验证
 */
void TestRgaDmaBufDirectPath() {
    using namespace edgeflow;

    if (!HasBoardDmaHeap()) {
        std::cout << "[SKIP] DMA heap unavailable; skipped RGA DMA-BUF direct path test\n";
        return;
    }

    BufferPoolConfig pool_cfg;
    pool_cfg.backend = BufferBackend::DmaBuf;
    pool_cfg.max_slots = 4;
    pool_cfg.max_bytes = 8 * 1024 * 1024;
    pool_cfg.map_dma_buf = true;

    BufferPool pool;
    CHECK(BufferPool::Create(pool_cfg, pool).ok());

    const auto run_dmabuf_case = [&](const char* label, const FrameDesc& desc, const PreprocessConfig& cfg) {
        Frame host_src;
        CHECK(Frame::AllocateHost(desc, host_src).ok());
        FillSmoothTestPattern(host_src);

        RgaPreprocessor rga(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/false });
        Tensor host_rga_dst;
        LetterboxInfo host_info{};
        CHECK(rga.Run(host_src, cfg, host_rga_dst, &host_info).ok());

        Tensor dma_rga_dst;
        LetterboxInfo dma_info{};
        {
            BufferHandle handle;
            CHECK(pool.Acquire(host_src.SizeBytes(), handle).ok());
            CHECK(handle.Valid() && handle.DmaFd() >= 0 && handle.Data() != nullptr);

            CHECK(handle.SyncStart(DmaBufSyncMode::Write).ok());
            std::memcpy(handle.Data(), host_src.Data(), host_src.SizeBytes());
            CHECK(handle.SyncEnd(DmaBufSyncMode::Write).ok());

            const int fd = handle.DmaFd();
            const std::size_t bytes = handle.SizeBytes();
            std::shared_ptr<void> owner = handle.IntoSharedOwner();
            CHECK(!handle.Valid());

            Frame dma_src;
            CHECK(Frame::FromExternalDmaBuf(desc, fd, bytes, std::move(owner), dma_src, 1001ULL).ok());
            CHECK(dma_src.Validate().ok());
            CHECK(pool.Stats().in_use_slots == 1);

            const Status st = rga.Run(dma_src, cfg, dma_rga_dst, &dma_info);
            if (!st.ok()) {
                std::cerr << "[FAIL] " << label << ": RGA DMA-BUF Run failed: " << st.message() << '\n';
            }
            CHECK(st.ok());
        }

        // Frame 析构后 DMA-BUF 槽位必须自动归还池中
        CHECK(pool.Stats().in_use_slots == 0);
        CHECK(rga.Stats().rga_runs == 2 && rga.Stats().cpu_fallbacks == 0);

        const DiffMetrics diff = CompareOutputs(dma_rga_dst, host_rga_dst, dma_info, cfg.pad_value);
        std::cout << "[INFO] RGA DMA-BUF vs RGA Host [" << label << "]: "
                  << "max_diff=" << diff.max_diff << ", border_max_diff=" << diff.border_max_diff << '\n';
        CHECK(diff.comparable);
        CHECK(diff.max_diff == 0);
        CHECK(diff.border_max_diff == 0);
    };

    PreprocessConfig cfg;
    cfg.dst_width = 320;
    cfg.dst_height = 320;
    cfg.dst_format = PixelFormat::RGB888;
    cfg.dst_layout = TensorFormat::NHWC;
    cfg.resize_mode = ResizeMode::Letterbox;
    cfg.pad_value = { 114, 114, 114 };

    run_dmabuf_case("DMA-BUF RGB888 640x480->320x320", { 640, 480, PixelFormat::RGB888, 0, 0 }, cfg);
    run_dmabuf_case("DMA-BUF NV12 640x480->320x320", { 640, 480, PixelFormat::NV12, 0, 0 }, cfg);
}

/**
 * 3. 安全回退与严格拒绝验证:
 *    NCHW、非 4 字节对齐宽/stride、超 16x 缩放比、DMA-BUF 回退 CPU (mmap + SyncRead)
 */
void TestRgaCpuFallbackAndStrictRejection() {
    using namespace edgeflow;

    CpuPreprocessor cpu;
    RgaPreprocessor strict(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/false });
    RgaPreprocessor fallback(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/true });
    std::size_t expected_fallbacks = 0;

    const auto check_fallback = [&](const char* label, const Frame& src, const PreprocessConfig& cfg) {
        Tensor strict_dst;
        const Status strict_st = strict.Run(src, cfg, strict_dst);
        CHECK(strict_st.code() == ErrorCode::Unsupported);
        CHECK(strict.Stats().rga_runs == 0 && strict.Stats().cpu_fallbacks == 0);

        Tensor fb_dst;
        LetterboxInfo fb_info{};
        const Status fb_st = fallback.Run(src, cfg, fb_dst, &fb_info);
        if (!fb_st.ok()) {
            std::cerr << "[FAIL] " << label << ": fallback Run failed: " << fb_st.message() << '\n';
        }
        CHECK(fb_st.ok());
        ++expected_fallbacks;
        CHECK(fallback.Stats().rga_runs == 0);
        CHECK(fallback.Stats().cpu_fallbacks == expected_fallbacks);

        if (src.GetMemoryType() == MemoryType::Host && fb_st.ok()) {
            Tensor cpu_dst;
            LetterboxInfo cpu_info{};
            CHECK(cpu.Run(src, cfg, cpu_dst, &cpu_info).ok());
            const DiffMetrics diff = CompareOutputs(fb_dst, cpu_dst, fb_info, cfg.pad_value);
            CHECK(diff.comparable && diff.max_diff == 0);
        }
    };

    // 3.1 NCHW 输出布局
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 64, 48, PixelFormat::RGB888, 0, 0 }, src).ok());
        FillSmoothTestPattern(src);
        PreprocessConfig cfg;
        cfg.dst_width = 32;
        cfg.dst_height = 32;
        cfg.dst_layout = TensorFormat::NCHW;
        cfg.resize_mode = ResizeMode::Letterbox;
        check_fallback("NCHW output", src, cfg);
    }

    // 3.2 非 4 字节对齐的输入宽度 (65*3=195)
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 65, 48, PixelFormat::RGB888, 0, 0 }, src).ok());
        FillSmoothTestPattern(src);
        PreprocessConfig cfg;
        cfg.dst_width = 32;
        cfg.dst_height = 32;
        cfg.resize_mode = ResizeMode::Stretch;
        check_fallback("Unaligned input RGB888 width=65", src, cfg);
    }

    // 3.3 非 3 字节整除的 RGB888 stride (width=64, stride=196)
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 64, 48, PixelFormat::RGB888, 196, 0 }, src).ok());
        FillSmoothTestPattern(src);
        PreprocessConfig cfg;
        cfg.dst_width = 32;
        cfg.dst_height = 32;
        cfg.resize_mode = ResizeMode::Stretch;
        check_fallback("Non-3x RGB888 stride=196", src, cfg);
    }

    // 3.4 非 4 字节对齐的输出宽度 (66*3=198)
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 64, 48, PixelFormat::RGB888, 0, 0 }, src).ok());
        FillSmoothTestPattern(src);
        PreprocessConfig cfg;
        cfg.dst_width = 66;
        cfg.dst_height = 48;
        cfg.resize_mode = ResizeMode::Stretch;
        check_fallback("Unaligned dst_width=66", src, cfg);
    }

    // 3.5 超出 16x 缩放倍数 (缩小 32x 与放大 20x)
    {
        Frame large_src;
        CHECK(Frame::AllocateHost({ 1024, 64, PixelFormat::RGB888, 0, 0 }, large_src).ok());
        FillSmoothTestPattern(large_src);
        PreprocessConfig down_cfg;
        down_cfg.dst_width = 32;
        down_cfg.dst_height = 32;
        down_cfg.resize_mode = ResizeMode::Stretch;
        check_fallback("Downscale > 16x (1024->32)", large_src, down_cfg);

        Frame tiny_src;
        CHECK(Frame::AllocateHost({ 16, 16, PixelFormat::RGB888, 0, 0 }, tiny_src).ok());
        FillSmoothTestPattern(tiny_src);
        PreprocessConfig up_cfg;
        up_cfg.dst_width = 320;
        up_cfg.dst_height = 320;
        up_cfg.resize_mode = ResizeMode::Stretch;
        check_fallback("Upscale > 16x (16->320)", tiny_src, up_cfg);
    }

    // 3.5b RGA2_PRO 双线性混合方向缩放 (X 缩小 + Y 放大, 如 100x60 -> 64x64 Stretch)
    {
        Frame mixed_src;
        CHECK(Frame::AllocateHost({ 100, 60, PixelFormat::RGBA8888, 448, 0 }, mixed_src).ok());
        FillSmoothTestPattern(mixed_src);
        PreprocessConfig mixed_cfg;
        mixed_cfg.dst_width = 64;
        mixed_cfg.dst_height = 64;
        mixed_cfg.dst_format = PixelFormat::RGB888;
        mixed_cfg.resize_mode = ResizeMode::Stretch;
        check_fallback("Mixed scale direction (100x60->64x64)", mixed_src, mixed_cfg);
    }

    // 3.6 DMA-BUF 帧触发 CPU 回退 (验证 RunCpu 的临时 mmap + DMA_BUF_IOCTL_SYNC 与像素完全一致)
    if (HasBoardDmaHeap()) {
        BufferPoolConfig pool_cfg;
        pool_cfg.backend = BufferBackend::DmaBuf;
        pool_cfg.max_slots = 2;
        pool_cfg.max_bytes = 1024 * 1024;
        pool_cfg.map_dma_buf = true;

        BufferPool pool;
        CHECK(BufferPool::Create(pool_cfg, pool).ok());

        const FrameDesc desc{ 64, 48, PixelFormat::RGB888, 0, 0 };
        Frame host_ref;
        CHECK(Frame::AllocateHost(desc, host_ref).ok());
        FillSmoothTestPattern(host_ref);

        BufferHandle handle;
        CHECK(pool.Acquire(host_ref.SizeBytes(), handle).ok());
        CHECK(handle.SyncStart(DmaBufSyncMode::Write).ok());
        std::memcpy(handle.Data(), host_ref.Data(), host_ref.SizeBytes());
        CHECK(handle.SyncEnd(DmaBufSyncMode::Write).ok());

        const int fd = handle.DmaFd();
        const std::size_t bytes = handle.SizeBytes();
        Frame dma_src;
        CHECK(Frame::FromExternalDmaBuf(desc, fd, bytes, handle.IntoSharedOwner(), dma_src).ok());

        PreprocessConfig nchw_cfg;
        nchw_cfg.dst_width = 32;
        nchw_cfg.dst_height = 32;
        nchw_cfg.dst_layout = TensorFormat::NCHW;
        nchw_cfg.resize_mode = ResizeMode::Letterbox;

        Tensor strict_dst;
        CHECK(strict.Run(dma_src, nchw_cfg, strict_dst).code() == ErrorCode::Unsupported);

        Tensor fb_dst;
        LetterboxInfo fb_info{};
        CHECK(fallback.Run(dma_src, nchw_cfg, fb_dst, &fb_info).ok());
        ++expected_fallbacks;
        CHECK(fallback.Stats().cpu_fallbacks == expected_fallbacks);

        Tensor cpu_dst;
        CHECK(cpu.Run(host_ref, nchw_cfg, cpu_dst).ok());
        const DiffMetrics diff = CompareOutputs(fb_dst, cpu_dst, fb_info, nchw_cfg.pad_value);
        CHECK(diff.comparable && diff.max_diff == 0);
    }
}

/**
 * 4. 1,000 次长稳零泄漏验证 (Host + DMA-BUF 双路径):
 *    经 ProcessProbe 校验 open_fds_delta == 0 且 vm_rss_delta_kib == 0
 */
void TestRga1000CyclesZeroLeak() {
    using namespace edgeflow;

    constexpr int kIterations = 1000;

    PreprocessConfig cfg;
    cfg.dst_width = 320;
    cfg.dst_height = 320;
    cfg.dst_format = PixelFormat::RGB888;
    cfg.dst_layout = TensorFormat::NHWC;
    cfg.resize_mode = ResizeMode::Letterbox;
    cfg.pad_value = { 114, 114, 114 };

    // 4.1 Host 内存路径 1,000 次循环
    {
        Frame src;
        CHECK(Frame::AllocateHost({ 640, 480, PixelFormat::RGB888, 0, 0 }, src).ok());
        FillSmoothTestPattern(src);

        RgaPreprocessor rga(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/false });
        Tensor dst;

        // 预热 2 轮，让 RGA 驱动上下文、输出 Tensor 与代码页在采样前完成常驻
        CHECK(rga.Run(src, cfg, dst).ok());
        CHECK(rga.Run(src, cfg, dst).ok());
        const void* const reused_ptr = dst.RawData();
        const std::size_t runs_before = rga.Stats().rga_runs;

        ProcessSample before{};
        CHECK(CollectBaselineProcessSample(before).ok());

        for (int i = 0; i < kIterations; ++i) {
            if (!rga.Run(src, cfg, dst).ok()) {
                CHECK(false);
                break;
            }
        }

        ProcessSample after{};
        CHECK(CollectSyncedProcessSample(after).ok());
        const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
        std::cout << "[INFO] RGA Host " << kIterations << " cycles: "
                  << "rga_runs=" << (rga.Stats().rga_runs - runs_before)
                  << ", open_fds_delta=" << delta.open_fds_delta
                  << ", vm_rss_delta_kib=" << delta.vm_rss_delta_kib << '\n';
        CHECK(dst.RawData() == reused_ptr);
        CHECK(rga.Stats().rga_runs - runs_before == static_cast<std::size_t>(kIterations));
        CHECK(rga.Stats().cpu_fallbacks == 0);
        CHECK(delta.open_fds_delta == 0);
        CHECK(delta.vm_rss_delta_kib == 0);
    }

    // 4.2 DMA-BUF 路径 1,000 次循环
    if (HasBoardDmaHeap()) {
        BufferPoolConfig pool_cfg;
        pool_cfg.backend = BufferBackend::DmaBuf;
        pool_cfg.max_slots = 2;
        pool_cfg.max_bytes = 2 * 1024 * 1024;
        pool_cfg.map_dma_buf = true;

        BufferPool pool;
        CHECK(BufferPool::Create(pool_cfg, pool).ok());

        const FrameDesc desc{ 640, 480, PixelFormat::NV12, 0, 0 };
        Frame host_seed;
        CHECK(Frame::AllocateHost(desc, host_seed).ok());
        FillSmoothTestPattern(host_seed);

        BufferHandle handle;
        CHECK(pool.Acquire(host_seed.SizeBytes(), handle).ok());
        CHECK(handle.SyncStart(DmaBufSyncMode::Write).ok());
        std::memcpy(handle.Data(), host_seed.Data(), host_seed.SizeBytes());
        CHECK(handle.SyncEnd(DmaBufSyncMode::Write).ok());

        const int fd = handle.DmaFd();
        const std::size_t bytes = handle.SizeBytes();
        Frame dma_src;
        CHECK(Frame::FromExternalDmaBuf(desc, fd, bytes, handle.IntoSharedOwner(), dma_src).ok());

        RgaPreprocessor rga(RgaPreprocessorOptions{ /*allow_cpu_fallback=*/false });
        Tensor dst;

        CHECK(rga.Run(dma_src, cfg, dst).ok());
        CHECK(rga.Run(dma_src, cfg, dst).ok());
        const void* const reused_ptr = dst.RawData();
        const std::size_t runs_before = rga.Stats().rga_runs;

        ProcessSample before{};
        CHECK(CollectBaselineProcessSample(before).ok());

        for (int i = 0; i < kIterations; ++i) {
            if (!rga.Run(dma_src, cfg, dst).ok()) {
                CHECK(false);
                break;
            }
        }

        ProcessSample after{};
        CHECK(CollectSyncedProcessSample(after).ok());
        const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
        std::cout << "[INFO] RGA DMA-BUF " << kIterations << " cycles: "
                  << "rga_runs=" << (rga.Stats().rga_runs - runs_before)
                  << ", open_fds_delta=" << delta.open_fds_delta
                  << ", vm_rss_delta_kib=" << delta.vm_rss_delta_kib << '\n';
        CHECK(dst.RawData() == reused_ptr);
        CHECK(rga.Stats().rga_runs - runs_before == static_cast<std::size_t>(kIterations));
        CHECK(rga.Stats().cpu_fallbacks == 0);
        CHECK(delta.open_fds_delta == 0);
        CHECK(delta.vm_rss_delta_kib == 0);
    }
}

} // namespace

int main() {
    if (!HasBoardRga()) {
        std::cout << "[SKIP] RGA device unavailable or inaccessible (/dev/rga); "
                  << "skipped on-board RGA hardware checks\n";
        return 0;
    }

    TestRgaAccuracyAgainstCpuStrict();
    TestRgaDmaBufDirectPath();
    TestRgaCpuFallbackAndStrictRejection();
    TestRga1000CyclesZeroLeak();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_rga_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " check(s) failed\n";
    return 1;
}
