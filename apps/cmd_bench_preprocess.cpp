#include "cmd_bench_preprocess.h"
#include "cli_common.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/metrics/preprocess_benchmark.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"

#if EDGEFLOW_WITH_RGA
#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/scoped_fd.h"
#include "edgeflow/preprocess/rga_preprocessor.h"
#include <cstdio>
#include <cstring>
#include <unistd.h>
#endif

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace edgeflow::cli {
namespace {

struct Arguments {
    PreprocessBenchmarkOptions options; // 运行配置参数
    std::string input;                  // 输入 JPEG 路径
    std::string output;                 // 输出 JSON 路径
};

// 将配置中的像素格式字符串转换为强类型枚举
PixelFormat ToPixelFormat(std::string_view value) noexcept {
    if (value == "rgb888") {
        return PixelFormat::RGB888;
    }
    if (value == "bgr888") {
        return PixelFormat::BGR888;
    }
    if (value == "rgba8888") {
        return PixelFormat::RGBA8888;
    }
    return PixelFormat::NV12;
}

// 将已校验的 YAML 配置转换为预处理压测参数
Status BuildArguments(const BenchPreprocessConfig& cfg, Arguments& args) {
    auto& opt = args.options;
    opt.src_desc = { cfg.src.width, cfg.src.height, ToPixelFormat(cfg.src.format) };
    opt.config.dst_width = cfg.dst.width;
    opt.config.dst_height = cfg.dst.height;
    opt.config.dst_format = ToPixelFormat(cfg.dst.format);
    opt.config.resize_mode = (cfg.resize == "stretch") ? ResizeMode::Stretch : ResizeMode::Letterbox;
    opt.src_memory = cfg.src_memory;
    opt.requested_backends = cfg.backends;
    opt.warmup_runs = cfg.warmup;
    opt.timed_runs = cfg.runs;
    args.input = cfg.input_path;
    args.output = cfg.output_path;

    if (opt.timed_runs > std::vector<double>().max_size() ||
        opt.warmup_runs > std::numeric_limits<std::size_t>::max() - opt.timed_runs) {
        return Status::InvalidArgument("run count overflow");
    }
    Status st = opt.src_desc.Validate();
    if (!st.ok()) {
        return st;
    }
    return opt.config.Validate();
}

// 生成模拟测试图像
void FillGradient(Frame& frame) {
    const auto w = frame.Width(), h = frame.Height();
    const auto stride = frame.StrideBytes();
    const auto format = frame.Format();
    auto* data = frame.MutableData();
    auto* uv = frame.MutableUvData();
    // 渐变生成填充数据
    const auto gradient = [](std::uint32_t i, std::uint32_t n, unsigned span) {
        return static_cast<unsigned>(std::uint64_t{ i } * span / std::max(1u, n - 1));
    };
    const std::size_t bpp = format == PixelFormat::RGBA8888 ? 4 : 3;
    const int red = format == PixelFormat::BGR888 ? 2 : 0;
    for (std::uint32_t y = 0; y < h; ++y) {
        // 具体行
        auto* row = data + y * stride;
        const auto g = gradient(y, h, 255);
        for (std::uint32_t x = 0; x < w; ++x) {
            const auto r = gradient(x, w, 255);
            if (uv) {
                row[x] = 24 + (r + g) * 90 / 255;
                if (y % 2 == 0 && x % 2 == 0) {
                    auto* pair = uv + (y / 2) * stride + x;
                    pair[0] = 48 + r * 160 / 255;
                    pair[1] = 48 + g * 160 / 255;
                }
            } else {
                auto* pixel = row + x * bpp;
                pixel[red] = r;
                pixel[1] = g;
                pixel[2 - red] = (r + g) / 2;
                if (bpp == 4) {
                    pixel[3] = 255;
                }
            }
        }
    }
}

#if EDGEFLOW_WITH_RGA
Status MakeDmaFrame(const Frame& host, BufferPool& pool, Frame& dma) {
    BufferPoolConfig cfg;
    cfg.backend = BufferBackend::DmaBuf;
    cfg.max_slots = 1;
    cfg.max_bytes = host.SizeBytes();
    BufferHandle slot;
    // 创建 DmaBuf 内存池
    Status st = BufferPool::Create(cfg, pool);
    if (!st.ok()) {
        return st;
    }
    // 申请内存和槽位
    st = pool.Acquire(host.SizeBytes(), slot);
    if (!st.ok()) {
        return st;
    }
    // Host 内存复制到 DmaBuf 内存
    st = slot.SyncStart(DmaBufSyncMode::Write);
    if (!st.ok()) {
        return st;
    }
    std::memcpy(slot.Data(), host.Data(), host.SizeBytes());
    st = slot.SyncEnd(DmaBufSyncMode::Write);
    if (!st.ok()) {
        return st;
    }
    const int fd = slot.DmaFd();
    const auto size = slot.SizeBytes();
    return Frame::FromExternalDmaBuf(host.Desc(), fd, size, slot.IntoSharedOwner(), dma);
}

class ScopedDriverLog {
public:
    bool Redirect() {
        std::fflush(stdout);
        saved_.Reset(dup(STDOUT_FILENO));
        return saved_ && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0;
    }
    ~ScopedDriverLog() {
        if (saved_) {
            std::fflush(stdout);
            dup2(saved_.Get(), STDOUT_FILENO);
        }
    }

private:
    ScopedFd saved_;
};

// 测试 RGA
Status MeasureRga(
    const Frame& src,
    const PreprocessBenchmarkOptions& opt,
    PreprocessBackendResult& result,
    Tensor& dst,
    LetterboxInfo& info
) {
    ScopedDriverLog logs;
    if (!logs.Redirect()) {
        return Status::IoError("cannot isolate RGA driver logs");
    }
    // 禁用 cpu_fallback
    RgaPreprocessor rga({ false });
    // bench 测压
    Status st = RunSinglePreprocessBenchmark(rga, src, opt.config, opt.warmup_runs, opt.timed_runs, result, &dst, &info);
    if (!st.ok()) {
        return st;
    }
    const auto stats = rga.Stats();
    if (stats.cpu_fallbacks || stats.rga_runs != opt.warmup_runs + opt.timed_runs) {
        return Status::RuntimeError("unexpected RGA run or fallback count");
    }
    result.rga_runs = stats.rga_runs - opt.warmup_runs;
    result.cpu_fallbacks = stats.cpu_fallbacks;
    return Status::Ok();
}
#endif

// 测压
Status Measure(const Arguments& args, PreprocessBenchmarkReport& report) {
    auto& opt = report.options;
    opt = args.options;
    RgbImage image;
    Frame host;
    Status st;
    if (args.input.empty()) {
        st = Frame::AllocateHost(opt.src_desc, host);
        if (!st.ok()) {
            return st;
        }
        FillGradient(host);
    } else {
        st = LoadJpegRgb24(args.input, image);
        if (!st.ok()) {
            return st;
        }
        opt.input_source = args.input;
        opt.src_desc = { image.width, image.height, PixelFormat::RGB888 };
        st = Frame::FromHostView(opt.src_desc, image.data.data(), image.data.size(), host);
        if (!st.ok()) {
            return st;
        }
    }
    Tensor cpu_out;
    // 开始硬件状态
    report.telemetry_before = SystemProbe::CollectHardwareSnapshot();
    // auto, cpu
    if (opt.requested_backends != "rga") {
        CpuPreprocessor cpu;
        st = RunSinglePreprocessBenchmark(cpu, host, opt.config, opt.warmup_runs, opt.timed_runs, report.cpu.emplace(), &cpu_out, &report.geometry);
        if (!st.ok()) {
            return st;
        }
    }
#if EDGEFLOW_WITH_RGA
    Tensor rga_out;
    LetterboxInfo info;
    // auto, rga
    if (opt.requested_backends != "cpu") {
        BufferPool pool;
        Frame dma;
        if (opt.src_memory == "dmabuf") {
            st = MakeDmaFrame(host, pool, dma);
            if (!st.ok()) {
                return st;
            }
        }
        // 测试 rga
        st = MeasureRga(opt.src_memory == "dmabuf" ? dma : host, opt, report.rga.emplace(), rga_out, info);
        if (!st.ok()) {
            return st;
        }
        if (!report.cpu) {
            report.geometry = info;
        }
    }
#endif
    // 结束硬件状态
    report.telemetry_after = SystemProbe::CollectHardwareSnapshot();
#if EDGEFLOW_WITH_RGA
    // 有 cpu 和 rga, 则进行比较
    if (report.cpu && report.rga) {
        PixelErrorMetrics error;
        st = ComputePixelError(rga_out, cpu_out, info, report.geometry, opt.config.pad_value, error);
        if (!st.ok()) {
            return st;
        }
        report.comparison = ComputePreprocessComparison(*report.cpu, *report.rga, error);
    }
#endif
    return Status::Ok();
}

int Fail(const Status& status, int code) {
    std::cerr << "edgeflow bench preprocess: " << status.message() << '\n';
    return code;
}

void PrintSummary(const PreprocessBenchmarkReport& report) {
    std::cerr << std::fixed << std::setprecision(3);
    for (const auto* backend : { &report.cpu, &report.rga }) {
        if (!*backend) {
            continue;
        }
        const auto& result = **backend;
        std::cerr << " | " << result.name
                  << " Mean=" << result.latency.mean_ms << " ms"
                  << " P50=" << result.latency.p50_ms << " ms"
                  << " FPS=" << result.wall_throughput_fps;
    }
    if (report.comparison) {
        const auto& c = *report.comparison;
        std::cerr << " | speedup(mean=" << c.speedup_mean << "x, p50=" << c.speedup_p50 << "x)"
                  << " MAE=" << c.pixel_error.mae
                  << " MaxDiff=" << c.pixel_error.max_diff;
    }
    std::cerr << '\n';
}

} // namespace

int RunBenchPreprocess(const BenchPreprocessConfig& cfg) try {
    Arguments args;
    Status st = BuildArguments(cfg, args);
    if (!st.ok()) {
        return Fail(st, kExitUsage);
    }
#if !EDGEFLOW_WITH_RGA
    if (args.options.requested_backends != "cpu") {
        return Fail(Status::Unsupported("RGA backend is disabled; set bench.backends: cpu"), kExitHealthFailed);
    }
#endif
    PreprocessBenchmarkReport report;
    st = Measure(args, report);
    if (!st.ok()) {
        return Fail(st, kExitHealthFailed);
    }
    const auto json = report.to_json();
    if (args.output.empty()) {
        std::cout << json << std::flush;
        return std::cout ? kExitOk : kExitHealthFailed;
    }
    std::ofstream file(args.output);
    file << json;
    file.close();
    if (!file) {
        return Fail(Status::IoError("cannot write " + args.output), kExitHealthFailed);
    }
    std::cerr << "edgeflow bench preprocess: saved " << args.output;
    PrintSummary(report);
    return kExitOk;
} catch (const std::exception& e) {
    std::cerr << "edgeflow bench preprocess: " << e.what() << '\n';
    return kExitHealthFailed;
}

} // namespace edgeflow::cli
