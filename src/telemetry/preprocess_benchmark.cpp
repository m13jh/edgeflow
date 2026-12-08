#include "edgeflow/metrics/preprocess_benchmark.h"
#include "edgeflow/core/json_utils.h"
#include "json_report_helpers.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace edgeflow {
namespace {

// 计时窗口外主动触发一次缺页和解除映射, 减少 Linux RSS 批量记账的滞后
// 这种写法通常出现在进程监控/性能探针的测试代码中, 用来确保采样前进程确实发生过可观测的内存缺页事件
Status Sample(ProcessSample& out) {
    const long size = sysconf(_SC_PAGESIZE);
    if (size > 0) {
        void* page = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (page != MAP_FAILED) {
            *static_cast<volatile std::uint8_t*>(page) = 1;
            munmap(page, size);
        }
    }
    return ProcessProbe::CollectSelf(out);
}

// 判断缩放描述是否相同
bool SameGeometry(const LetterboxInfo& a, const LetterboxInfo& b) {
    return a.src_width == b.src_width && a.src_height == b.src_height && a.dst_width == b.dst_width &&
           a.dst_height == b.dst_height && a.resized_width == b.resized_width &&
           a.resized_height == b.resized_height && a.pad_left == b.pad_left && a.pad_top == b.pad_top &&
           a.scale_x == b.scale_x && a.scale_y == b.scale_y && a.resize_mode == b.resize_mode;
}

void WriteBackend(std::ostringstream& out, const PreprocessBackendResult& result) {
    out << "{\"name\": " << JsonQuote(result.name);
    if (result.rga_runs) {
        out << ", \"rga_runs\": " << *result.rga_runs;
    }
    if (result.cpu_fallbacks) {
        out << ", \"cpu_fallbacks\": " << *result.cpu_fallbacks;
    }
    out << ",\n  ";
    report::WriteMeasurements(out, result);
    out << "}";
}

} // namespace

// 同时核对两张输出及配置要求的边框, 避免两边填错相同颜色却通过
Status ComputePixelError(
    const Tensor& actual,
    const Tensor& reference,
    const LetterboxInfo& actual_info,
    const LetterboxInfo& ref_info,
    const std::array<std::uint8_t, 3>& pad_value,
    PixelErrorMetrics& out
) {
    const auto& desc = actual.Desc();
    const auto* a = actual.Data<std::uint8_t>();
    const auto* b = reference.Data<std::uint8_t>();
    const bool nhwc = desc.fmt == TensorFormat::NHWC;
    const auto w = ref_info.dst_width, h = ref_info.dst_height;
    if (!a || !b || (!nhwc && desc.fmt != TensorFormat::NCHW) || desc.fmt != reference.Desc().fmt ||
        desc.dims != reference.Desc().dims || desc.dims.size() != 4 || desc.dims[0] != 1 ||
        desc.dims[nhwc ? 3 : 1] != 3 || desc.dims[nhwc ? 1 : 2] != h || desc.dims[nhwc ? 2 : 3] != w ||
        !actual_info.Validate().ok() || !ref_info.Validate().ok() || actual_info.dst_width != w ||
        actual_info.dst_height != h) {
        return Status::InvalidArgument("Expected matching UInt8 image tensors and valid geometry");
    }
    PixelErrorMetrics error;
    error.letterbox_match = SameGeometry(actual_info, ref_info);
    error.compared_bytes = actual.SizeBytes();
    const std::size_t plane = error.compared_bytes / 3;
    std::uint64_t sum = 0;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const bool border = x < ref_info.pad_left || x >= ref_info.pad_left + ref_info.resized_width ||
                                y < ref_info.pad_top || y >= ref_info.pad_top + ref_info.resized_height;
            const std::size_t pixel = y * w + x;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto i = nhwc ? pixel * 3 + c : c * plane + pixel;
                const int diff = std::abs(a[i] - b[i]);
                sum += diff;
                error.max_diff = std::max(error.max_diff, diff);
                if (border) {
                    error.border_max_diff = std::max(
                        { error.border_max_diff, std::abs(a[i] - pad_value[c]), std::abs(b[i] - pad_value[c]) }
                    );
                }
            }
        }
    }
    error.mae = static_cast<double>(sum) / error.compared_bytes;
    out = error;
    return Status::Ok();
}

// 每个后端独立预热并沿用同一输出, 正式循环内只测 Run
Status RunSinglePreprocessBenchmark(
    IPreprocessor& preprocessor,
    const Frame& src,
    const PreprocessConfig& config,
    std::size_t warmup_runs,
    std::size_t timed_runs,
    PreprocessBackendResult& out_result,
    Tensor* out_last_tensor,
    LetterboxInfo* out_info
) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    if (timed_runs == 0 || timed_runs > std::vector<double>().max_size() ||
        warmup_runs > std::numeric_limits<std::size_t>::max() - timed_runs) {
        return Status::InvalidArgument("Invalid preprocessing run count");
    }
    try {
        PreprocessBackendResult result;
        result.name = preprocessor.Name();
        // 采样 timed_run 次
        std::vector<double> samples(timed_runs, 0.0);
        Tensor dst;
        LetterboxInfo info;
        // 预热
        (void)Clock::now(); // 消除正式计时窗口内的冷启动 steady_clock 缺页
        for (std::size_t i = 0; i < warmup_runs; ++i) {
            auto st = preprocessor.Run(src, config, dst, &info);
            if (!st.ok()) {
                return st;
            }
        }
        // 首次读取 /proc 可能触发分配, 先让采样器本身进入稳态
        ProcessSample initial;
        Status st = ProcessProbe::CollectSelf(initial);
        if (!st.ok()) {
            return st;
        }
        st = Sample(result.process_before);
        if (!st.ok()) {
            return st;
        }
        // 正式运行采样
        const auto start = Clock::now();
        for (double& ms : samples) {
            const auto t0 = Clock::now();
            const auto status = preprocessor.Run(src, config, dst, &info);
            const auto t1 = Clock::now();
            if (!status.ok()) {
                return status;
            }
            ms = Ms(t1 - t0).count();
        }
        result.total_wall_ms = Ms(Clock::now() - start).count();
        st = Sample(result.process_after);
        if (!st.ok()) {
            return st;
        }
        if (result.total_wall_ms > 0) {
            result.wall_throughput_fps = timed_runs * 1000.0 / result.total_wall_ms;
        }
        st = ComputeLatencyStats(samples, result.latency);
        if (!st.ok()) {
            return st;
        }
        result.process_delta = ProcessProbe::ComputeDelta(result.process_before, result.process_after, result.total_wall_ms);
        out_result = std::move(result);
        if (out_last_tensor) {
            *out_last_tensor = std::move(dst);
        }
        if (out_info) {
            *out_info = info;
        }
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

// 耗时越小越快, 吞吐越大越快, 统一用大于 1 表示 RGA 加速
PreprocessComparison ComputePreprocessComparison(
    const PreprocessBackendResult& cpu,
    const PreprocessBackendResult& rga,
    const PixelErrorMetrics& error
) {
    const auto ratio = [](double a, double b) {
        return b > 0 ? a / b : 0.0;
    };
    return { ratio(cpu.latency.mean_ms, rga.latency.mean_ms),
             ratio(cpu.latency.p50_ms, rga.latency.p50_ms),
             ratio(rga.wall_throughput_fps, cpu.wall_throughput_fps),
             cpu.process_delta.cpu_usage_pct - rga.process_delta.cpu_usage_pct,
             error };
}

// 仅输出实际运行的后端, 单后端报告没有 comparison
std::string PreprocessBenchmarkReport::to_json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(15) << std::boolalpha;
    const auto& cfg = options.config;
    const auto& src = options.src_desc;
    out << "{\n  \"options\": {\n"
        << "    \"warmup_runs\": " << options.warmup_runs << ", \"timed_runs\": " << options.timed_runs
        << ", \"input_source\": " << JsonQuote(options.input_source) << ",\n    \"src_width\": " << src.width
        << ", \"src_height\": " << src.height << ", \"src_format\": " << JsonQuote(PixelFormatName(src.format))
        << ", \"src_memory\": " << JsonQuote(options.src_memory) << ",\n    \"dst_width\": " << cfg.dst_width
        << ", \"dst_height\": " << cfg.dst_height
        << ", \"dst_format\": " << JsonQuote(PixelFormatName(cfg.dst_format))
        << ", \"dst_layout\": " << JsonQuote(TensorFormatName(cfg.dst_layout))
        << ",\n    \"resize_mode\": " << JsonQuote(ResizeModeName(cfg.resize_mode)) << ", \"pad_value\": ["
        << +cfg.pad_value[0] << ", " << +cfg.pad_value[1] << ", " << +cfg.pad_value[2]
        << "], \"backends\": " << JsonQuote(options.requested_backends) << "\n  },\n"
        << "  \"geometry\": {\"resized_width\": " << geometry.resized_width
        << ", \"resized_height\": " << geometry.resized_height << ", \"pad_left\": " << geometry.pad_left
        << ", \"pad_top\": " << geometry.pad_top << ", \"scale_x\": " << geometry.scale_x
        << ", \"scale_y\": " << geometry.scale_y << "},\n"
        << "  \"results\": {";
    if (cpu) {
        out << "\n    \"cpu\": ";
        WriteBackend(out, *cpu);
    }
    if (rga) {
        if (cpu) {
            out << ',';
        }
        out << "\n    \"rga\": ";
        WriteBackend(out, *rga);
    }
    out << "\n  },\n";
    if (cpu && rga && comparison) {
        const auto& c = *comparison;
        const auto& e = c.pixel_error;
        out << "  \"comparison\": {\n"
            << "    \"speedup_mean\": " << c.speedup_mean << ", \"speedup_p50\": " << c.speedup_p50
            << ", \"speedup_fps\": " << c.speedup_fps << ", \"cpu_usage_diff_pct\": " << c.cpu_usage_diff_pct
            << ",\n    \"pixel_error\": {\"mae\": " << e.mae << ", \"max_diff\": " << e.max_diff
            << ", \"border_max_diff\": " << e.border_max_diff << ", \"compared_bytes\": " << e.compared_bytes
            << ", \"letterbox_match\": " << e.letterbox_match << "}\n  },\n";
    }
    out << "  \"telemetry\": {\"before\": ";
    report::WriteHardwareSnapshot(out, telemetry_before);
    out << ", \"after\": ";
    report::WriteHardwareSnapshot(out, telemetry_after);
    out << "}\n}\n";
    return out.str();
}

} // namespace edgeflow
