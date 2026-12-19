#include "cmd_bench_scheduler.h"

#include "cli_common.h"
#include "edgeflow/backend/mock_backend.h"
#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/scoped_fd.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/metrics/scheduler_benchmark.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/scheduler/scheduler.h"

#if EDGEFLOW_WITH_RKNN
#include "edgeflow/backend/rknn_backend.h"
#endif

#if EDGEFLOW_WITH_RGA
#include "edgeflow/preprocess/rga_preprocessor.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace edgeflow::cli {
namespace {

volatile std::sig_atomic_t g_stop_signal = 0;

void HandleStopSignal(int) noexcept {
    g_stop_signal = 1;
}

class ScopedSignalHandler {
public:
    ScopedSignalHandler() noexcept {
        g_stop_signal = 0;
        struct sigaction action {};
        action.sa_handler = HandleStopSignal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        has_term_ = (::sigaction(SIGTERM, &action, &old_term_) == 0);
        has_int_ = (::sigaction(SIGINT, &action, &old_int_) == 0);
    }

    ~ScopedSignalHandler() noexcept {
        if (has_term_) {
            (void)::sigaction(SIGTERM, &old_term_, nullptr);
        }
        if (has_int_) {
            (void)::sigaction(SIGINT, &old_int_, nullptr);
        }
    }

    ScopedSignalHandler(const ScopedSignalHandler&) = delete;
    ScopedSignalHandler& operator=(const ScopedSignalHandler&) = delete;

private:
    struct sigaction old_term_ {};
    struct sigaction old_int_ {};
    bool has_term_ = false;
    bool has_int_ = false;
};

class ScopedStdoutToStderr {
public:
    bool Redirect() noexcept {
        std::fflush(stdout);
        saved_.Reset(::dup(STDOUT_FILENO));
        return saved_ && ::dup2(STDERR_FILENO, STDOUT_FILENO) >= 0;
    }

    void Restore() noexcept {
        if (saved_) {
            std::fflush(stdout);
            (void)::dup2(saved_.Get(), STDOUT_FILENO);
            saved_.Reset();
        }
    }

    ~ScopedStdoutToStderr() noexcept {
        Restore();
    }

private:
    ScopedFd saved_;
};

struct CliArgs {
    std::string backend;
    std::string model_path;
    std::string expected_sha256;
    std::string npu_mode = "dual_core";
    std::optional<std::size_t> workers;
    std::vector<std::string> core_masks;
    std::string context_mode = "dup";
    std::string output_mode = "native";
    bool bind_native_outputs = false;
    std::string preprocess;
    std::string resize = "auto";
    FrameDesc src_desc{ 1920, 1080, PixelFormat::NV12 };
    std::string src_memory;
    bool zero_copy = false;
    std::size_t streams = 4;
    std::size_t inflight_per_stream = 4;
    std::size_t queue_size = 16;
    BackpressurePolicy policy = BackpressurePolicy::Block;
    SchedulerWorkload workload = SchedulerWorkload::Sustained;
    std::size_t warmup = 20;
    std::size_t requests = 1000;
    std::uint64_t deadline_ms = 0;
    std::uint32_t high_priority_pct = 0;
    double steady_fps = 60.0;
    double burst_fps = 240.0;
    std::uint64_t steady_ms = 2000;
    std::uint64_t burst_ms = 3000;
    std::uint64_t recovery_ms = 2000;
    std::uint64_t run_timeout_ms = 5000;
    std::uint64_t mock_delay_us = 1000;
    std::uint32_t mock_dst_size = 224;
    std::string output_path;
};

bool ParseShape(std::string_view text, std::uint32_t& width, std::uint32_t& height) {
    const auto x = text.find('x');
    std::size_t w = 0;
    std::size_t h = 0;
    if (x == text.npos || !ParseSize(text.substr(0, x), w) || !ParseSize(text.substr(x + 1), h) ||
        w == 0 || h == 0 || w > UINT32_MAX || h > UINT32_MAX) {
        return false;
    }
    width = static_cast<std::uint32_t>(w);
    height = static_cast<std::uint32_t>(h);
    return true;
}

PixelFormat ParseFormat(std::string_view value) noexcept {
    if (value == "rgb888") {
        return PixelFormat::RGB888;
    }
    if (value == "bgr888") {
        return PixelFormat::BGR888;
    }
    if (value == "rgba8888") {
        return PixelFormat::RGBA8888;
    }
    if (value == "nv12") {
        return PixelFormat::NV12;
    }
    return PixelFormat::Unknown;
}

bool IsValidCoreMaskToken(std::string_view token) noexcept {
    return token == "auto" || token == "0" || token == "1" || token == "0_1";
}

bool ParseCoreMasksCsv(std::string_view csv, std::vector<std::string>& out) {
    out.clear();
    std::size_t start = 0;
    while (start <= csv.size()) {
        const auto comma = csv.find(',', start);
        const auto token = csv.substr(start, comma == csv.npos ? csv.size() - start : comma - start);
        if (!IsValidCoreMaskToken(token)) {
            return false;
        }
        out.emplace_back(token);
        if (comma == csv.npos) {
            break;
        }
        start = comma + 1;
    }
    return !out.empty() && out.size() <= 32;
}

Status ParseArgs(int argc, char* argv[], CliArgs& args) {
    std::set<std::string_view> seen;
    for (int i = 3; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (!seen.insert(flag).second) {
            return Status::InvalidArgument("duplicate option: " + std::string(flag));
        }
        if (flag == "--zero-copy") {
            args.zero_copy = true;
            continue;
        }
        if (flag == "--bind-native-outputs") {
            args.bind_native_outputs = true;
            continue;
        }
        if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
            return Status::InvalidArgument("missing or invalid value for " + std::string(flag));
        }
        const char* raw_val = argv[++i];
        const std::string_view value(raw_val);
        std::size_t parsed_sz = 0;
        float parsed_f = 0.0f;

        if (flag == "--backend") {
            if (value != "rknn" && value != "mock") {
                return Status::InvalidArgument("--backend must be rknn or mock");
            }
            args.backend = std::string(value);
        } else if (flag == "--model") {
            args.model_path = std::string(value);
        } else if (flag == "--sha256") {
            args.expected_sha256 = std::string(value);
        } else if (flag == "--npu-mode") {
            if (value != "core0_1" && value != "dual_core" && value != "auto") {
                return Status::InvalidArgument("--npu-mode must be core0_1, dual_core, or auto");
            }
            args.npu_mode = std::string(value);
        } else if (flag == "--workers") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0 || parsed_sz > 32) {
                return Status::InvalidArgument("--workers must be an integer in [1, 32]");
            }
            args.workers = parsed_sz;
        } else if (flag == "--core-masks") {
            if (!ParseCoreMasksCsv(value, args.core_masks)) {
                return Status::InvalidArgument("--core-masks must be comma-separated list of auto|0|1|0_1");
            }
        } else if (flag == "--context-mode") {
            if (value != "dup" && value != "dual_init") {
                return Status::InvalidArgument("--context-mode must be dup or dual_init");
            }
            args.context_mode = std::string(value);
        } else if (flag == "--output-mode") {
            if (value != "float" && value != "native") {
                return Status::InvalidArgument("--output-mode must be float or native");
            }
            args.output_mode = std::string(value);
        } else if (flag == "--preprocess") {
            if (value != "auto" && value != "rga" && value != "cpu") {
                return Status::InvalidArgument("--preprocess must be auto, rga, or cpu");
            }
            args.preprocess = std::string(value);
        } else if (flag == "--resize") {
            if (value != "auto" && value != "letterbox" && value != "stretch") {
                return Status::InvalidArgument("--resize must be auto, letterbox, or stretch");
            }
            args.resize = std::string(value);
        } else if (flag == "--src") {
            if (!ParseShape(value, args.src_desc.width, args.src_desc.height)) {
                return Status::InvalidArgument("--src must be WxH");
            }
        } else if (flag == "--src-format") {
            args.src_desc.format = ParseFormat(value);
            if (args.src_desc.format == PixelFormat::Unknown) {
                return Status::InvalidArgument("--src-format must be rgb888, bgr888, rgba8888, or nv12");
            }
        } else if (flag == "--memory") {
            if (value != "host" && value != "dmabuf") {
                return Status::InvalidArgument("--memory must be host or dmabuf");
            }
            args.src_memory = std::string(value);
        } else if (flag == "--streams") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0 || parsed_sz > 64) {
                return Status::InvalidArgument("--streams must be an integer in [1, 64]");
            }
            args.streams = parsed_sz;
        } else if (flag == "--inflight") {
            if (!ParseSize(value, parsed_sz) || parsed_sz > 1024) {
                return Status::InvalidArgument("--inflight must be an integer in [0, 1024]");
            }
            args.inflight_per_stream = parsed_sz;
        } else if (flag == "--queue-size") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0 || parsed_sz > 65536) {
                return Status::InvalidArgument("--queue-size must be an integer in [1, 65536]");
            }
            args.queue_size = parsed_sz;
        } else if (flag == "--backpressure") {
            if (value == "block") {
                args.policy = BackpressurePolicy::Block;
            } else if (value == "reject") {
                args.policy = BackpressurePolicy::Reject;
            } else if (value == "drop_oldest") {
                args.policy = BackpressurePolicy::DropOldest;
            } else if (value == "drop_newest") {
                args.policy = BackpressurePolicy::DropNewest;
            } else {
                return Status::InvalidArgument("--backpressure must be block, reject, drop_oldest, or drop_newest");
            }
        } else if (flag == "--workload") {
            if (value == "sustained") {
                args.workload = SchedulerWorkload::Sustained;
            } else if (value == "burst") {
                args.workload = SchedulerWorkload::Burst;
            } else {
                return Status::InvalidArgument("--workload must be sustained or burst");
            }
        } else if (flag == "--warmup") {
            if (!ParseSize(value, parsed_sz)) {
                return Status::InvalidArgument("--warmup must be an integer >= 0");
            }
            args.warmup = parsed_sz;
        } else if (flag == "--requests") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0) {
                return Status::InvalidArgument("--requests must be an integer >= 1");
            }
            args.requests = parsed_sz;
        } else if (flag == "--deadline-ms") {
            if (!ParseSize(value, parsed_sz)) {
                return Status::InvalidArgument("--deadline-ms must be an integer >= 0");
            }
            args.deadline_ms = static_cast<std::uint64_t>(parsed_sz);
        } else if (flag == "--high-priority-pct") {
            if (!ParseSize(value, parsed_sz) || parsed_sz > 50) {
                return Status::InvalidArgument("--high-priority-pct must be an integer in [0, 50]");
            }
            args.high_priority_pct = static_cast<std::uint32_t>(parsed_sz);
        } else if (flag == "--steady-fps") {
            if (!ParseFloat(raw_val, parsed_f) || parsed_f <= 0.0f) {
                return Status::InvalidArgument("--steady-fps must be > 0");
            }
            args.steady_fps = static_cast<double>(parsed_f);
        } else if (flag == "--burst-fps") {
            if (!ParseFloat(raw_val, parsed_f) || parsed_f <= 0.0f) {
                return Status::InvalidArgument("--burst-fps must be > 0");
            }
            args.burst_fps = static_cast<double>(parsed_f);
        } else if (flag == "--steady-ms") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0) {
                return Status::InvalidArgument("--steady-ms must be >= 1");
            }
            args.steady_ms = static_cast<std::uint64_t>(parsed_sz);
        } else if (flag == "--burst-ms") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0) {
                return Status::InvalidArgument("--burst-ms must be >= 1");
            }
            args.burst_ms = static_cast<std::uint64_t>(parsed_sz);
        } else if (flag == "--recovery-ms") {
            if (!ParseSize(value, parsed_sz) || parsed_sz == 0) {
                return Status::InvalidArgument("--recovery-ms must be >= 1");
            }
            args.recovery_ms = static_cast<std::uint64_t>(parsed_sz);
        } else if (flag == "--run-timeout-ms") {
            if (!ParseSize(value, parsed_sz)) {
                return Status::InvalidArgument("--run-timeout-ms must be >= 0");
            }
            args.run_timeout_ms = static_cast<std::uint64_t>(parsed_sz);
        } else if (flag == "--mock-delay-us") {
            if (!ParseSize(value, parsed_sz)) {
                return Status::InvalidArgument("--mock-delay-us must be >= 0");
            }
            args.mock_delay_us = static_cast<std::uint64_t>(parsed_sz);
        } else if (flag == "--mock-dst-size") {
            if (!ParseSize(value, parsed_sz) || parsed_sz < 16 || parsed_sz > 2048) {
                return Status::InvalidArgument("--mock-dst-size must be in [16, 2048]");
            }
            args.mock_dst_size = static_cast<std::uint32_t>(parsed_sz);
        } else if (flag == "--output") {
            args.output_path = std::string(value);
        } else {
            return Status::InvalidArgument("unknown option: " + std::string(flag));
        }
    }

    if (args.backend.empty()) {
        args.backend = EDGEFLOW_WITH_RKNN ? "rknn" : "mock";
    }
    if (args.preprocess.empty()) {
        args.preprocess = (args.backend == "rknn" && EDGEFLOW_WITH_RGA) ? "rga" : "cpu";
    }
    if (args.src_memory.empty()) {
        args.src_memory = (args.backend == "rknn" && EDGEFLOW_WITH_RGA && args.preprocess != "cpu") ? "dmabuf" : "host";
    }
    if (!args.core_masks.empty() && (seen.count("--npu-mode") || seen.count("--workers"))) {
        return Status::InvalidArgument("--core-masks conflicts with --npu-mode and --workers");
    }
    if (args.core_masks.empty()) {
        const std::size_t n = args.workers.value_or(args.npu_mode == "core0_1" ? 1 : 2);
        args.core_masks.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (args.npu_mode == "core0_1") {
                args.core_masks.emplace_back("0_1");
            } else if (args.npu_mode == "auto") {
                args.core_masks.emplace_back("auto");
            } else {
                args.core_masks.emplace_back((i % 2 == 0) ? "0" : "1");
            }
        }
    }
    if (args.zero_copy && args.preprocess == "cpu") {
        return Status::InvalidArgument("--zero-copy requires RGA preprocessing");
    }
    if (args.src_memory == "dmabuf" && args.preprocess == "cpu") {
        return Status::InvalidArgument("--memory dmabuf requires RGA preprocessing");
    }
    if (args.bind_native_outputs) {
        if (args.backend != "rknn") {
            return Status::InvalidArgument("--bind-native-outputs requires --backend rknn");
        }
        if (args.output_mode != "native") {
            return Status::InvalidArgument("--bind-native-outputs requires --output-mode native");
        }
        if (!args.zero_copy) {
            return Status::InvalidArgument("--bind-native-outputs requires --zero-copy");
        }
    }
    return args.src_desc.Validate();
}

void FillSyntheticFrame(const FrameDesc& desc, std::vector<std::uint8_t>& buf, int pattern) {
    buf.assign(desc.RequiredByteSize(), pattern ? 100 : 155);
    const std::size_t stride = desc.EffectiveStrideBytes();
    if (desc.format == PixelFormat::NV12) {
        for (std::uint32_t y = 0; y < desc.height; ++y) {
            auto* row = buf.data() + static_cast<std::size_t>(y) * stride;
            for (std::uint32_t x = 0; x < desc.width; ++x) {
                row[x] = static_cast<std::uint8_t>(16 + ((x / 4 + y / 3 + static_cast<std::uint32_t>(pattern) * 110) % 220));
            }
        }
        return;
    }
    const std::size_t bpp = (desc.format == PixelFormat::RGBA8888) ? 4 : 3;
    for (std::uint32_t y = 0; y < desc.height; ++y) {
        auto* row = buf.data() + static_cast<std::size_t>(y) * stride;
        for (std::uint32_t x = 0; x < desc.width; ++x) {
            auto* px = row + static_cast<std::size_t>(x) * bpp;
            px[0] = static_cast<std::uint8_t>((x + static_cast<std::uint32_t>(pattern) * 80) & 0xff);
            px[1] = static_cast<std::uint8_t>((y + static_cast<std::uint32_t>(pattern) * 40) & 0xff);
            px[2] = static_cast<std::uint8_t>(((x + y) / 2) & 0xff);
            if (bpp == 4) {
                px[3] = 255;
            }
        }
    }
}

struct SourcePool {
    FrameDesc desc;
    bool use_dma = false;
    std::shared_ptr<BufferPool> dma_pool;
    std::array<std::shared_ptr<std::vector<std::uint8_t>>, 2> host_bufs;
    std::array<std::shared_ptr<BufferHandle>, 2> dma_bufs;

    Status Init(const FrameDesc& d, bool dma) {
        desc = d;
        use_dma = dma;
        for (int k : { 0, 1 }) {
            host_bufs[k] = std::make_shared<std::vector<std::uint8_t>>();
            FillSyntheticFrame(desc, *host_bufs[k], k);
        }
        if (!use_dma) {
            return Status::Ok();
        }
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::DmaBuf;
        cfg.max_slots = 2;
        cfg.max_bytes = desc.RequiredByteSize() * 2;
        cfg.map_dma_buf = true;
        dma_pool = std::make_shared<BufferPool>();
        Status st = BufferPool::Create(cfg, *dma_pool);
        if (!st.ok()) {
            return st;
        }
        for (int k : { 0, 1 }) {
            dma_bufs[k] = std::make_shared<BufferHandle>();
            st = dma_pool->Acquire(host_bufs[k]->size(), *dma_bufs[k]);
            if (!st.ok()) {
                return st;
            }
            st = dma_bufs[k]->SyncStart(DmaBufSyncMode::Write);
            if (!st.ok()) {
                return st;
            }
            std::memcpy(dma_bufs[k]->Data(), host_bufs[k]->data(), host_bufs[k]->size());
            st = dma_bufs[k]->SyncEnd(DmaBufSyncMode::Write);
            if (!st.ok()) {
                return st;
            }
        }
        return Status::Ok();
    }

    Status MakeFrame(std::size_t pattern, std::shared_ptr<void> tracking_owner, Frame& out) const {
        const std::size_t idx = pattern & 1u;
        // 组合所有权：同时保活源图数据与生命周期追踪令牌，避免 Frame 析构前释放底层内存
        if (use_dma) {
            auto holder = std::make_shared<std::pair<std::shared_ptr<BufferHandle>, std::shared_ptr<void>>>(
                dma_bufs[idx],
                std::move(tracking_owner)
            );
            return Frame::FromExternalDmaBuf(
                desc,
                dma_bufs[idx]->DmaFd(),
                dma_bufs[idx]->SizeBytes(),
                std::move(holder),
                out
            );
        }
        auto holder = std::make_shared<std::pair<std::shared_ptr<std::vector<std::uint8_t>>, std::shared_ptr<void>>>(
            host_bufs[idx],
            std::move(tracking_owner)
        );
        return Frame::FromExternalHost(
            desc,
            host_bufs[idx]->data(),
            host_bufs[idx]->size(),
            std::move(holder),
            out
        );
    }
};

ResizeMode ResolveResize(std::string_view opt, std::uint32_t model_w, std::uint32_t model_h) noexcept {
    if (opt == "letterbox") {
        return ResizeMode::Letterbox;
    }
    if (opt == "stretch") {
        return ResizeMode::Stretch;
    }
    return (model_w >= 416 || model_h >= 416) ? ResizeMode::Letterbox : ResizeMode::Stretch;
}

int Fail(const Status& st, int code) {
    std::cerr << "edgeflow bench scheduler: " << st.message() << '\n';
    return code;
}

void PrintSummary(const SchedulerBenchmarkReport& r, const std::string& path) {
    std::cerr << "edgeflow bench scheduler: saved " << path << std::fixed << std::setprecision(2)
              << " | workers=" << r.options.workers
              << " streams=" << r.options.streams
              << " bp=" << BackpressurePolicyName(r.options.policy)
              << " completed=" << r.completed << "/" << r.submitted
              << " FPS=" << r.completed_fps
              << " e2e_p50=" << r.total.p50_ms << "ms"
              << " e2e_p99=" << r.total.p99_ms << "ms"
              << " drop=" << r.drop_rate_pct << "%"
              << " rss_delta=" << r.process_delta.vm_rss_delta_kib << "KiB"
              << " fd_delta=" << r.process_delta.open_fds_delta << '\n';
}

} // namespace

int RunBenchSchedulerCommand(int argc, char* argv[]) try {
    if (argc == 4 && (std::string_view(argv[3]) == "--help" || std::string_view(argv[3]) == "-h")) {
        PrintUsage(std::cout);
        return kExitOk;
    }

    CliArgs args;
    Status st = ParseArgs(argc, argv, args);
    if (!st.ok()) {
        return Fail(st, kExitUsage);
    }

#if !EDGEFLOW_WITH_RKNN
    if (args.backend == "rknn") {
        return Fail(Status::Unsupported("RKNN backend is disabled (EDGEFLOW_WITH_RKNN=OFF); use --backend mock"), kExitHealthFailed);
    }
#endif
#if !EDGEFLOW_WITH_RGA
    if (args.preprocess == "rga" || args.zero_copy || args.src_memory == "dmabuf") {
        return Fail(Status::Unsupported("RGA backend is disabled (EDGEFLOW_WITH_RGA=OFF)"), kExitHealthFailed);
    }
#endif

    // 隔离驱动层 stdout 日志，确保输出到 stdout 的 JSON 严格纯净
    ScopedStdoutToStderr stdout_guard;
    const bool redirect_stdout = args.output_path.empty();
    if (redirect_stdout && !stdout_guard.Redirect()) {
        return Fail(Status::IoError("cannot isolate driver stdout logs"), kExitHealthFailed);
    }

    ScopedSignalHandler sig_guard;

    SchedulerBenchmarkOptions bench_opt;
    bench_opt.workload = args.workload;
    bench_opt.streams = args.streams;
    bench_opt.inflight_per_stream = args.inflight_per_stream;
    bench_opt.queue_capacity = args.queue_size;
    bench_opt.policy = args.policy;
    bench_opt.warmup_requests = args.warmup;
    bench_opt.timed_requests = args.requests;
    bench_opt.deadline_ms = args.deadline_ms;
    bench_opt.high_priority_pct = args.high_priority_pct;
    bench_opt.steady_fps = args.steady_fps;
    bench_opt.burst_fps = args.burst_fps;
    bench_opt.steady_ms = args.steady_ms;
    bench_opt.burst_ms = args.burst_ms;
    bench_opt.recovery_ms = args.recovery_ms;
    bench_opt.backend_name = args.backend;
    bench_opt.workers = args.core_masks.size();
    bench_opt.core_masks = args.core_masks;
    bench_opt.context_mode = args.context_mode;
    bench_opt.output_mode = args.output_mode;
    bench_opt.bind_native_outputs = args.bind_native_outputs;
    bench_opt.preprocess_backend = args.preprocess;
    bench_opt.src_memory = args.src_memory;
    bench_opt.zero_copy = args.zero_copy;
    bench_opt.src_desc = args.src_desc;

    SchedulerConfig sched_cfg;
    sched_cfg.queue_capacity = args.queue_size;
    sched_cfg.policy = args.policy;
    sched_cfg.metrics_window = std::max<std::size_t>(1024, args.requests);
    sched_cfg.input_memory_type = args.zero_copy ? MemoryType::DmaBuf : MemoryType::Host;

    std::string sdk_version;
    std::string driver_version;
    std::uint32_t model_w = 0;
    std::uint32_t model_h = 0;
    TensorFormat model_fmt = TensorFormat::NHWC;
    std::string input_name;

#if EDGEFLOW_WITH_RKNN
    std::vector<const RknnBackend*> rknn_backends;
    RknnContext::OutputTiming timing_before{};
#endif
#if EDGEFLOW_WITH_RGA
    std::vector<const RgaPreprocessor*> rga_preps;
    std::size_t rga_runs_before = 0;
    std::size_t rga_fallbacks_before = 0;
#endif

    auto make_preprocessor = [&](std::unique_ptr<IPreprocessor>& out_prep) -> Status {
        if (args.preprocess == "cpu") {
            out_prep = std::make_unique<CpuPreprocessor>();
            return Status::Ok();
        }
#if EDGEFLOW_WITH_RGA
        auto rga = std::make_unique<RgaPreprocessor>(RgaPreprocessorOptions{ args.preprocess == "auto" && !args.zero_copy });
        rga_preps.push_back(rga.get());
        out_prep = std::move(rga);
        return Status::Ok();
#else
        out_prep = std::make_unique<CpuPreprocessor>();
        return Status::Ok();
#endif
    };

    ProcessSample load_before{};
    ProcessSample load_after{};
    (void)ProcessProbe::CollectSelf(load_before);
    const auto load_start = SteadyClock::now();

    if (args.backend == "mock") {
        bench_opt.model_path = args.model_path.empty() ? "virtual/mock.rknn" : args.model_path;
        bench_opt.context_mode = "mock";
        bench_opt.output_mode = "float";
        for (std::size_t i = 0; i < bench_opt.workers; ++i) {
            MockBackendSpec spec;
            spec.input_descs = {
                { "input", { 1, args.mock_dst_size, args.mock_dst_size, 3 }, DataType::UInt8, TensorFormat::NHWC }
            };
            spec.run_delay_us = args.mock_delay_us;
            auto backend = std::make_unique<MockBackend>(std::move(spec));
            ModelConfig mcfg;
            mcfg.model_path = bench_opt.model_path;
            mcfg.expected_sha256 = args.expected_sha256;
            mcfg.compute_model_sha256 = true;
            st = backend->Load(mcfg);
            if (!st.ok()) {
                return Fail(st, kExitHealthFailed);
            }
            if (i == 0) {
                bench_opt.model_sha256 = backend->model_sha256();
                const auto& desc = backend->InputDescs().front();
                model_h = desc.dims[1];
                model_w = desc.dims[2];
                model_fmt = desc.fmt;
                input_name = desc.name;
            }
            std::unique_ptr<IPreprocessor> prep;
            st = make_preprocessor(prep);
            if (!st.ok()) {
                return Fail(st, kExitHealthFailed);
            }
            sched_cfg.workers.push_back({ std::move(backend), std::move(prep) });
        }
    } else {
#if EDGEFLOW_WITH_RKNN
        bench_opt.model_path = args.model_path.empty() ? SystemProbe::kDefaultModelPath : args.model_path;
        RknnPoolConfig pool_cfg;
        pool_cfg.model_config.model_path = bench_opt.model_path;
        pool_cfg.model_config.expected_sha256 = args.expected_sha256;
        pool_cfg.model_config.compute_model_sha256 = true;
        pool_cfg.model_config.backend_options["output_mode"] = args.output_mode;
        pool_cfg.core_masks = args.core_masks;
        pool_cfg.context_mode =
            (args.context_mode == "dual_init") ? RknnContextMode::DualInit : RknnContextMode::DupContext;
        pool_cfg.run_timeout_ms = static_cast<std::uint32_t>(args.run_timeout_ms);
        pool_cfg.bind_native_outputs = args.bind_native_outputs;
        pool_cfg.profile_outputs = true;

        RknnBackendPool group;
        st = RknnBackend::CreatePool(pool_cfg, group);
        if (!st.ok()) {
            return Fail(st, kExitHealthFailed);
        }
        bench_opt.model_sha256 = group.model_sha256;
        auto* first_rknn = static_cast<RknnBackend*>(group.backends.front().get());
        RknnSdkVersion ver;
        st = first_rknn->QuerySdkVersion(ver);
        if (!st.ok()) {
            return Fail(st, kExitHealthFailed);
        }
        sdk_version = ver.api_version;
        driver_version = ver.drv_version;

        const auto& input_descs = first_rknn->InputDescs();
        if (input_descs.size() != 1 ||
            !ExtractImageInputShape(input_descs.front(), model_w, model_h, "edgeflow bench scheduler")) {
            return kExitHealthFailed;
        }
        model_fmt = input_descs.front().fmt;
        input_name = input_descs.front().name;

        if (args.run_timeout_ms > 0) {
            sched_cfg.circuit_breaker.infer_timeout = std::chrono::milliseconds(args.run_timeout_ms);
        }
        auto breaker = group.circuit_breaker;
        sched_cfg.circuit_breaker.on_trip = [breaker](const std::string& reason) {
            breaker->Trip(reason);
        };

        rknn_backends.reserve(group.backends.size());
        for (auto& b : group.backends) {
            rknn_backends.push_back(static_cast<const RknnBackend*>(b.get()));
            std::unique_ptr<IPreprocessor> prep;
            st = make_preprocessor(prep);
            if (!st.ok()) {
                return Fail(st, kExitHealthFailed);
            }
            sched_cfg.workers.push_back({ std::move(b), std::move(prep) });
        }
#endif
    }

    bench_opt.model_load_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - load_start).count();
    (void)ProcessProbe::CollectSelf(load_after);
    bench_opt.load_vm_rss_delta_kib =
        static_cast<std::int64_t>(load_after.vm_rss_kib) - static_cast<std::int64_t>(load_before.vm_rss_kib);

    bench_opt.preprocess_config.dst_width = model_w;
    bench_opt.preprocess_config.dst_height = model_h;
    bench_opt.preprocess_config.dst_format = PixelFormat::RGB888;
    bench_opt.preprocess_config.dst_layout = model_fmt;
    bench_opt.preprocess_config.output_name = input_name;
    bench_opt.preprocess_config.resize_mode = ResolveResize(args.resize, model_w, model_h);
    bench_opt.preprocess_config.pad_value = { 114, 114, 114 };

    SourcePool sources;
    st = sources.Init(args.src_desc, args.src_memory == "dmabuf");
    if (!st.ok()) {
        return Fail(st, kExitHealthFailed);
    }

    std::unique_ptr<InferenceScheduler> scheduler;
    st = InferenceScheduler::Create(std::move(sched_cfg), scheduler);
    if (!st.ok()) {
        return Fail(st, kExitHealthFailed);
    }

    SchedulerBenchmarkHooks hooks;
    hooks.poll_signal = []() noexcept {
        return g_stop_signal != 0;
    };
    hooks.on_warmup_done = [&] {
#if EDGEFLOW_WITH_RKNN
        timing_before = {};
        for (const auto* b : rknn_backends) {
            const auto t = b->raw_context().GetOutputTiming();
            timing_before.prepare_ms += t.prepare_ms;
            timing_before.run_ms += t.run_ms;
            timing_before.fetch_ms += t.fetch_ms;
        }
#endif
#if EDGEFLOW_WITH_RGA
        rga_runs_before = 0;
        rga_fallbacks_before = 0;
        for (const auto* p : rga_preps) {
            const auto s = p->Stats();
            rga_runs_before += s.rga_runs;
            rga_fallbacks_before += s.cpu_fallbacks;
        }
#endif
    };

    SchedulerBenchmarkReport report;
    hooks.on_measure_done = [&](BackendProfileSummary& profile) {
        (void)profile;
#if EDGEFLOW_WITH_RKNN
        if (!rknn_backends.empty()) {
            profile.enabled = true;
            profile.bound_outputs_enabled = rknn_backends.front()->raw_context().HasBoundOutputs();
            RknnContext::OutputTiming after{};
            std::size_t binds = 0;
            for (const auto* b : rknn_backends) {
                const auto t = b->raw_context().GetOutputTiming();
                after.prepare_ms += t.prepare_ms;
                after.run_ms += t.run_ms;
                after.fetch_ms += t.fetch_ms;
                binds += b->raw_context().BindingCount();
            }
            profile.dma_bindings_total = binds;
            // 暂存原始总毫秒，汇总后除以完成帧数得到单帧均值
            profile.prepare_mean_ms = after.prepare_ms - timing_before.prepare_ms;
            profile.run_mean_ms = after.run_ms - timing_before.run_ms;
            profile.fetch_mean_ms = after.fetch_ms - timing_before.fetch_ms;
        }
#endif
#if EDGEFLOW_WITH_RGA
        if (!rga_preps.empty()) {
            profile.enabled = true;
            std::size_t runs_after = 0;
            std::size_t fb_after = 0;
            for (const auto* p : rga_preps) {
                const auto s = p->Stats();
                runs_after += s.rga_runs;
                fb_after += s.cpu_fallbacks;
            }
            profile.rga_runs_total = runs_after - rga_runs_before;
            profile.rga_fallbacks_total = fb_after - rga_fallbacks_before;
        }
#endif
    };

    st = RunSchedulerBenchmark(
        *scheduler,
        bench_opt,
        [&](std::size_t pattern, std::shared_ptr<void> tracking_owner, Frame& frame) {
            return sources.MakeFrame(pattern, std::move(tracking_owner), frame);
        },
        report,
        hooks
    );
    // 严格先关闭调度器（逆序销毁 Worker / 归还 DMA 槽），再退出
    scheduler->Shutdown(ShutdownMode::Drain);
    scheduler.reset();

    if (!st.ok()) {
        return Fail(st, kExitHealthFailed);
    }

    if (report.backend_profile.enabled && report.completed > 0) {
        const double denom = static_cast<double>(report.completed);
        report.backend_profile.prepare_mean_ms /= denom;
        report.backend_profile.run_mean_ms /= denom;
        report.backend_profile.fetch_mean_ms /= denom;
    }
    if (args.backend == "mock") {
        report.environment.rknn_runtime_source = "mock";
    } else {
        report.environment.rknn_sdk_version = sdk_version;
        report.environment.rknn_driver_version = driver_version;
    }

    const std::string json = report.to_json();
    stdout_guard.Restore();
    if (!args.output_path.empty()) {
        std::ofstream file(args.output_path, std::ios::binary | std::ios::trunc);
        file << json;
        file.flush();
        if (!file) {
            return Fail(Status::IoError("failed to write report to " + args.output_path), kExitHealthFailed);
        }
        PrintSummary(report, args.output_path);
        return kExitOk;
    }

    std::cout << json << std::flush;
    return std::cout ? kExitOk : kExitHealthFailed;
} catch (const std::exception& e) {
    std::cerr << "edgeflow bench scheduler: " << e.what() << '\n';
    return kExitHealthFailed;
}

} // namespace edgeflow::cli
