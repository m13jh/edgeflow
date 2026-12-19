#include "edgeflow/metrics/scheduler_benchmark.h"
#include "edgeflow/core/json_utils.h"
#include "json_report_helpers.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace edgeflow {
namespace {

using Clock = SteadyClock;
using Millis = std::chrono::duration<double, std::milli>;

double DurationMs(SteadyTimePoint start, SteadyTimePoint end) noexcept {
    return Millis(end - start).count();
}

std::optional<std::string> ReadTrimmedLine(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (!in || !std::getline(in, line)) {
        return std::nullopt;
    }
    const auto not_space = [](unsigned char ch) {
        return !std::isspace(ch);
    };
    const auto first = std::find_if(line.begin(), line.end(), not_space);
    const auto last = std::find_if(line.rbegin(), line.rend(), not_space).base();
    if (first >= last) {
        return std::string{};
    }
    return std::string(first, last);
}

std::optional<double> ReadScaledFrequencyMhz(const char* path, double divisor) {
    const auto line = ReadTrimmedLine(path);
    if (!line || line->empty()) {
        return std::nullopt;
    }
    std::istringstream ss(*line);
    double raw = 0.0;
    std::string extra;
    if (!(ss >> raw) || (ss >> extra) || !std::isfinite(raw) || raw < 0.0) {
        return std::nullopt;
    }
    return raw / divisor;
}

std::string ReadOsPrettyName() {
    std::ifstream in("/etc/os-release");
    std::string line;
    while (std::getline(in, line)) {
        constexpr const char* kPrefix = "PRETTY_NAME=";
        if (line.rfind(kPrefix, 0) == 0) {
            std::string val = line.substr(12);
            if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
                val = val.substr(1, val.size() - 2);
            }
            return val;
        }
    }
    return "";
}

void ReadMemInfoMib(double& total_mib, double& avail_mib) {
    std::ifstream in("/proc/meminfo");
    std::string line;
    bool got_total = false;
    bool got_avail = false;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string key;
        std::uint64_t val = 0;
        std::string unit;
        if (row >> key >> val >> unit && unit == "kB") {
            if (key == "MemTotal:") {
                total_mib = static_cast<double>(val) / 1024.0;
                got_total = true;
            } else if (key == "MemAvailable:") {
                avail_mib = static_cast<double>(val) / 1024.0;
                got_avail = true;
            }
        }
        if (got_total && got_avail) {
            break;
        }
    }
}

std::string DetectLoadedLibraryPath(const char* needle) {
    std::ifstream in("/proc/self/maps");
    std::string line;
    while (std::getline(in, line)) {
        const auto pos = line.find(needle);
        if (pos == std::string::npos) {
            continue;
        }
        const auto path_start = line.find('/');
        if (path_start != std::string::npos) {
            std::string path = line.substr(path_start);
            while (!path.empty() && std::isspace(static_cast<unsigned char>(path.back()))) {
                path.pop_back();
            }
            return path;
        }
    }
    return "";
}

// 在计时窗口外刷新线程本地 RSS 统计缓存，减少滞后抖动
Status CollectProcessFresh(ProcessSample& out) {
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size > 0) {
        void* p = ::mmap(nullptr, static_cast<std::size_t>(page_size), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            *static_cast<volatile std::uint8_t*>(p) = 1;
            (void)::munmap(p, static_cast<std::size_t>(page_size));
        }
    }
    return ProcessProbe::CollectSelf(out);
}

void UpdateMax(std::atomic<std::size_t>& target, std::size_t value) noexcept {
    std::size_t cur = target.load(std::memory_order_relaxed);
    while (value > cur && !target.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
    }
}

struct LiveFrameTracker {
    std::atomic<std::size_t> current{ 0 };
    std::atomic<std::size_t> peak{ 0 };

    std::shared_ptr<void> AcquireToken() {
        const std::size_t now = current.fetch_add(1, std::memory_order_acq_rel) + 1;
        UpdateMax(peak, now);
        return std::shared_ptr<void>(this, [](void* ptr) noexcept {
            static_cast<LiveFrameTracker*>(ptr)->current.fetch_sub(1, std::memory_order_acq_rel);
        });
    }
};

enum class BurstPhase : std::uint8_t {
    Steady = 0,
    Burst = 1,
    Recovery = 2,
};

struct GroupCollector {
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t timed_out = 0;
    std::uint64_t dropped = 0;
    std::uint64_t rejected = 0;
    std::vector<double> queue_wait_ms;
    std::vector<double> total_ms;

    void Reserve(std::size_t n) {
        queue_wait_ms.reserve(n);
        total_ms.reserve(n);
    }

    RequestGroupSummary Finalize() const {
        RequestGroupSummary s;
        s.submitted = submitted;
        s.completed = completed;
        s.failed = failed;
        s.cancelled = cancelled;
        s.timed_out = timed_out;
        s.dropped = dropped;
        s.rejected = rejected;
        if (!queue_wait_ms.empty()) {
            (void)ComputeLatencyStats(queue_wait_ms, s.queue_wait);
        }
        if (!total_ms.empty()) {
            (void)ComputeLatencyStats(total_ms, s.total);
        }
        return s;
    }
};

struct StreamLimiter {
    std::mutex mutex;
    std::condition_variable cv;
    std::size_t inflight = 0;

    void Release() {
        std::lock_guard<std::mutex> lock(mutex);
        --inflight;
        cv.notify_one();
    }
};

struct RecoveryPoint {
    double elapsed_after_burst_ms = 0.0;
    double queue_wait_ms = 0.0;
    std::size_t live_frames = 0;
};

struct BenchmarkAccumulator {
    std::mutex mutex;
    std::condition_variable done_cv;

    std::uint64_t pending_callbacks = 0;
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t timed_out = 0;
    std::uint64_t dropped = 0;
    std::uint64_t rejected = 0;
    std::uint64_t on_time_completed = 0;

    std::vector<double> queue_wait_ms;
    std::vector<double> preprocess_ms;
    std::vector<double> infer_ms;
    std::vector<double> total_ms;
    std::vector<double> all_terminal_ms;

    GroupCollector normal_group;
    GroupCollector high_group;
    GroupCollector phase_groups[3];
    std::vector<RecoveryPoint> recovery_points;

    void Reserve(std::size_t expected, bool track_priority, bool track_burst) {
        queue_wait_ms.reserve(expected);
        preprocess_ms.reserve(expected);
        infer_ms.reserve(expected);
        total_ms.reserve(expected);
        all_terminal_ms.reserve(expected);
        if (track_priority) {
            normal_group.Reserve(expected);
            high_group.Reserve(expected / 2 + 16);
        }
        if (track_burst) {
            for (auto& g : phase_groups) {
                g.Reserve(expected / 2 + 16);
            }
            recovery_points.reserve(expected / 2 + 16);
        }
    }
};

void WriteGroupSummary(std::ostringstream& out, const RequestGroupSummary& g) {
    out << "{\"submitted\": " << g.submitted
        << ", \"completed\": " << g.completed
        << ", \"failed\": " << g.failed
        << ", \"cancelled\": " << g.cancelled
        << ", \"timed_out\": " << g.timed_out
        << ", \"dropped\": " << g.dropped
        << ", \"rejected\": " << g.rejected
        << ", \"queue_wait\": ";
    report::WriteLatencyStats(out, g.queue_wait);
    out << ", \"total\": ";
    report::WriteLatencyStats(out, g.total);
    out << "}";
}

} // namespace

const char* SchedulerWorkloadName(SchedulerWorkload workload) noexcept {
    switch (workload) {
    case SchedulerWorkload::Sustained:
        return "sustained";
    case SchedulerWorkload::Burst:
        return "burst";
    default:
        return "unknown";
    }
}

const char* BackpressurePolicyName(BackpressurePolicy policy) noexcept {
    switch (policy) {
    case BackpressurePolicy::Block:
        return "block";
    case BackpressurePolicy::Reject:
        return "reject";
    case BackpressurePolicy::DropOldest:
        return "drop_oldest";
    case BackpressurePolicy::DropNewest:
        return "drop_newest";
    default:
        return "unknown";
    }
}

EnvironmentSnapshot EnvironmentSnapshot::Collect() {
    EnvironmentSnapshot env;
    env.edgeflow_version = EDGEFLOW_VERSION;
    env.git_commit = EDGEFLOW_GIT_COMMIT;
    env.build_type = EDGEFLOW_BUILD_TYPE;
    env.target_arch = EDGEFLOW_TARGET_ARCH;
    env.with_rknn = (EDGEFLOW_WITH_RKNN != 0);
    env.with_rga = (EDGEFLOW_WITH_RGA != 0);
    env.os_release = ReadOsPrettyName();
    struct utsname uts {};
    if (::uname(&uts) == 0) {
        env.kernel_release = uts.release;
        env.hostname = uts.nodename;
    }
    ReadMemInfoMib(env.mem_total_mib, env.mem_available_mib);

    env.npu_freq_mhz = ReadScaledFrequencyMhz("/sys/class/devfreq/27700000.npu/cur_freq", 1e6);
    env.npu_governor = ReadTrimmedLine("/sys/class/devfreq/27700000.npu/governor").value_or("");
    env.cpu0_freq_mhz = ReadScaledFrequencyMhz("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq", 1e3);
    env.cpu0_governor = ReadTrimmedLine("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor").value_or("");
    env.cpu4_freq_mhz = ReadScaledFrequencyMhz("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq", 1e3);
    env.cpu4_governor = ReadTrimmedLine("/sys/devices/system/cpu/cpufreq/policy4/scaling_governor").value_or("");
    env.dmc_freq_mhz = ReadScaledFrequencyMhz("/sys/class/devfreq/dmc/cur_freq", 1e6);
    env.dmc_governor = ReadTrimmedLine("/sys/class/devfreq/dmc/governor").value_or("");

    env.rknn_runtime_path = DetectLoadedLibraryPath("librknnrt.so");
    if (env.rknn_runtime_path.empty()) {
        env.rknn_runtime_source = "none";
    } else if (env.rknn_runtime_path.find("third_party/rknn") != std::string::npos) {
        env.rknn_runtime_source = "bundled";
    } else {
        env.rknn_runtime_source = "system";
    }
    env.rga_api_version = DetectLoadedLibraryPath("librga.so");
    return env;
}

Status RunSchedulerBenchmark(
    InferenceScheduler& scheduler,
    const SchedulerBenchmarkOptions& options,
    const BenchmarkFrameFactory& frame_factory,
    SchedulerBenchmarkReport& out,
    const SchedulerBenchmarkHooks& hooks
) {
    if (options.streams == 0 || options.queue_capacity == 0 || !frame_factory) {
        return Status::InvalidArgument("invalid scheduler benchmark options or frame factory");
    }
    if (options.high_priority_pct > 50) {
        return Status::InvalidArgument("high_priority_pct must be in [0, 50]");
    }
    if (options.workload == SchedulerWorkload::Sustained && options.timed_requests == 0) {
        return Status::InvalidArgument("timed_requests must be >= 1 for sustained workload");
    }
    if (options.workload == SchedulerWorkload::Burst) {
        if (!std::isfinite(options.steady_fps) || options.steady_fps <= 0.0 ||
            !std::isfinite(options.burst_fps) || options.burst_fps <= 0.0 ||
            options.steady_ms == 0 || options.burst_ms == 0 || options.recovery_ms == 0) {
            return Status::InvalidArgument("invalid burst workload parameters");
        }
    }

    auto should_stop = [&]() noexcept {
        if (hooks.stop_flag && hooks.stop_flag->load(std::memory_order_acquire)) {
            return true;
        }
        if (hooks.poll_signal && hooks.poll_signal()) {
            return true;
        }
        return false;
    };

    try {
        SchedulerBenchmarkReport report;
        report.environment = EnvironmentSnapshot::Collect();
        report.options = options;
        report.telemetry_before = SystemProbe::CollectHardwareSnapshot();

        // 1. 预热阶段：让 DMA 绑定、输出缓冲复用与内核页表进入稳态
        if (options.warmup_requests > 0) {
            LiveFrameTracker warmup_tracker;
            std::mutex wm_mu;
            std::condition_variable wm_cv;
            std::size_t wm_pending = 0;
            std::size_t wm_failed = 0;
            for (std::size_t i = 0; i < options.warmup_requests && !should_stop(); ++i) {
                InferenceRequest req;
                req.source_id = "warmup";
                req.trace_id = "warmup_" + std::to_string(i);
                req.preprocess_config = options.preprocess_config;
                Status st = frame_factory(i & 1u, warmup_tracker.AcquireToken(), req.frame);
                if (!st.ok()) {
                    return st;
                }
                {
                    std::lock_guard<std::mutex> lock(wm_mu);
                    ++wm_pending;
                }
                Status sub = scheduler.Submit(std::move(req), [&](InferenceOutput&& o) {
                    std::lock_guard<std::mutex> lock(wm_mu);
                    if (o.final_state == RequestState::Failed) {
                        ++wm_failed;
                    }
                    if (--wm_pending == 0) {
                        wm_cv.notify_all();
                    }
                });
                if (!sub.ok()) {
                    std::lock_guard<std::mutex> lock(wm_mu);
                    --wm_pending;
                }
            }
            {
                std::unique_lock<std::mutex> lock(wm_mu);
                wm_cv.wait(lock, [&] {
                    return wm_pending == 0;
                });
            }
            if (wm_failed > 0 && scheduler.IsCircuitOpen()) {
                return Status::Unavailable("scheduler circuit opened during warmup");
            }
        }

        if (hooks.on_warmup_done) {
            hooks.on_warmup_done();
        }

        // 2. 预分配采样容器，消除正式压测窗口内的按需缺页噪声
        const bool track_priority = (options.high_priority_pct > 0);
        const bool track_burst = (options.workload == SchedulerWorkload::Burst);
        std::size_t planned_requests = options.timed_requests;
        if (track_burst) {
            const double est = options.steady_fps * (static_cast<double>(options.steady_ms) / 1000.0) +
                               options.burst_fps * (static_cast<double>(options.burst_ms) / 1000.0) +
                               options.steady_fps * (static_cast<double>(options.recovery_ms) / 1000.0);
            planned_requests = static_cast<std::size_t>(std::ceil(est)) + options.streams * 4;
        }
        BenchmarkAccumulator acc;
        acc.Reserve(planned_requests, track_priority, track_burst);
        LiveFrameTracker tracker;

        const auto sched_metrics_before = scheduler.Metrics();
        ProcessSample dummy;
        (void)ProcessProbe::CollectSelf(dummy);
        Status proc_st = CollectProcessFresh(report.process_before);
        if (!proc_st.ok()) {
            return proc_st;
        }

        std::atomic<bool> active_sampled{ false };
        std::atomic<std::uint64_t> global_seq{ 0 };
        std::atomic<std::uint64_t> target_counter{ 0 };
        std::atomic<std::uint64_t> paced_skipped{ 0 };
        std::atomic<bool> frame_error_flag{ false };
        std::mutex frame_error_mu;
        Status frame_error = Status::Ok();

        const auto wall_start = Clock::now();
        const auto burst_phase_start = wall_start + std::chrono::milliseconds(options.steady_ms);
        const auto recovery_phase_start = burst_phase_start + std::chrono::milliseconds(options.burst_ms);
        const auto burst_wall_end = recovery_phase_start + std::chrono::milliseconds(options.recovery_ms);

        // 统一提交辅助函数（线程安全）
        auto submit_one = [&](std::size_t stream_idx,
                              std::uint64_t seq,
                              BurstPhase phase,
                              std::function<void()> on_stream_done) {
            const bool is_high = track_priority && ((seq % 100u) < options.high_priority_pct);
            InferenceRequest req;
            req.source_id = "stream_" + std::to_string(stream_idx);
            req.trace_id = std::to_string(seq);
            req.priority = is_high ? RequestPriority::High : RequestPriority::Normal;
            req.preprocess_config = options.preprocess_config;
            if (options.deadline_ms > 0) {
                req.deadline = Clock::now() + std::chrono::milliseconds(options.deadline_ms);
            }
            Status fst = frame_factory(static_cast<std::size_t>((stream_idx + seq) & 1u), tracker.AcquireToken(), req.frame);
            if (!fst.ok()) {
                if (!frame_error_flag.exchange(true)) {
                    std::lock_guard<std::mutex> lock(frame_error_mu);
                    frame_error = fst;
                }
                if (on_stream_done) {
                    on_stream_done();
                }
                return;
            }

            {
                std::lock_guard<std::mutex> lock(acc.mutex);
                ++acc.submitted;
                ++acc.pending_callbacks;
                if (track_priority) {
                    ++(is_high ? acc.high_group.submitted : acc.normal_group.submitted);
                }
                if (track_burst) {
                    ++acc.phase_groups[static_cast<std::size_t>(phase)].submitted;
                }
            }

            const auto submit_ts = Clock::now();
            Status sub = scheduler.Submit(
                std::move(req),
                [&, is_high, phase, on_stream_done](InferenceOutput&& output) {
                    const auto now = Clock::now();
                    const double qw = output.timings.dequeue_time ? output.timings.QueueWaitMs() : -1.0;
                    const double prep = output.timings.preprocess_end_time ? output.timings.PreprocessMs() : -1.0;
                    const double inf = output.timings.infer_end_time ? output.timings.InferMs() : -1.0;
                    const double tot = output.timings.TotalMs();
                    const std::size_t live_now = tracker.current.load(std::memory_order_acquire);

                    {
                        std::lock_guard<std::mutex> lock(acc.mutex);
                        if (tot >= 0.0) {
                            acc.all_terminal_ms.push_back(tot);
                        }
                        auto record_group = [&](GroupCollector& g) {
                            switch (output.final_state) {
                            case RequestState::Completed:
                                ++g.completed;
                                if (qw >= 0.0) {
                                    g.queue_wait_ms.push_back(qw);
                                }
                                if (tot >= 0.0) {
                                    g.total_ms.push_back(tot);
                                }
                                break;
                            case RequestState::Failed:
                                ++g.failed;
                                break;
                            case RequestState::Cancelled:
                                ++g.cancelled;
                                break;
                            case RequestState::TimedOut:
                                ++g.timed_out;
                                break;
                            case RequestState::Dropped:
                                ++g.dropped;
                                break;
                            default:
                                ++g.failed;
                                break;
                            }
                        };
                        switch (output.final_state) {
                        case RequestState::Completed:
                            ++acc.completed;
                            if (qw >= 0.0) {
                                acc.queue_wait_ms.push_back(qw);
                            }
                            if (prep >= 0.0) {
                                acc.preprocess_ms.push_back(prep);
                            }
                            if (inf >= 0.0) {
                                acc.infer_ms.push_back(inf);
                            }
                            if (tot >= 0.0) {
                                acc.total_ms.push_back(tot);
                                if (options.deadline_ms > 0 && tot <= static_cast<double>(options.deadline_ms)) {
                                    ++acc.on_time_completed;
                                }
                            }
                            if (track_burst && now >= recovery_phase_start && qw >= 0.0) {
                                acc.recovery_points.push_back(
                                    { DurationMs(recovery_phase_start, now), qw, live_now }
                                );
                            }
                            break;
                        case RequestState::Failed:
                            ++acc.failed;
                            break;
                        case RequestState::Cancelled:
                            ++acc.cancelled;
                            break;
                        case RequestState::TimedOut:
                            ++acc.timed_out;
                            break;
                        case RequestState::Dropped:
                            ++acc.dropped;
                            break;
                        default:
                            ++acc.failed;
                            break;
                        }
                        if (track_priority) {
                            record_group(is_high ? acc.high_group : acc.normal_group);
                        }
                        if (track_burst) {
                            record_group(acc.phase_groups[static_cast<std::size_t>(phase)]);
                        }
                        if (--acc.pending_callbacks == 0) {
                            acc.done_cv.notify_all();
                        }
                    }
                    if (on_stream_done) {
                        on_stream_done();
                    }
                }
            );

            if (!sub.ok()) {
                const double rej_ms = DurationMs(submit_ts, Clock::now());
                {
                    std::lock_guard<std::mutex> lock(acc.mutex);
                    ++acc.rejected;
                    acc.all_terminal_ms.push_back(rej_ms);
                    if (track_priority) {
                        ++(is_high ? acc.high_group.rejected : acc.normal_group.rejected);
                    }
                    if (track_burst) {
                        ++acc.phase_groups[static_cast<std::size_t>(phase)].rejected;
                    }
                    if (--acc.pending_callbacks == 0) {
                        acc.done_cv.notify_all();
                    }
                }
                if (on_stream_done) {
                    on_stream_done();
                }
            }
        };

        // 3. 启动并发生产者流
        std::vector<std::thread> producers;
        producers.reserve(options.streams);
        std::atomic<std::size_t> producers_done{ 0 };
        std::mutex prod_done_mu;
        std::condition_variable prod_done_cv;
        auto mark_producer_done = [&] {
            if (producers_done.fetch_add(1, std::memory_order_acq_rel) + 1 == options.streams) {
                std::lock_guard<std::mutex> lock(prod_done_mu);
                prod_done_cv.notify_all();
            }
        };
        const std::uint64_t mid_seq = options.timed_requests / 2;

        if (options.workload == SchedulerWorkload::Sustained) {
            target_counter.store(options.timed_requests, std::memory_order_relaxed);
            for (std::size_t s = 0; s < options.streams; ++s) {
                producers.emplace_back([&, s] {
                    const std::size_t cap = options.inflight_per_stream;
                    auto limiter = (cap > 0) ? std::make_shared<StreamLimiter>() : nullptr;

                    while (!should_stop() && !frame_error_flag.load(std::memory_order_relaxed)) {
                        if (limiter) {
                            std::unique_lock<std::mutex> lock(limiter->mutex);
                            limiter->cv.wait(lock, [&] {
                                return limiter->inflight < cap || should_stop();
                            });
                            if (should_stop()) {
                                break;
                            }
                            ++limiter->inflight;
                        }
                        const std::uint64_t seq = global_seq.fetch_add(1, std::memory_order_relaxed);
                        if (seq >= options.timed_requests) {
                            if (limiter) {
                                limiter->Release();
                            }
                            break;
                        }
                        if (seq == mid_seq && !active_sampled.exchange(true)) {
                            report.telemetry_active = SystemProbe::CollectHardwareSnapshot();
                        }
                        std::function<void()> on_done;
                        if (limiter) {
                            on_done = [limiter] {
                                limiter->Release();
                            };
                        }
                        submit_one(s, seq, BurstPhase::Steady, std::move(on_done));
                    }
                    if (limiter) {
                        std::unique_lock<std::mutex> lock(limiter->mutex);
                        limiter->cv.wait(lock, [&] {
                            return limiter->inflight == 0;
                        });
                    }
                    mark_producer_done();
                });
            }
        } else {
            // Burst 三段式开环发包：Steady -> Burst -> Recovery
            struct PhaseSpec {
                BurstPhase phase;
                SteadyTimePoint start;
                SteadyTimePoint end;
                double stream_fps;
            };
            const double steady_stream_fps = options.steady_fps / static_cast<double>(options.streams);
            const double burst_stream_fps = options.burst_fps / static_cast<double>(options.streams);
            const PhaseSpec phases[3] = {
                { BurstPhase::Steady, wall_start, burst_phase_start, steady_stream_fps },
                { BurstPhase::Burst, burst_phase_start, recovery_phase_start, burst_stream_fps },
                { BurstPhase::Recovery, recovery_phase_start, burst_wall_end, steady_stream_fps },
            };
            for (std::size_t s = 0; s < options.streams; ++s) {
                producers.emplace_back([&, s] {
                    const double phase_offset_frac = static_cast<double>(s) / static_cast<double>(options.streams);
                    for (const auto& ph : phases) {
                        if (should_stop() || frame_error_flag.load(std::memory_order_relaxed)) {
                            break;
                        }
                        const double dur_sec = std::chrono::duration<double>(ph.end - ph.start).count();
                        const std::size_t planned_in_phase =
                            std::max<std::size_t>(1, static_cast<std::size_t>(std::floor(dur_sec * ph.stream_fps)));
                        target_counter.fetch_add(planned_in_phase, std::memory_order_relaxed);
                        const double interval_ns = 1e9 / ph.stream_fps;
                        for (std::size_t k = 0; k < planned_in_phase; ++k) {
                            if (should_stop() || frame_error_flag.load(std::memory_order_relaxed)) {
                                break;
                            }
                            const auto target_tp =
                                ph.start +
                                std::chrono::nanoseconds(
                                    static_cast<std::int64_t>((static_cast<double>(k) + phase_offset_frac) * interval_ns)
                                );
                            if (target_tp >= ph.end) {
                                paced_skipped.fetch_add(1, std::memory_order_relaxed);
                                continue;
                            }
                            auto now = Clock::now();
                            if (now < target_tp) {
                                // 分段小睡，保证收到 SIGTERM 时毫秒级响应
                                while (now < target_tp && !should_stop()) {
                                    const auto remain = target_tp - now;
                                    const auto slice = std::min<SteadyClock::duration>(
                                        remain,
                                        std::chrono::milliseconds(10)
                                    );
                                    std::this_thread::sleep_for(slice);
                                    now = Clock::now();
                                }
                                if (should_stop()) {
                                    break;
                                }
                            } else if (now >= ph.end) {
                                // 典型场景：Block 背压把生产者阻塞超过了本阶段截止时间
                                paced_skipped.fetch_add(planned_in_phase - k, std::memory_order_relaxed);
                                break;
                            }
                            if (ph.phase == BurstPhase::Burst && !active_sampled.exchange(true)) {
                                report.telemetry_active = SystemProbe::CollectHardwareSnapshot();
                            }
                            const std::uint64_t seq = global_seq.fetch_add(1, std::memory_order_relaxed);
                            submit_one(s, seq, ph.phase, nullptr);
                        }
                    }
                    mark_producer_done();
                });
            }
        }

        // 主线程监控外部中断信号：若收到 SIGTERM/SIGINT 立刻 Abort 队列唤醒可能阻塞在 Block Push 的生产者
        bool interrupted = false;
        {
            std::unique_lock<std::mutex> lock(prod_done_mu);
            while (producers_done.load(std::memory_order_acquire) < options.streams) {
                if (should_stop()) {
                    interrupted = true;
                    lock.unlock();
                    scheduler.Shutdown(ShutdownMode::CancelQueued);
                    break;
                }
                prod_done_cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return producers_done.load(std::memory_order_acquire) >= options.streams;
                });
            }
        }

        for (auto& t : producers) {
            t.join();
        }

        if (!interrupted && should_stop()) {
            interrupted = true;
            scheduler.Shutdown(ShutdownMode::CancelQueued);
        }
        report.interrupted_by_signal = interrupted;

        {
            std::unique_lock<std::mutex> lock(acc.mutex);
            acc.done_cv.wait(lock, [&] {
                return acc.pending_callbacks == 0;
            });
        }
        const auto wall_end = Clock::now();

        if (frame_error_flag.load(std::memory_order_relaxed)) {
            return frame_error;
        }
        if (!active_sampled.load(std::memory_order_relaxed)) {
            report.telemetry_active = SystemProbe::CollectHardwareSnapshot();
        }

        // 4. 在 Workers 闲置、尚未 Shutdown 前采集进程资源、调度器快照与后端分段计时
        proc_st = CollectProcessFresh(report.process_after);
        if (!proc_st.ok()) {
            return proc_st;
        }
        report.telemetry_after = SystemProbe::CollectHardwareSnapshot();
        if (!interrupted && hooks.on_measure_done) {
            hooks.on_measure_done(report.backend_profile);
        }

        const auto sched_metrics_after = scheduler.Metrics();
        report.total_wall_ms = DurationMs(wall_start, wall_end);
        report.target_requests = target_counter.load(std::memory_order_relaxed);
        report.paced_skipped = paced_skipped.load(std::memory_order_relaxed);

        report.submitted = acc.submitted;
        report.completed = acc.completed;
        report.failed = acc.failed;
        report.cancelled = acc.cancelled;
        report.timed_out = acc.timed_out;
        report.dropped = acc.dropped;
        report.rejected = acc.rejected;
        report.in_flight_after = sched_metrics_after.in_flight;
        report.queue_current_size_after = sched_metrics_after.queue.current_size;
        report.queue_peak_size = sched_metrics_after.queue.peak_size;
        report.live_frames_after = tracker.current.load(std::memory_order_acquire);
        report.peak_live_frames = tracker.peak.load(std::memory_order_acquire);
        report.circuit_open = sched_metrics_after.circuit_open;
        report.backend_timeouts = sched_metrics_after.backend_timeouts - sched_metrics_before.backend_timeouts;
        report.circuit_reason = sched_metrics_after.circuit_reason;

        // 队列统计取正式压测窗口增量
        report.queue_stats.current_size = sched_metrics_after.queue.current_size;
        report.queue_stats.peak_size = sched_metrics_after.queue.peak_size;
        report.queue_stats.pushed_count = sched_metrics_after.queue.pushed_count - sched_metrics_before.queue.pushed_count;
        report.queue_stats.popped_count = sched_metrics_after.queue.popped_count - sched_metrics_before.queue.popped_count;
        report.queue_stats.rejected_count = sched_metrics_after.queue.rejected_count - sched_metrics_before.queue.rejected_count;
        report.queue_stats.dropped_oldest_count =
            sched_metrics_after.queue.dropped_oldest_count - sched_metrics_before.queue.dropped_oldest_count;
        report.queue_stats.dropped_newest_count =
            sched_metrics_after.queue.dropped_newest_count - sched_metrics_before.queue.dropped_newest_count;
        report.queue_stats.expired_count = sched_metrics_after.queue.expired_count - sched_metrics_before.queue.expired_count;
        report.queue_stats.cancelled_count = sched_metrics_after.queue.cancelled_count - sched_metrics_before.queue.cancelled_count;
        report.queue_stats.aborted_count = sched_metrics_after.queue.aborted_count - sched_metrics_before.queue.aborted_count;
        report.queue_stats.closed = sched_metrics_after.queue.closed;

        if (report.total_wall_ms > 0.0) {
            report.completed_fps = static_cast<double>(report.completed) * 1000.0 / report.total_wall_ms;
            report.submitted_fps = static_cast<double>(report.submitted) * 1000.0 / report.total_wall_ms;
        }
        const std::uint64_t terminal_sum =
            report.completed + report.failed + report.cancelled + report.timed_out + report.dropped + report.rejected;
        report.conservation_ok =
            (report.submitted == terminal_sum) &&
            (report.in_flight_after == 0) &&
            (report.queue_current_size_after == 0) &&
            (report.live_frames_after == 0);

        const std::uint64_t sched_delta_sub = sched_metrics_after.submitted - sched_metrics_before.submitted;
        const std::uint64_t sched_delta_comp = sched_metrics_after.completed - sched_metrics_before.completed;
        const std::uint64_t sched_delta_drop = sched_metrics_after.dropped - sched_metrics_before.dropped;
        const std::uint64_t sched_delta_rej = sched_metrics_after.rejected - sched_metrics_before.rejected;
        const std::uint64_t sched_delta_to = sched_metrics_after.timed_out - sched_metrics_before.timed_out;
        const std::uint64_t sched_delta_can = sched_metrics_after.cancelled - sched_metrics_before.cancelled;
        const std::uint64_t sched_delta_fail = sched_metrics_after.failed - sched_metrics_before.failed;
        report.scheduler_metrics_match =
            (sched_delta_sub == report.submitted) &&
            (sched_delta_comp == report.completed) &&
            (sched_delta_drop == report.dropped) &&
            (sched_delta_rej == report.rejected) &&
            (sched_delta_to == report.timed_out) &&
            (sched_delta_can == report.cancelled) &&
            (sched_delta_fail == report.failed);

        if (report.submitted > 0) {
            const std::uint64_t non_completed = report.submitted - report.completed;
            report.drop_rate_pct = static_cast<double>(non_completed) * 100.0 / static_cast<double>(report.submitted);
        }

        if (!acc.queue_wait_ms.empty()) {
            (void)ComputeLatencyStats(acc.queue_wait_ms, report.queue_wait);
        }
        if (!acc.preprocess_ms.empty()) {
            (void)ComputeLatencyStats(acc.preprocess_ms, report.preprocess);
        }
        if (!acc.infer_ms.empty()) {
            (void)ComputeLatencyStats(acc.infer_ms, report.infer);
        }
        if (!acc.total_ms.empty()) {
            (void)ComputeLatencyStats(acc.total_ms, report.total);
        }
        if (!acc.all_terminal_ms.empty()) {
            (void)ComputeLatencyStats(acc.all_terminal_ms, report.all_terminal_total);
        }

        if (options.deadline_ms > 0) {
            GoodputSummary gp;
            gp.deadline_ms = options.deadline_ms;
            gp.on_time_completed = acc.on_time_completed;
            if (report.total_wall_ms > 0.0) {
                gp.goodput_fps = static_cast<double>(gp.on_time_completed) * 1000.0 / report.total_wall_ms;
            }
            if (report.submitted > 0) {
                gp.goodput_ratio_pct =
                    static_cast<double>(gp.on_time_completed) * 100.0 / static_cast<double>(report.submitted);
            }
            if (report.completed > 0) {
                gp.on_time_of_completed_pct =
                    static_cast<double>(gp.on_time_completed) * 100.0 / static_cast<double>(report.completed);
            }
            report.goodput = gp;
        }

        if (track_priority) {
            PrioritySummary ps;
            ps.normal = acc.normal_group.Finalize();
            ps.high = acc.high_group.Finalize();
            report.priority = std::move(ps);
        }

        if (track_burst) {
            BurstSummary bs;
            bs.steady = acc.phase_groups[0].Finalize();
            bs.burst = acc.phase_groups[1].Finalize();
            bs.recovery = acc.phase_groups[2].Finalize();
            const double steady_ref = bs.steady.queue_wait.count > 0 ? bs.steady.queue_wait.p95_ms : 5.0;
            bs.recovery_threshold_ms = std::max(20.0, steady_ref * 2.0);
            std::sort(
                acc.recovery_points.begin(),
                acc.recovery_points.end(),
                [](const RecoveryPoint& a, const RecoveryPoint& b) {
                    return a.elapsed_after_burst_ms < b.elapsed_after_burst_ms;
                }
            );
            // 连续 3 个完成样本同时满足无排队积压（在途帧 <= workers + 1）且排队延迟回落到阈值内，视为稳态恢复
            std::size_t consecutive = 0;
            double first_good_ms = 0.0;
            const std::size_t drained_live_limit = std::max<std::size_t>(1, options.workers) + 1;
            for (const auto& pt : acc.recovery_points) {
                if (pt.live_frames <= drained_live_limit && pt.queue_wait_ms <= bs.recovery_threshold_ms) {
                    if (consecutive == 0) {
                        first_good_ms = pt.elapsed_after_burst_ms;
                    }
                    if (++consecutive >= 3) {
                        bs.recovered = true;
                        bs.burst_recovery_ms = first_good_ms;
                        break;
                    }
                } else {
                    consecutive = 0;
                }
            }
            report.burst = std::move(bs);
        }

        report.process_delta = ProcessProbe::ComputeDelta(report.process_before, report.process_after, report.total_wall_ms);
        out = std::move(report);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

std::string SchedulerBenchmarkReport::to_json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(15) << std::boolalpha;
    out << "{\n"
        << "  \"environment\": {\n"
        << "    \"edgeflow_version\": " << JsonQuote(environment.edgeflow_version) << ",\n"
        << "    \"git_commit\": " << JsonQuote(environment.git_commit) << ",\n"
        << "    \"build_type\": " << JsonQuote(environment.build_type) << ",\n"
        << "    \"target_arch\": " << JsonQuote(environment.target_arch) << ",\n"
        << "    \"with_rknn\": " << environment.with_rknn << ",\n"
        << "    \"with_rga\": " << environment.with_rga << ",\n"
        << "    \"os_release\": " << JsonQuote(environment.os_release) << ",\n"
        << "    \"kernel_release\": " << JsonQuote(environment.kernel_release) << ",\n"
        << "    \"hostname\": " << JsonQuote(environment.hostname) << ",\n"
        << "    \"mem_total_mib\": " << environment.mem_total_mib << ",\n"
        << "    \"mem_available_mib\": " << environment.mem_available_mib << ",\n"
        << "    \"npu_freq_mhz\": ";
    report::WriteOptionalNumber(out, environment.npu_freq_mhz);
    out << ",\n    \"npu_governor\": " << JsonQuote(environment.npu_governor) << ",\n"
        << "    \"cpu0_freq_mhz\": ";
    report::WriteOptionalNumber(out, environment.cpu0_freq_mhz);
    out << ",\n    \"cpu0_governor\": " << JsonQuote(environment.cpu0_governor) << ",\n"
        << "    \"cpu4_freq_mhz\": ";
    report::WriteOptionalNumber(out, environment.cpu4_freq_mhz);
    out << ",\n    \"cpu4_governor\": " << JsonQuote(environment.cpu4_governor) << ",\n"
        << "    \"dmc_freq_mhz\": ";
    report::WriteOptionalNumber(out, environment.dmc_freq_mhz);
    out << ",\n    \"dmc_governor\": " << JsonQuote(environment.dmc_governor) << ",\n"
        << "    \"rknn_sdk_version\": " << JsonQuote(environment.rknn_sdk_version) << ",\n"
        << "    \"rknn_driver_version\": " << JsonQuote(environment.rknn_driver_version) << ",\n"
        << "    \"rknn_runtime_source\": " << JsonQuote(environment.rknn_runtime_source) << ",\n"
        << "    \"rknn_runtime_path\": " << JsonQuote(environment.rknn_runtime_path) << ",\n"
        << "    \"rga_api_version\": " << JsonQuote(environment.rga_api_version) << "\n"
        << "  },\n";

    out << "  \"options\": {\n"
        << "    \"backend\": " << JsonQuote(options.backend_name) << ",\n"
        << "    \"model_path\": " << JsonQuote(options.model_path) << ",\n"
        << "    \"model_sha256\": " << JsonQuote(options.model_sha256) << ",\n"
        << "    \"model_load_ms\": " << options.model_load_ms << ",\n"
        << "    \"load_vm_rss_delta_kib\": " << options.load_vm_rss_delta_kib << ",\n"
        << "    \"workers\": " << options.workers << ",\n"
        << "    \"core_masks\": [";
    for (std::size_t i = 0; i < options.core_masks.size(); ++i) {
        out << (i ? ", " : "") << JsonQuote(options.core_masks[i]);
    }
    out << "],\n"
        << "    \"context_mode\": " << JsonQuote(options.context_mode) << ",\n"
        << "    \"output_mode\": " << JsonQuote(options.output_mode) << ",\n"
        << "    \"bind_native_outputs\": " << options.bind_native_outputs << ",\n"
        << "    \"preprocess\": " << JsonQuote(options.preprocess_backend) << ",\n"
        << "    \"resize_mode\": " << JsonQuote(ResizeModeName(options.preprocess_config.resize_mode)) << ",\n"
        << "    \"src_width\": " << options.src_desc.width << ",\n"
        << "    \"src_height\": " << options.src_desc.height << ",\n"
        << "    \"src_format\": " << JsonQuote(PixelFormatName(options.src_desc.format)) << ",\n"
        << "    \"src_memory\": " << JsonQuote(options.src_memory) << ",\n"
        << "    \"zero_copy\": " << options.zero_copy << ",\n"
        << "    \"streams\": " << options.streams << ",\n"
        << "    \"inflight_per_stream\": " << options.inflight_per_stream << ",\n"
        << "    \"queue_capacity\": " << options.queue_capacity << ",\n"
        << "    \"backpressure\": " << JsonQuote(BackpressurePolicyName(options.policy)) << ",\n"
        << "    \"workload\": " << JsonQuote(SchedulerWorkloadName(options.workload)) << ",\n"
        << "    \"warmup_requests\": " << options.warmup_requests << ",\n"
        << "    \"timed_requests\": " << options.timed_requests << ",\n"
        << "    \"deadline_ms\": " << options.deadline_ms << ",\n"
        << "    \"high_priority_pct\": " << options.high_priority_pct;
    if (options.workload == SchedulerWorkload::Burst) {
        out << ",\n"
            << "    \"steady_fps\": " << options.steady_fps << ",\n"
            << "    \"burst_fps\": " << options.burst_fps << ",\n"
            << "    \"steady_ms\": " << options.steady_ms << ",\n"
            << "    \"burst_ms\": " << options.burst_ms << ",\n"
            << "    \"recovery_ms\": " << options.recovery_ms;
    }
    out << "\n  },\n";

    out << "  \"results\": {\n"
        << "    \"throughput\": {\n"
        << "      \"total_wall_ms\": " << total_wall_ms << ",\n"
        << "      \"completed_fps\": " << completed_fps << ",\n"
        << "      \"submitted_fps\": " << submitted_fps << "\n"
        << "    },\n"
        << "    \"counts\": {\n"
        << "      \"target_requests\": " << target_requests << ",\n"
        << "      \"submitted\": " << submitted << ",\n"
        << "      \"completed\": " << completed << ",\n"
        << "      \"failed\": " << failed << ",\n"
        << "      \"cancelled\": " << cancelled << ",\n"
        << "      \"timed_out\": " << timed_out << ",\n"
        << "      \"dropped\": " << dropped << ",\n"
        << "      \"rejected\": " << rejected << ",\n"
        << "      \"paced_skipped\": " << paced_skipped << ",\n"
        << "      \"drop_rate_pct\": " << drop_rate_pct << ",\n"
        << "      \"conservation_ok\": " << conservation_ok << ",\n"
        << "      \"scheduler_metrics_match\": " << scheduler_metrics_match << ",\n"
        << "      \"interrupted_by_signal\": " << interrupted_by_signal << ",\n"
        << "      \"in_flight_after\": " << in_flight_after << ",\n"
        << "      \"queue_current_size_after\": " << queue_current_size_after << ",\n"
        << "      \"queue_peak_size\": " << queue_peak_size << ",\n"
        << "      \"live_frames_after\": " << live_frames_after << ",\n"
        << "      \"peak_live_frames\": " << peak_live_frames << "\n"
        << "    },\n"
        << "    \"queue_stats\": {\n"
        << "      \"pushed_count\": " << queue_stats.pushed_count << ",\n"
        << "      \"popped_count\": " << queue_stats.popped_count << ",\n"
        << "      \"rejected_count\": " << queue_stats.rejected_count << ",\n"
        << "      \"dropped_oldest_count\": " << queue_stats.dropped_oldest_count << ",\n"
        << "      \"dropped_newest_count\": " << queue_stats.dropped_newest_count << ",\n"
        << "      \"expired_count\": " << queue_stats.expired_count << ",\n"
        << "      \"cancelled_count\": " << queue_stats.cancelled_count << ",\n"
        << "      \"aborted_count\": " << queue_stats.aborted_count << ",\n"
        << "      \"peak_size\": " << queue_stats.peak_size << "\n"
        << "    },\n"
        << "    \"latency\": {\n"
        << "      \"queue_wait\": ";
    report::WriteLatencyStats(out, queue_wait);
    out << ",\n      \"preprocess\": ";
    report::WriteLatencyStats(out, preprocess);
    out << ",\n      \"infer\": ";
    report::WriteLatencyStats(out, infer);
    out << ",\n      \"total\": ";
    report::WriteLatencyStats(out, total);
    out << ",\n      \"all_terminal_total\": ";
    report::WriteLatencyStats(out, all_terminal_total);
    out << "\n    }";

    if (goodput) {
        out << ",\n    \"goodput\": {\n"
            << "      \"deadline_ms\": " << goodput->deadline_ms << ",\n"
            << "      \"on_time_completed\": " << goodput->on_time_completed << ",\n"
            << "      \"goodput_fps\": " << goodput->goodput_fps << ",\n"
            << "      \"goodput_ratio_pct\": " << goodput->goodput_ratio_pct << ",\n"
            << "      \"on_time_of_completed_pct\": " << goodput->on_time_of_completed_pct << "\n"
            << "    }";
    }
    if (backend_profile.enabled) {
        out << ",\n    \"backend_profile\": {\n"
            << "      \"bound_outputs_enabled\": " << backend_profile.bound_outputs_enabled << ",\n"
            << "      \"prepare_mean_ms\": " << backend_profile.prepare_mean_ms << ",\n"
            << "      \"run_mean_ms\": " << backend_profile.run_mean_ms << ",\n"
            << "      \"fetch_mean_ms\": " << backend_profile.fetch_mean_ms << ",\n"
            << "      \"dma_bindings_total\": " << backend_profile.dma_bindings_total << ",\n"
            << "      \"rga_runs_total\": " << backend_profile.rga_runs_total << ",\n"
            << "      \"rga_fallbacks_total\": " << backend_profile.rga_fallbacks_total << "\n"
            << "    }";
    }
    if (priority) {
        out << ",\n    \"priority_breakdown\": {\n"
            << "      \"normal\": ";
        WriteGroupSummary(out, priority->normal);
        out << ",\n      \"high\": ";
        WriteGroupSummary(out, priority->high);
        out << "\n    }";
    }
    if (burst) {
        out << ",\n    \"burst_phases\": {\n"
            << "      \"steady\": ";
        WriteGroupSummary(out, burst->steady);
        out << ",\n      \"burst\": ";
        WriteGroupSummary(out, burst->burst);
        out << ",\n      \"recovery\": ";
        WriteGroupSummary(out, burst->recovery);
        out << ",\n      \"recovery_threshold_ms\": " << burst->recovery_threshold_ms
            << ",\n      \"burst_recovery_ms\": ";
        report::WriteOptionalNumber(out, burst->burst_recovery_ms);
        out << ",\n      \"recovered\": " << burst->recovered << "\n"
            << "    }";
    }
    out << ",\n    \"circuit_breaker\": {\n"
        << "      \"circuit_open\": " << circuit_open << ",\n"
        << "      \"backend_timeouts\": " << backend_timeouts << ",\n"
        << "      \"circuit_reason\": " << JsonQuote(circuit_reason) << "\n"
        << "    }\n"
        << "  },\n";

    out << "  \"process\": {\n"
        << "    \"before\": ";
    report::WriteProcessSample(out, process_before);
    out << ",\n    \"after\": ";
    report::WriteProcessSample(out, process_after);
    out << ",\n    \"delta\": ";
    report::WriteProcessDelta(out, process_delta);
    out << "\n  },\n";

    out << "  \"telemetry\": {\n"
        << "    \"before\": ";
    report::WriteHardwareSnapshot(out, telemetry_before);
    out << ",\n    \"active\": ";
    report::WriteHardwareSnapshot(out, telemetry_active);
    out << ",\n    \"after\": ";
    report::WriteHardwareSnapshot(out, telemetry_after);
    out << "\n  }\n"
        << "}\n";
    return out.str();
}

} // namespace edgeflow
