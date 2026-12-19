#pragma once

#include "edgeflow/core/latency_stats.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/status.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"
#include "edgeflow/scheduler/bounded_queue.h"
#include "edgeflow/scheduler/request.h"
#include "edgeflow/scheduler/scheduler.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace edgeflow {

enum class SchedulerWorkload {
    Sustained = 0, // 闭环稳态多路并发压测（B4/B5、扩展性）
    Burst,         // 三段式开环压测：steady -> burst -> recovery（背压与恢复对照）
};

const char* SchedulerWorkloadName(SchedulerWorkload workload) noexcept;
const char* BackpressurePolicyName(BackpressurePolicy policy) noexcept;

// 运行时硬件与系统环境快照（自动写入每份压测 JSON，确保基线口径可审计、可复现）
struct EnvironmentSnapshot {
    std::string edgeflow_version;
    std::string git_commit;
    std::string build_type;
    std::string target_arch;
    bool with_rknn = false;
    bool with_rga = false;
    std::string os_release;
    std::string kernel_release;
    std::string hostname;
    double mem_total_mib = 0.0;
    double mem_available_mib = 0.0;
    std::optional<double> npu_freq_mhz;
    std::string npu_governor;
    std::optional<double> cpu0_freq_mhz;
    std::string cpu0_governor;
    std::optional<double> cpu4_freq_mhz;
    std::string cpu4_governor;
    std::optional<double> dmc_freq_mhz;
    std::string dmc_governor;
    std::string rknn_sdk_version;
    std::string rknn_driver_version;
    std::string rknn_runtime_path;
    std::string rknn_runtime_source; // "bundled" | "system" | "mock" | "unknown"
    std::string rga_api_version;

    static EnvironmentSnapshot Collect();
};

// 按阶段（steady/burst/recovery）或优先级（normal/high）细分统计
struct RequestGroupSummary {
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t timed_out = 0;
    std::uint64_t dropped = 0;
    std::uint64_t rejected = 0;
    LatencyStats queue_wait;
    LatencyStats total;
};

struct GoodputSummary {
    std::uint64_t deadline_ms = 0;
    std::uint64_t on_time_completed = 0;
    double goodput_fps = 0.0;
    double goodput_ratio_pct = 0.0;
    double on_time_of_completed_pct = 0.0;
};

struct BurstSummary {
    RequestGroupSummary steady;
    RequestGroupSummary burst;
    RequestGroupSummary recovery;
    double recovery_threshold_ms = 0.0;
    std::optional<double> burst_recovery_ms;
    bool recovered = false;
};

struct PrioritySummary {
    RequestGroupSummary normal;
    RequestGroupSummary high;
};

struct BackendProfileSummary {
    bool enabled = false;
    bool bound_outputs_enabled = false;
    double prepare_mean_ms = 0.0;
    double run_mean_ms = 0.0;
    double fetch_mean_ms = 0.0;
    std::size_t dma_bindings_total = 0;
    std::size_t rga_runs_total = 0;
    std::size_t rga_fallbacks_total = 0;
};

struct SchedulerBenchmarkOptions {
    // 负载参数
    SchedulerWorkload workload = SchedulerWorkload::Sustained;
    std::size_t streams = 4;
    std::size_t inflight_per_stream = 4;
    std::size_t queue_capacity = 16;
    BackpressurePolicy policy = BackpressurePolicy::Block;
    std::size_t warmup_requests = 20;
    std::size_t timed_requests = 1000;
    std::uint64_t deadline_ms = 0;       // 0 表示无超时限制
    std::uint32_t high_priority_pct = 0; // [0, 50] 高优请求占比

    // Burst 三段式参数（仅 workload == Burst 生效）
    double steady_fps = 60.0;
    double burst_fps = 240.0;
    std::uint64_t steady_ms = 2000;
    std::uint64_t burst_ms = 3000;
    std::uint64_t recovery_ms = 2000;

    // 元数据（由调用方写入，用于自包含 JSON 报告）
    std::string backend_name;
    std::string model_path;
    std::string model_sha256;
    double model_load_ms = 0.0;
    std::int64_t load_vm_rss_delta_kib = 0;
    std::size_t workers = 1;
    std::vector<std::string> core_masks;
    std::string context_mode = "dup";
    std::string output_mode = "native";
    bool bind_native_outputs = false;
    std::string preprocess_backend = "cpu";
    std::string src_memory = "host";
    bool zero_copy = false;
    FrameDesc src_desc;
    PreprocessConfig preprocess_config;
};

struct SchedulerBenchmarkReport {
    EnvironmentSnapshot environment;
    SchedulerBenchmarkOptions options;

    double total_wall_ms = 0.0;
    double completed_fps = 0.0;
    double submitted_fps = 0.0;

    std::uint64_t target_requests = 0;
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t timed_out = 0;
    std::uint64_t dropped = 0;
    std::uint64_t rejected = 0;
    std::uint64_t paced_skipped = 0;
    bool conservation_ok = false;
    bool scheduler_metrics_match = false;
    bool interrupted_by_signal = false;

    std::size_t in_flight_after = 0;
    std::size_t queue_current_size_after = 0;
    std::size_t queue_peak_size = 0;
    std::size_t live_frames_after = 0;
    std::size_t peak_live_frames = 0;
    double drop_rate_pct = 0.0;

    BoundedQueueStats queue_stats;
    LatencyStats queue_wait;
    LatencyStats preprocess;
    LatencyStats infer;
    LatencyStats total;
    LatencyStats all_terminal_total;

    std::optional<GoodputSummary> goodput;
    std::optional<BurstSummary> burst;
    std::optional<PrioritySummary> priority;
    BackendProfileSummary backend_profile;

    bool circuit_open = false;
    std::uint64_t backend_timeouts = 0;
    std::string circuit_reason;

    ProcessSample process_before;
    ProcessSample process_after;
    ProcessDelta process_delta;

    HardwareSnapshot telemetry_before;
    HardwareSnapshot telemetry_active;
    HardwareSnapshot telemetry_after;

    std::string to_json() const;
};

// 帧工厂：根据样本索引（0/1）及所有权守卫构造合法自有 Frame，允许零拷贝复用预分配源图
using BenchmarkFrameFactory = std::function<Status(std::size_t pattern_index, std::shared_ptr<void> tracking_owner, Frame& out)>;

// 外部中止标志（如 SIGTERM/SIGINT 处理器置位，或单测提前打断）
struct SchedulerBenchmarkHooks {
    const std::atomic<bool>* stop_flag = nullptr;
    std::function<bool()> poll_signal;
    std::function<void()> on_warmup_done;
    std::function<void(BackendProfileSummary&)> on_measure_done;
};

Status RunSchedulerBenchmark(
    InferenceScheduler& scheduler,
    const SchedulerBenchmarkOptions& options,
    const BenchmarkFrameFactory& frame_factory,
    SchedulerBenchmarkReport& out,
    const SchedulerBenchmarkHooks& hooks = {}
);

} // namespace edgeflow
