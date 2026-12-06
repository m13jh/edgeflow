#include "edgeflow/metrics/benchmark.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/json_utils.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/status.h"
#include "edgeflow/core/system_probe.h"
#include <chrono>
#include <iomanip>
#include <optional>
#include <ratio>
#include <sstream>
#include <vector>

namespace edgeflow {
namespace {

using SteadyClock = std::chrono::steady_clock;

double DurationMs(SteadyClock::time_point start, SteadyClock::time_point end) {
    return std::chrono::duration<double, std::milli>{ end - start }.count();
}

void WriteOptionalNumber(std::ostringstream& out, const std::optional<double>& value) {
    if (value) {
        out << *value;
    } else {
        out << "null";
    }
}

void WriteHardwareSnapshot(std::ostringstream& out, const HardwareSnapshot& snap) {
    out << "{\"npu_frequency_mhz\": ";
    WriteOptionalNumber(out, snap.npu_frequency_mhz);
    out << ", \"npu_temperature_c\": ";
    WriteOptionalNumber(out, snap.npu_temperature_c);
    out << ", \"soc_temperature_c\": ";
    WriteOptionalNumber(out, snap.soc_temperature_c);
    out << ", \"npu_load_pct\": ";
    WriteOptionalNumber(out, snap.npu_load_pct);
    out << "}";
}

void WriteProcessSample(std::ostringstream& out, const ProcessSample& sample) {
    out << "{\"vm_rss_kib\": " << sample.vm_rss_kib
        << ", \"vm_hwm_kib\": " << sample.vm_hwm_kib
        << ", \"open_fds\": " << sample.open_fds
        << ", \"cpu_user_ms\": " << sample.cpu_user_ms
        << ", \"cpu_sys_ms\": " << sample.cpu_sys_ms << "}";
}

void WriteTensorDescs(std::ostringstream& out, const std::vector<TensorDesc>& descs) {
    out << "[\n";
    for (std::size_t i = 0; i < descs.size(); ++i) {
        const auto& desc = descs[i];
        out << "      {\"name\": " << JsonQuote(desc.name)
            << ", \"dtype\": " << JsonQuote(DataTypeName(desc.dtype))
            << ", \"shape\": [";
        for (std::size_t j = 0; j < desc.dims.size(); ++j) {
            out << desc.dims[j] << (j + 1 < desc.dims.size() ? ", " : "");
        }
        out << "]}" << (i + 1 < descs.size() ? "," : "") << '\n';
    }
    out << "    ]";
}

} // namespace

Status RunBenchmark(
    IInferenceBackend& backend,
    const std::vector<Tensor>& inputs,
    const BenchmarkOptions& options,
    BenchmarkReport& out
) {
    try {
        // 1. 校验参数
        if (!backend.IsLoaded()) {
            return Status::InvalidArgument("Backend is not loaded");
        }
        if (options.timed_runs == 0) {
            return Status::InvalidArgument("Timed runs must be at least 1.");
        }
        if (inputs.empty()) {
            return Status::InvalidArgument("Benchmark inputs must not be empty");
        }
        // 2. 零初始化全部样本槽位, 提前触发物理页映射, 消除 Linux 按需缺页导致的 VmRSS 假增长
        std::vector<double> samples_ms(options.timed_runs, 0.0);
        std::vector<Tensor> outputs;
        BenchmarkReport report;
        report.options = options;
        report.backend_name = backend.Capabilities().backend_name;
        report.input_descs = backend.InputDescs();
        report.output_descs = backend.OutputDescs();
        // 3. 预热前采集冷态温频
        report.telemetry_before = SystemProbe::CollectHardwareSnapshot();
        // 4. 预热阶段, 让驱动缓存和 outputs 容量进入稳态
        for (std::size_t i = 0; i < options.warmup_runs; ++i) {
            // outputs.clear();
            const Status status = backend.Run(inputs, outputs);
            if (!status.ok()) {
                return status;
            }
        }
        // 5. 预热结束后, 正式计时前采集进程内存 FD 基线
        const Status before_status = ProcessProbe::CollectSelf(report.process_before);
        if (!before_status.ok()) {
            return before_status;
        }
        // 6. 正式压测循环
        const std::size_t mid_index = options.timed_runs / 2;
        const auto wall_start = SteadyClock::now();
        for (std::size_t i = 0; i < options.timed_runs; ++i) {
            // outputs.clear();
            const auto iter_start = SteadyClock::now();
            const Status status = backend.Run(inputs, outputs);
            const auto iter_end = SteadyClock::now();
            if (!status.ok()) {
                return status;
            }
            samples_ms[i] = DurationMs(iter_start, iter_end);
            // 在单次计时点之外采集热态温频, 避免 sysfs IO 污染推理延迟样本
            if (i == mid_index) {
                report.telemetry_active = SystemProbe::CollectHardwareSnapshot();
            }
        }
        const auto wall_end = SteadyClock::now();
        // 7. 压测刚结束立刻先采进程快照 (避免 sysfs I/O 污染 CPU 耗时), 再采终态温频
        const Status after_status = ProcessProbe::CollectSelf(report.process_after);
        if (!after_status.ok()) {
            return after_status;
        }
        report.telemetry_after = SystemProbe::CollectHardwareSnapshot();
        // 8. 汇总墙钟吞吐, 延迟分位统计与进程资源变化
        report.total_wall_ms = DurationMs(wall_start, wall_end);
        report.wall_throughput_fps = report.total_wall_ms > 0.0
                                         ? (static_cast<double>(options.timed_runs) * 1000.0 / report.total_wall_ms)
                                         : 0.0;
        const Status stats_status = ComputeLatencyStats(samples_ms, report.latency);
        if (!stats_status.ok()) {
            return stats_status;
        }
        report.process_delta = ProcessProbe::ComputeDelta(report.process_before, report.process_after, report.total_wall_ms);
        out = std::move(report);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

std::string BenchmarkReport::to_json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(15);
    out << "{\n"
        << "  \"options\": {\n"
        << "    \"warmup_runs\": " << options.warmup_runs << ",\n"
        << "    \"timed_runs\": " << options.timed_runs << ",\n"
        << "    \"model_path\": " << JsonQuote(options.model_path) << ",\n"
        << "    \"model_sha256\": " << JsonQuote(options.model_sha256) << ",\n"
        << "    \"model_load_ms\": " << options.model_load_ms << ",\n"
        << "    \"input_source\": " << JsonQuote(options.input_source) << ",\n"
        << "    \"sdk_version\": " << JsonQuote(options.sdk_version) << ",\n"
        << "    \"driver_version\": " << JsonQuote(options.driver_version) << ",\n"
        << "    \"core_mask\": " << JsonQuote(options.core_mask) << "\n"
        << "  },\n"
        << "  \"backend\": {\n"
        << "    \"name\": " << JsonQuote(backend_name) << ",\n"
        << "    \"inputs\": ";
    WriteTensorDescs(out, input_descs);
    out << ",\n"
        << "    \"outputs\": ";
    WriteTensorDescs(out, output_descs);
    out << "\n  },\n"
        << "  \"throughput\": {\n"
        << "    \"total_wall_ms\": " << total_wall_ms << ",\n"
        << "    \"wall_throughput_fps\": " << wall_throughput_fps << "\n"
        << "  },\n"
        << "  \"latency\": {\n"
        << "    \"min_ms\": " << latency.min_ms << ",\n"
        << "    \"mean_ms\": " << latency.mean_ms << ",\n"
        << "    \"p50_ms\": " << latency.p50_ms << ",\n"
        << "    \"p95_ms\": " << latency.p95_ms << ",\n"
        << "    \"p99_ms\": " << latency.p99_ms << ",\n"
        << "    \"max_ms\": " << latency.max_ms << ",\n"
        << "    \"throughput_fps\": " << latency.throughput_fps << "\n"
        << "  },\n"
        << "  \"process\": {\n"
        << "    \"before\": ";
    WriteProcessSample(out, process_before);
    out << ",\n    \"after\": ";
    WriteProcessSample(out, process_after);
    out << ",\n    \"delta\": {\n"
        << "      \"vm_rss_delta_kib\": " << process_delta.vm_rss_delta_kib << ",\n"
        << "      \"peak_vm_hwm_kib\": " << process_delta.peak_vm_hwm_kib << ",\n"
        << "      \"open_fds_delta\": " << process_delta.open_fds_delta << ",\n"
        << "      \"cpu_user_ms\": " << process_delta.cpu_user_ms << ",\n"
        << "      \"cpu_sys_ms\": " << process_delta.cpu_sys_ms << ",\n"
        << "      \"cpu_total_ms\": " << process_delta.cpu_total_ms << ",\n"
        << "      \"cpu_usage_pct\": " << process_delta.cpu_usage_pct << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"telemetry\": {\n"
        << "    \"before\": ";
    WriteHardwareSnapshot(out, telemetry_before);
    out << ",\n    \"active\": ";
    WriteHardwareSnapshot(out, telemetry_active);
    out << ",\n    \"after\": ";
    WriteHardwareSnapshot(out, telemetry_after);
    out << "\n  }\n"
        << "}\n";
    return out.str();
}

} // namespace edgeflow