#pragma once

#include "edgeflow/core/latency_stats.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/system_probe.h"
#include <sstream>

namespace edgeflow::report {

inline void WriteOptionalNumber(std::ostringstream& out, const std::optional<double>& value) {
    if (value) {
        out << *value;
    } else {
        out << "null";
    }
}

inline void WriteHardwareSnapshot(std::ostringstream& out, const HardwareSnapshot& snap) {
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

inline void WriteProcessSample(std::ostringstream& out, const ProcessSample& sample) {
    out << "{\"vm_rss_kib\": " << sample.vm_rss_kib
        << ", \"vm_hwm_kib\": " << sample.vm_hwm_kib
        << ", \"open_fds\": " << sample.open_fds
        << ", \"cpu_user_ms\": " << sample.cpu_user_ms
        << ", \"cpu_sys_ms\": " << sample.cpu_sys_ms << "}";
}

inline void WriteLatencyStats(std::ostringstream& out, const LatencyStats& latency) {
    out << "{\"min_ms\": " << latency.min_ms
        << ", \"mean_ms\": " << latency.mean_ms
        << ", \"p50_ms\": " << latency.p50_ms
        << ", \"p95_ms\": " << latency.p95_ms
        << ", \"p99_ms\": " << latency.p99_ms
        << ", \"max_ms\": " << latency.max_ms
        << ", \"throughput_fps\": " << latency.throughput_fps << "}";
}

inline void WriteProcessDelta(std::ostringstream& out, const ProcessDelta& delta) {
    out << "{\"vm_rss_delta_kib\": " << delta.vm_rss_delta_kib
        << ", \"peak_vm_hwm_kib\": " << delta.peak_vm_hwm_kib
        << ", \"open_fds_delta\": " << delta.open_fds_delta
        << ", \"cpu_user_ms\": " << delta.cpu_user_ms
        << ", \"cpu_sys_ms\": " << delta.cpu_sys_ms
        << ", \"cpu_total_ms\": " << delta.cpu_total_ms
        << ", \"cpu_usage_pct\": " << delta.cpu_usage_pct << "}";
}

// 两份报告中相同的三个子对象, 调用者负责前后逗号
template <class Result>
void WriteMeasurements(std::ostringstream& out, const Result& result) {
    out << "\"throughput\": {\"total_wall_ms\": " << result.total_wall_ms
        << ", \"wall_throughput_fps\": " << result.wall_throughput_fps << "},\n"
        << "  \"latency\": ";
    WriteLatencyStats(out, result.latency);
    out << ",\n  \"process\": {\n    \"before\": ";
    WriteProcessSample(out, result.process_before);
    out << ",\n    \"after\": ";
    WriteProcessSample(out, result.process_after);
    out << ",\n    \"delta\": ";
    WriteProcessDelta(out, result.process_delta);
    out << "\n  }";
}

} // namespace edgeflow::report
