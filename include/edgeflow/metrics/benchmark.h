#pragma once

#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/latency_stats.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/system_probe.h"
#include <cstddef>
#include <string>
#include <vector>

namespace edgeflow {

struct BenchmarkOptions {
    std::size_t warmup_runs = 20;   // 预热推理次数
    std::size_t timed_runs = 10000; // 正式计时的推理次数
    // 以下为报告元数据, 由调用方填入, 只用于生成自包含 JSON 报告
    std::string model_path;         // 被测模型文件路径
    std::string model_sha256;       // 模型文件的 SHA-256 校验值
    double model_load_ms = 0.0;     // 模型加载与初始化耗时
    std::string input_source;       // 例如 "/usr/share/model/dog_224x224.jpg" 或 "synthetic"
    std::string sdk_version;        // 推理框架 SDK 版本号
    std::string driver_version;     // NPU 内核驱动版本号
    std::string core_mask = "auto"; // NPU 核心调度掩码
};

struct BenchmarkReport {
    BenchmarkOptions options;             // 压测的配置参数与报告元数据副本
    std::string backend_name;             // 推理后端名称
    std::vector<TensorDesc> input_descs;  // 模型各输入张量的描述信息
    std::vector<TensorDesc> output_descs; // 模型各输出张量的描述信息
    double total_wall_ms = 0.0;           // 正式计时阶段总墙钟耗时
    double wall_throughput_fps = 0.0;     // timed_runs * 1000.0 / total_wall_ms
    LatencyStats latency;                 // Min / Mean / P50 / P95 / P99 / Max / 串行估算 FPS
    ProcessSample process_before;         // 预热后, 正式压测前快照
    ProcessSample process_after;          // 正式压测后快照
    ProcessDelta process_delta;           // vm_rss_delta_kib / peak_vm_hwm_kib / open_fds_delta
    HardwareSnapshot telemetry_before;    // 预热前冷态温频
    HardwareSnapshot telemetry_active;    // 压测中段热态温频
    HardwareSnapshot telemetry_after;     // 压测结束温频

    // 序列化为标准格式化 JSON, 强制 classic locale 保证小数点为 '.'
    std::string to_json() const;
};

Status RunBenchmark(
    IInferenceBackend& backend,
    const std::vector<Tensor>& inputs,
    const BenchmarkOptions& options,
    BenchmarkReport& out
);

} // namespace edgeflow