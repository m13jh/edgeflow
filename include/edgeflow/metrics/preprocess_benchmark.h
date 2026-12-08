#pragma once

#include "edgeflow/core/latency_stats.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/preprocess/preprocessor.h"
#include <optional>
#include <string>

namespace edgeflow {

struct PixelErrorMetrics {
    double mae = 0;                 // RGA 与 CPU 输出张量对应字节差的绝对值平均数, 1 / N * sum(a - b)
    int max_diff = 0;               // RGA 与 CPU 输出张量对应字节差的最大绝对值
    int border_max_diff = 0;        // 边界像素的最大绝对差值
    std::size_t compared_bytes = 0; // 进行比较的字节数
    bool letterbox_match = false;   // RGA 与 CPU 算出的 LetterboxInfo 信息是否一致
};

struct PreprocessBenchmarkOptions {
    std::size_t warmup_runs = 20;                          // 预热次数
    std::size_t timed_runs = 200;                          // 循环次数
    std::string input_source = "synthetic";                // 输入源标记, 程序生成的测试图时为 "synthetic", 传入 --input 时记录 JPEG 文件路径
    FrameDesc src_desc{ 1920, 1080, PixelFormat::RGB888 }; // 源图分辨率和格式
    std::string src_memory = "host";                       // 内存类型, "host" 或 "dmabuf"
    PreprocessConfig config = [] {
        PreprocessConfig cfg;
        cfg.dst_width = cfg.dst_height = 640; // 目标分辨率
        return cfg;
    }();
    std::string requested_backends = "both"; // 用户请求的后端模式: "both"（CPU + RGA）, "cpu" 或 "rga"
};

struct PreprocessBackendResult {
    std::string name;                                   // 预处理器名称 CPU, RGA
    double total_wall_ms = 0;                           // 整个 timed_runs 阶段的总墙钟耗时
    double wall_throughput_fps = 0;                     // 按墙钟计算的实际吞吐量 timed_runs * 1000.0 / total_wall_ms
    LatencyStats latency;                               // 每次单帧调用的耗时分布统计
    ProcessSample process_before, process_after;        // 运行前后的进程级采样
    ProcessDelta process_delta;                         // 运行前后的进程级变化量
    std::optional<std::size_t> rga_runs, cpu_fallbacks; // RGA 实际调用次数, CPU 回退次数
};

struct PreprocessComparison {
    double speedup_mean = 0;       // 平均延迟加速比 cpu.latency.mean_ms / rga.latency.mean_ms
    double speedup_p50 = 0;        // 中位数延迟加速比 cpu.latency.p50_ms / rga.latency.p50_ms
    double speedup_fps = 0;        // 墙钟吞吐加速比 rga.wall_throughput_fps / cpu.wall_throughput_fps
    double cpu_usage_diff_pct = 0; // CPU 基准减去 RGA 的进程 CPU 占比, 衡量 RGA 帮 CPU 省下了多少负载
    PixelErrorMetrics pixel_error; // RGA 输出相对 CPU 参考输出的像素误差明细
};

struct PreprocessBenchmarkReport {
    PreprocessBenchmarkOptions options;                 // 压测参数与输入元数据副本
    LetterboxInfo geometry;                             // 源尺寸到目标尺寸的缩放与填充几何结果
    std::optional<PreprocessBackendResult> cpu, rga;    // CPU 压测成绩, RGA 压测成绩
    std::optional<PreprocessComparison> comparison;     // 横向对比与误差汇总
    HardwareSnapshot telemetry_before, telemetry_after; // 压测后板端温频快照

    std::string to_json() const;
};

Status ComputePixelError(
    const Tensor& actual,
    const Tensor& reference,
    const LetterboxInfo& actual_info,
    const LetterboxInfo& ref_info,
    const std::array<std::uint8_t, 3>& pad_value,
    PixelErrorMetrics& out
);

Status RunSinglePreprocessBenchmark(
    IPreprocessor& preprocessor,
    const Frame& src,
    const PreprocessConfig& config,
    std::size_t warmup_runs,
    std::size_t timed_runs,
    PreprocessBackendResult& out_result,
    Tensor* out_last_tensor = nullptr,
    LetterboxInfo* out_info = nullptr
);

PreprocessComparison ComputePreprocessComparison(
    const PreprocessBackendResult& cpu,
    const PreprocessBackendResult& rga,
    const PixelErrorMetrics& error
);
} // namespace edgeflow
