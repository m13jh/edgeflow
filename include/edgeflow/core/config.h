#pragma once

#include "edgeflow/core/status.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace edgeflow {

inline constexpr std::uint32_t kConfigSchemaVersion = 1;
inline constexpr std::uintmax_t kMaxConfigFileBytes = 1024U * 1024U;

struct FrameSpec {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::string format; // rgb888 | bgr888 | rgba8888 | nv12
};

// 设备诊断配置 (doctor)
struct DoctorConfig {
    std::string model_path;
};

// 单图推理配置 (infer)
struct InferConfig {
    std::string model_path;
    std::string expected_sha256;
    std::string input_path;
    std::string task = "auto";         // auto | classify | detect
    std::string preprocess = "auto";   // auto | rga | cpu
    std::string resize = "auto";       // auto | stretch | letterbox
    std::string output_mode = "float"; // float | native
    bool zero_copy = false;
    std::size_t warmup = 0;
    std::size_t runs = 1;
    std::size_t topk = 5;
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
};

// RKNN 推理基准配置 (bench target=rknn)
struct BenchRknnConfig {
    std::string model_path;
    std::string expected_sha256;
    std::string input_path;
    std::string core_mask = "auto"; // auto | 0 | 1 | 0_1
    std::size_t warmup = 20;
    std::size_t runs = 10000;
    std::string output_path;
};

// 预处理基准配置 (bench target=preprocess)
struct BenchPreprocessConfig {
    std::string backends = "both"; // both | cpu | rga
    std::string resize = "letterbox";
    std::string input_path;
    FrameSpec src{ 1920, 1080, "rgb888" };
    std::string src_memory = "host"; // host | dmabuf
    FrameSpec dst{ 640, 640, "rgb888" };
    std::size_t warmup = 20;
    std::size_t runs = 200;
    std::string output_path;
};

// 多路调度压测配置 (bench target=scheduler)
struct BenchSchedulerConfig {
    std::string backend; // rknn | mock
    std::string model_path;
    std::string expected_sha256;
    std::vector<std::string> core_masks; // 已展开为逐 Worker 的核掩码
    std::string context_mode = "dup";    // dup | dual_init
    std::string output_mode = "native";  // float | native
    bool bind_native_outputs = false;
    std::uint64_t run_timeout_ms = 5000;
    std::string preprocess; // auto | rga | cpu
    std::string resize = "auto";
    FrameSpec src{ 1920, 1080, "nv12" };
    std::string src_memory; // host | dmabuf
    bool zero_copy = false;
    std::size_t streams = 4;
    std::size_t inflight_per_stream = 4;
    std::size_t queue_size = 16;
    std::string backpressure = "block"; // block | reject | drop_oldest | drop_newest
    std::string workload = "sustained"; // sustained | burst
    std::size_t warmup = 20;
    std::size_t requests = 1000;
    std::uint64_t deadline_ms = 0;
    std::uint32_t high_priority_pct = 0;
    double steady_fps = 60.0;
    double burst_fps = 240.0;
    std::uint64_t steady_ms = 2000;
    std::uint64_t burst_ms = 3000;
    std::uint64_t recovery_ms = 2000;
    std::uint64_t mock_delay_us = 1000;
    std::uint32_t mock_dst_size = 224;
    std::string output_path;
};

using ScenarioConfig = std::variant<
    DoctorConfig,
    InferConfig,
    BenchRknnConfig,
    BenchPreprocessConfig,
    BenchSchedulerConfig>;

// 从文件或字符串加载 YAML, 解析并完成场景与参数校验
Status LoadConfigFromFile(const std::string& path, ScenarioConfig& out);
Status LoadConfigFromString(std::string_view yaml_text, ScenarioConfig& out, std::string_view source = "<yaml>");

// 返回配置对应的场景名称 (doctor / infer / bench/rknn / bench/preprocess / bench/scheduler)
const char* ConfigScenarioName(const ScenarioConfig& cfg) noexcept;

} // namespace edgeflow
