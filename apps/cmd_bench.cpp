#include "cmd_bench.h"

#include "cli_common.h"
#include "cmd_bench_preprocess.h"
#include "cmd_bench_scheduler.h"
#include "edgeflow/core/config.h"
#include <cstddef>
#include <iostream>
#include <optional>
#include <string>

#if EDGEFLOW_WITH_RKNN
#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/backend/rknn_context.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/core/sha256.h"
#include "edgeflow/metrics/benchmark.h"
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ratio>
#include <vector>
#endif

namespace edgeflow::cli {
namespace {

#if EDGEFLOW_WITH_RKNN

/**
 * 为未指定 --input 的场景按模型输入描述生成确定性合成张量
 */
Status BuildSyntheticInputs(
    const std::vector<TensorDesc>& input_descs,
    std::vector<Tensor>& inputs
) {
    inputs.clear();
    inputs.reserve(input_descs.size());
    for (const auto& desc : input_descs) {
        inputs.emplace_back();
        Tensor& tensor = inputs.back();
        const Status status = Tensor::Allocate(desc, tensor);
        if (!status.ok()) {
            return status;
        }
        const std::size_t count = desc.NumElements();
        if (desc.dtype == DataType::UInt8) {
            // uint8 类型
            auto* data = tensor.MutableData<std::uint8_t>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                data[idx] = static_cast<std::uint8_t>((idx * 31 + 17) & 0xff);
            }
        } else if (desc.dtype == DataType::Float32) {
            // float32 类型
            auto* data = tensor.MutableData<float>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                data[idx] = 0.5f;
            }
        }
    }
    return Status::Ok();
}

/**
 * 执行 RKNN 后端压测并按 Unix 规范输出纯净 JSON 或写入文件
 */
int BenchRknn(const BenchRknnConfig& cli_options) {
    // 1. 加载 RKNN 模型并计时
    RknnBackend backend;
    ModelConfig config;
    config.model_path = cli_options.model_path;
    config.expected_sha256 = cli_options.expected_sha256;
    // 传入 rknn 特有参数
    config.backend_options["core_mask"] = cli_options.core_mask;
    const auto load_start = std::chrono::steady_clock::now();
    Status status = backend.Load(config);
    const double model_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    if (!status.ok()) {
        std::cerr << "edgeflow bench rknn: loading " << cli_options.model_path
                  << ": " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 2. 查询 RKNN SDK 与驱动版本
    RknnSdkVersion version;
    status = backend.QuerySdkVersion(version);
    if (!status.ok()) {
        std::cerr << "edgeflow bench rknn: querying SDK version: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 3. 准备输入张量, 指定 --input 时解码 JPEG，否则按 InputDescs 合成确定性测试张量
    std::vector<Tensor> inputs;
    std::string input_source;
    if (!cli_options.input_path.empty()) {
        RgbImage image;
        status = LoadJpegRgb24(cli_options.input_path, image);
        if (!status.ok()) {
            std::cerr << "edgeflow bench rknn: reading " << cli_options.input_path
                      << ": " << status.message() << '\n';
            return kExitHealthFailed;
        }
        const auto& input_descs = backend.InputDescs();
        if (input_descs.size() != 1) {
            std::cerr << "edgeflow bench rknn: expected 1 input tensor for --input JPEG, got " << input_descs.size() << '\n';
            return kExitHealthFailed;
        }
        if (!CheckImageShape(input_descs.front(), image, "edgeflow bench rknn")) {
            return kExitHealthFailed;
        }
        TensorDesc input_desc{
            input_descs.front().name,
            { 1, static_cast<std::uint32_t>(image.height), static_cast<std::uint32_t>(image.width), 3 },
            DataType::UInt8,
            TensorFormat::NHWC
        };
        inputs.emplace_back();
        status = Tensor::FromBytes(input_desc, image.data.data(), image.data.size(), inputs.back());
        if (!status.ok()) {
            std::cerr << "edgeflow bench rknn: creating input tensor: " << status.message() << '\n';
            return kExitHealthFailed;
        }
        input_source = cli_options.input_path;
    } else {
        status = BuildSyntheticInputs(backend.InputDescs(), inputs);
        if (!status.ok()) {
            std::cerr << "edgeflow bench rknn: allocating synthetic inputs: " << status.message() << '\n';
            return kExitHealthFailed;
        }
        input_source = "synthetic";
    }
    // 4. 加载计时外补填模型 SHA-256（若用户已传 --sha256 则直接复用，避免二次读盘）
    std::string model_sha256 = backend.model_sha256();
    if (model_sha256.empty()) {
        status = ComputeFileSha256Hex(cli_options.model_path, model_sha256);
        if (!status.ok()) {
            std::cerr << "edgeflow bench rknn: hashing " << cli_options.model_path
                      << ": " << status.message() << '\n';
            return kExitHealthFailed;
        }
    }
    // 组装压测配置并运行通用压测引擎
    BenchmarkOptions bench_options;
    bench_options.warmup_runs = cli_options.warmup;
    bench_options.timed_runs = cli_options.runs;
    bench_options.model_path = cli_options.model_path;
    bench_options.model_sha256 = std::move(model_sha256);
    bench_options.model_load_ms = model_load_ms;
    bench_options.input_source = input_source;
    bench_options.sdk_version = version.api_version;
    bench_options.driver_version = version.drv_version;
    bench_options.core_mask = cli_options.core_mask;
    BenchmarkReport report;
    status = RunBenchmark(backend, inputs, bench_options, report);
    if (!status.ok()) {
        std::cerr << "edgeflow bench rknn: benchmark failed: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 5. 输出纯净 JSON, stdout 或写入 --output 目标文件
    const std::string json = report.to_json();
    if (cli_options.output_path.empty()) {
        std::cout << json;
    } else {
        std::ofstream out_file(cli_options.output_path, std::ios::binary | std::ios::trunc);
        out_file << json;
        out_file.flush();
        if (!out_file) {
            std::cerr << "edgeflow bench rknn: failed to write report to " << cli_options.output_path << '\n';
            return kExitHealthFailed;
        }
        std::cerr << "edgeflow bench rknn: saved report to " << cli_options.output_path
                  << std::fixed << std::setprecision(3)
                  << " (P50=" << report.latency.p50_ms << " ms"
                  << ", P99=" << report.latency.p99_ms << " ms"
                  << ", FPS=" << report.wall_throughput_fps << ")\n";
    }
    return kExitOk;
}

#endif

} // namespace

int RunBenchCommand(int argc, char* argv[]) {
    constexpr const char* kCmd = "edgeflow bench";
    std::optional<std::string> config_path;
    bool show_help = false;
    if (ParseConfigFlag(argc, argv, kCmd, /*required=*/true, config_path, show_help) != kExitOk) {
        return kExitUsage;
    }
    if (show_help) {
        PrintUsage(std::cout);
        return kExitOk;
    }

    ScenarioConfig cfg;
    if (const int rc = LoadConfigOrReport(kCmd, *config_path, cfg); rc != kExitOk) {
        return rc;
    }
    if (const auto* rknn = std::get_if<BenchRknnConfig>(&cfg)) {
#if EDGEFLOW_WITH_RKNN
        return BenchRknn(*rknn);
#else
        (void)rknn;
        std::cerr << "edgeflow bench: RKNN backend is disabled (EDGEFLOW_WITH_RKNN=OFF)\n";
        return kExitHealthFailed;
#endif
    }
    if (const auto* prep = std::get_if<BenchPreprocessConfig>(&cfg)) {
        return RunBenchPreprocess(*prep);
    }
    if (const auto* sched = std::get_if<BenchSchedulerConfig>(&cfg)) {
        return RunBenchScheduler(*sched);
    }
    std::cerr << kCmd << ": config has no 'bench' section (scenario: " << ConfigScenarioName(cfg) << ")\n";
    return kExitUsage;
}

} // namespace edgeflow::cli
