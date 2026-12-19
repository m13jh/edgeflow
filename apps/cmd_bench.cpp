#include "cmd_bench.h"

#include "cli_common.h"
#include "cmd_bench_preprocess.h"
#include "cmd_bench_scheduler.h"
#include "edgeflow/core/system_probe.h"
#include <cstddef>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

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

// bench rknn 命令行参数结构体
struct BenchRknnCliOptions {
    std::string model_path;
    std::string expected_sha256;
    std::string input_path;
    std::string core_mask = "auto";
    std::size_t warmup = 20;
    std::size_t runs = 10000;
    std::string output_path;
};

bool IsValidCoreMask(std::string_view value) noexcept {
    return value == "auto" || value == "0" || value == "1" || value == "0_1";
}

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
int BenchRknn(const BenchRknnCliOptions& cli_options) {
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
    if (argc == 2) {
        std::cerr << "edgeflow bench: missing benchmark target (expected: rknn, preprocess, scheduler)\n";
        PrintUsage(std::cerr);
        return kExitUsage;
    }
    const std::string_view target(argv[2]);
    if (target == "--help" || target == "-h") {
        PrintUsage(std::cout);
        return kExitOk;
    }
    if (target == "preprocess") {
        return RunBenchPreprocessCommand(argc, argv);
    }
    if (target == "scheduler") {
        return RunBenchSchedulerCommand(argc, argv);
    }
    if (target != "rknn") {
        std::cerr << "edgeflow bench: unknown benchmark target: " << target
                  << " (expected: rknn, preprocess, scheduler)\n";
        return kExitUsage;
    }
    if (argc == 4 && (std::string_view(argv[3]) == "--help" || std::string_view(argv[3]) == "-h")) {
        PrintUsage(std::cout);
        return kExitOk;
    }
    BenchRknnCliOptions options;
    std::optional<std::string> core_mask;
    std::optional<std::size_t> warmup;
    std::optional<std::size_t> runs;
    for (int i = 3; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--model" || flag == "--input" || flag == "--output") {
            auto& value = (flag == "--model" ? options.model_path : (flag == "--input" ? options.input_path : options.output_path));
            if (!value.empty()) {
                std::cerr << "edgeflow bench rknn: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::cerr << "edgeflow bench rknn: " << flag << " requires a path\n";
                return kExitUsage;
            }
            value = argv[++i];
        } else if (flag == "--sha256") {
            if (!options.expected_sha256.empty()) {
                std::cerr << "edgeflow bench rknn: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::cerr << "edgeflow bench rknn: --sha256 requires a 64-character hex string\n";
                return kExitUsage;
            }
            options.expected_sha256 = argv[++i];
        } else if (flag == "--core-mask") {
            if (core_mask.has_value()) {
                std::cerr << "edgeflow bench rknn: duplicate option: --core-mask\n";
                return kExitUsage;
            }
            if (i + 1 == argc || !IsValidCoreMask(argv[i + 1])) {
                std::cerr << "edgeflow bench rknn: --core-mask must be one of: auto, 0, 1, 0_1\n";
                return kExitUsage;
            }
            core_mask = argv[++i];
        } else if (flag == "--warmup" || flag == "--runs") {
            auto& value = (flag == "--warmup" ? warmup : runs);
            if (value.has_value()) {
                std::cerr << "edgeflow bench rknn: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc) {
                std::cerr << "edgeflow bench rknn: " << flag << " requires an integer\n";
                return kExitUsage;
            }
            std::size_t parsed = 0;
            if (!ParseSize(argv[++i], parsed) || (flag == "--runs" && parsed == 0)) {
                std::cerr << "edgeflow bench rknn: " << flag
                          << (flag == "--warmup" ? " requires an integer >= 0\n"
                                                 : " requires an integer >= 1\n");
                return kExitUsage;
            }
            value = parsed;
        } else {
            std::cerr << "edgeflow bench rknn: unknown argument: " << flag << '\n';
            return kExitUsage;
        }
    }
    options.core_mask = core_mask.value_or(options.core_mask);
    options.warmup = warmup.value_or(options.warmup);
    options.runs = runs.value_or(options.runs);
#if EDGEFLOW_WITH_RKNN
    if (options.model_path.empty()) {
        options.model_path = SystemProbe::kDefaultModelPath;
    }
    return BenchRknn(options);
#else
    std::cerr << "edgeflow bench rknn: RKNN backend is disabled (EDGEFLOW_WITH_RKNN=OFF)\n";
    return kExitHealthFailed;
#endif
}

} // namespace edgeflow::cli
