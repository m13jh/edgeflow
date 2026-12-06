#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/core/latency_stats.h"
#include "edgeflow/metrics/benchmark.h"
#include "edgeflow/postprocess/classification.h"
#include "edgeflow/postprocess/detection.h"
#include <charconv>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <vector>
#if EDGEFLOW_WITH_RKNN

#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/backend/rknn_context.h"

#endif

#include "edgeflow/core/image_io.h"
#include "edgeflow/core/system_probe.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <ratio>
#include <string>
#include <string_view>

namespace {

constexpr int kExitOk = 0;
constexpr int kExitHealthFailed = 1;
constexpr int kExitUsage = 2;
constexpr std::string_view kNpuNode = "/dev/dri/renderD129";

struct InferOptions {
    std::string model_path;
    std::string input_path;
    std::size_t warmup = 0;
    std::size_t runs = 1;
    std::size_t topk = 5;
    std::string expected_sha256;
    std::string task = "auto";
    float conf_thres = 0.25f; // 置信度阈值
    float iou_thres = 0.45f;
};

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

/**
 * 将字符串严格解析为无符号整数, 包含非数字字符、负号或溢出时返回 false
 */
bool ParseSize(std::string_view text, std::size_t& out) {
    if (text.empty()) {
        return false;
    }
    std::size_t value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    out = value;
    return true;
}

bool IsValidInferTask(std::string_view task) noexcept {
    return task == "auto" || task == "classify" || task == "detect";
}

/**
 * 严格解析有限浮点数, 拒绝前后空白、尾随非法字符、溢出及 NaN/Inf
 */
bool ParseFloat(const char* text, float& out) noexcept {
    if (text == nullptr || text[0] == '\0' || std::isspace(static_cast<unsigned char>(text[0])) != 0) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || errno == ERANGE || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

/**
 * 打印 edgeflow 命令行帮助信息与退出码说明
 */
void PrintUsage(std::ostream& os) {
    os << "EdgeFlow - edge AI runtime diagnostic CLI\n\n"
       << "Usage:\n"
       << "  edgeflow version\n"
       << "  edgeflow doctor [--model <path>]\n"
       << "  edgeflow infer [--model <path>] [--sha256 <hex>] --input <jpeg>\n"
       << "                 [--task <auto|classify|detect>] [--conf-thres <float>] [--iou-thres <float>]\n"
       << "                 [--warmup <N>] [--runs <N>] [--topk <K>]\n"
       << "  edgeflow bench rknn [--model <path>] [--sha256 <hex>] [--input <jpeg>]\n"
       << "                      [--core-mask <auto|0|1|0_1>]\n"
       << "                      [--warmup <N>] [--runs <N>] [--output <json_path>]\n"
       << "  edgeflow --help\n\n"
       << "Commands:\n"
       << "  version  Show version, commit, build type, architecture, backend flags\n"
       << "  doctor   Print a JSON device report to stdout\n"
       << "  infer    Run image inference and report latency\n\n"
       << "  bench    Run hardware benchmark and output a JSON report\n\n"
       << "Infer options:\n"
       << "  --model <path>  RKNN model (default: built-in model path)\n"
       << "  --sha256 <hex>  Expected 64-char hex SHA-256 of the model\n"
       << "  --input <jpeg>  Input JPEG image (required)\n"
       << "  --warmup <N>    Warmup iterations, N >= 0 (default: 0)\n"
       << "  --runs <N>      Timed iterations, N >= 1 (default: 1)\n"
       << "  --topk <K>      Number of predictions for single output, K >= 1 (default: 5)\n"
       << "  --task <mode>   Postprocess task: auto, classify, detect (default: auto)\n"
       << "  --conf-thres <F> Detection confidence threshold in (0.0, 1.0] (default: 0.25)\n"
       << "  --iou-thres <F>  Detection NMS IoU threshold in [0.0, 1.0] (default: 0.45)\n\n"
       << "Bench rknn options:\n"
       << "  --model <path>             RKNN model (default: built-in model path)\n"
       << "  --sha256 <hex>             Expected 64-char hex SHA-256 of the model\n"
       << "  --input <jpeg>             Optional input JPEG (omit to use synthetic tensors)\n"
       << "  --core-mask <auto|0|1|0_1> NPU core mask (default: auto)\n"
       << "  --warmup <N>               Warmup iterations, N >= 0 (default: 20)\n"
       << "  --runs <N>                 Timed iterations, N >= 1 (default: 10000)\n"
       << "  --output <json_path>       Write JSON report to file instead of stdout\n\n"
       << "Exit codes:\n"
       << "  0  Success (doctor: required checks passed)\n"
       << "  1  Probe or inference failure\n"
       << "  2  Invalid command-line arguments\n";
}

/**
 * 打印版本号、Git 提交、构建类型、目标架构及后端开关
 */
void PrintVersion() {
    std::cout << "EdgeFlow " << EDGEFLOW_VERSION << '\n'
              << "Git commit: " << EDGEFLOW_GIT_COMMIT << '\n'
              << "Build type: " << EDGEFLOW_BUILD_TYPE << '\n'
              << "Target architecture: " << EDGEFLOW_TARGET_ARCH << '\n'
              << "RKNN backend: " << (EDGEFLOW_WITH_RKNN ? "ON" : "OFF") << '\n'
              << "RGA backend: " << (EDGEFLOW_WITH_RGA ? "ON" : "OFF") << '\n';
}

/**
 * 采集系统诊断报告并以 JSON 输出, 同时校验 NPU 节点与模型文件可用性
 */
int RunDoctor(const std::string& model_path) {
    edgeflow::SystemReport report;
    const edgeflow::Status status = edgeflow::SystemProbe::Collect(report, model_path);
    if (!status.ok()) {
        std::cerr << "edgeflow doctor: probe failed: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    std::cout << report.to_json();
    const auto npu = std::find_if(
        report.devices.begin(), report.devices.end(), [](const edgeflow::DeviceAccess& device) {
            return device.path == kNpuNode;
        }
    );
    bool healthy = true;
    if (npu == report.devices.end() || !npu->exists || !npu->readable || !npu->writable) {
        std::cerr << "edgeflow doctor: expected NPU node " << kNpuNode
                  << " is missing or not readable/writable\n";
        healthy = false;
    }
    if (!report.model.exists || !report.model.readable) {
        std::cerr << "edgeflow doctor: model is missing or unreadable: "
                  << report.model.path << '\n';
        healthy = false;
    }
    return healthy ? kExitOk : kExitHealthFailed;
}

#if EDGEFLOW_WITH_RKNN

enum class ResolvedInferTask {
    Classify,
    Detect,
    Summary,
};

/**
 * 根据 --task 与模型输出张量布局判定后处理任务类型
 */
ResolvedInferTask ResolveInferTask(
    std::string_view requested_task,
    const std::vector<edgeflow::Tensor>& output_tensors
) noexcept {
    if (requested_task == "detect") {
        return ResolvedInferTask::Detect;
    }
    if (requested_task == "classify") {
        return ResolvedInferTask::Classify;
    }
    // requested_task == "auto"
    if (output_tensors.size() == 6 || output_tensors.size() == 9 ||
        (output_tensors.size() == 1 && output_tensors[0].Desc().dims.size() == 3)) {
        return ResolvedInferTask::Detect;
    }
    if (output_tensors.size() == 1 && output_tensors[0].Desc().dims.size() == 2) {
        return ResolvedInferTask::Classify;
    }
    return ResolvedInferTask::Summary;
}

/**
 * 格式化打印单个 RKNN 输入或输出张量的维度、数据类型、量化参数与内存对齐属性
 */
void PrintTensor(const char* kind, const edgeflow::RknnTensorInfo& tensor) {
    std::cout << kind << " index=" << tensor.index << " name=" << tensor.name
              << " dims=[";
    for (std::size_t i = 0; i < tensor.dims.size(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << tensor.dims[i];
    }
    std::cout << "]"
              << ", n_elems=" << tensor.n_elems
              << ", size=" << tensor.size
              << ", fmt=" << tensor.format
              << ", type=" << tensor.type
              << ", qnt_type=" << tensor.qnt_type
              << ", zp=" << tensor.zp
              << ", scale=" << tensor.scale
              << ", fl=" << static_cast<int>(tensor.fl) // fl 为 int8_t 直接输出可能会当成 signed char
              << ", w_stride=" << tensor.w_stride
              << ", size_with_stride=" << tensor.size_with_stride
              << '\n';
}

/**
 * 校验解码后的 RGB 图像尺寸与模型单输入张量的批次、通道数及宽高是否匹配
 */
bool CheckImageShape(
    const edgeflow::TensorDesc& input,
    const edgeflow::RgbImage& image,
    const char* cmd_prefix = "edgeflow infer"
) {
    const auto& dims = input.dims;
    const bool nhwc = (input.fmt == edgeflow::TensorFormat::NHWC);
    if ((!nhwc && input.fmt != edgeflow::TensorFormat::NCHW) || dims.size() != 4 ||
        dims[0] != 1 || dims[nhwc ? 3 : 1] != 3) {
        std::cerr << cmd_prefix << ": expected a single RGB image tensor "
                                   "with batch=1 and 3 channels (NHWC or NCHW)\n";
        return false;
    }
    const auto height = dims[nhwc ? 1 : 2];
    const auto width = dims[nhwc ? 2 : 3];
    if (image.width != width || image.height != height) {
        std::cerr << cmd_prefix << ": JPEG is " << image.width << 'x' << image.height
                  << ", model expects " << width << 'x' << height
                  << " (width x height); automatic resizing is disabled\n";
        return false;
    }
    return true;
}

/**
 * 打印应用层实际返回的 Float32 输出张量摘要 (调用前已校验)
 */
void PrintOutputSummary(std::size_t index, const edgeflow::Tensor& tensor) {
    const auto& desc = tensor.Desc();
    const auto count = desc.NumElements();
    const auto* values = tensor.Data<float>();
    std::cout << "output_tensor index=" << index
              << " name=" << desc.name << " dims=[";
    for (std::size_t i = 0; i < desc.dims.size(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << desc.dims[i];
    }
    std::cout << "]" << ", n_elems=" << count
              << ", dtype=" << edgeflow::DataTypeName(desc.dtype)
              << ", fmt=" << edgeflow::TensorFormatName(desc.fmt)
              << ", first_values=[";
    const auto preview_count = std::min(count, std::size_t{ 5 });
    for (std::size_t j = 0; j < preview_count; ++j) {
        if (j != 0) {
            std::cout << ", ";
        }
        std::cout << values[j];
    }
    if (count > preview_count) {
        std::cout << ", ...";
    }
    std::cout << "]\n";
}

/**
 * 加载 JPEG 图像与 RKNN 模型, 执行预热与多轮计时推理并输出延迟统计与结果
 */
int InferImage(const InferOptions& options) {
    const std::string& input_path = options.input_path;
    const std::string& model_path = options.model_path;
    // 1. 加载图片
    edgeflow::RgbImage image;
    auto status = edgeflow::LoadJpegRgb24(input_path, image);
    if (!status.ok()) {
        std::cerr << "edgeflow infer: reading " << input_path << ": " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 2. 加载模型
    edgeflow::RknnBackend backend;
    edgeflow::ModelConfig config;
    config.model_path = model_path;
    config.expected_sha256 = options.expected_sha256;
    const auto load_start = std::chrono::steady_clock::now(); // ns
    status = backend.Load(config);
    const auto load_time = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start
    );
    if (!status.ok()) {
        std::cerr << "edgeflow infer: loading " << model_path << ": " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 3. 查询 rknn sdk 版本
    edgeflow::RknnSdkVersion version;
    status = backend.QuerySdkVersion(version);
    if (!status.ok()) {
        std::cerr << "edgeflow infer: querying SDK version: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    std::cout << "Model load: " << load_time.count() << " ms\n"
              << "Model SHA-256: "
              << (backend.model_sha256().empty() ? "(skipped)" : backend.model_sha256()) << '\n'
              << "RKNN SDK: " << version.api_version
              << "\nDriver: " << version.drv_version << '\n';
    // 4. 输出 Tensor 数据
    for (const auto& tensor : backend.raw_context().inputs()) {
        PrintTensor("input", tensor);
    }
    for (const auto& tensor : backend.raw_context().outputs()) {
        PrintTensor("output", tensor);
    }
    const auto& input_descs = backend.InputDescs();
    if (input_descs.size() != 1) {
        std::cerr << "edgeflow infer: expected 1 input tensor, got " << input_descs.size() << '\n';
        return kExitHealthFailed;
    }
    if (!CheckImageShape(input_descs.front(), image)) {
        return kExitHealthFailed;
    }
    // 5. 准备计时样本和输出容器
    // 在计时循环外将 JPEG 字节封装为通用 Tensor，并改用 Tensor 列表作为输入/输出容器
    // JPEG 解码结果实际为紧凑 NHWC UInt8, 不使用模型原生量化类型
    std::vector<edgeflow::Tensor> inputs;
    std::vector<edgeflow::Tensor> output_tensors;
    std::vector<double> samples_ms;
    try {
        // 构造 NHWC UInt8 输入描述, 并通过 Tensor::FromBytes 拷贝图像像素
        edgeflow::TensorDesc input_desc{
            input_descs.front().name,
            { 1, static_cast<std::uint32_t>(image.height), static_cast<std::uint32_t>(image.width), 3 },
            edgeflow::DataType::UInt8,
            edgeflow::TensorFormat::NHWC
        };
        inputs.emplace_back();
        status = edgeflow::Tensor::FromBytes(input_desc, image.data.data(), image.data.size(), inputs.back());
        if (!status.ok()) {
            std::cerr << "edgeflow infer: creating input tensor: " << status.message() << '\n';
            return kExitHealthFailed;
        }
        samples_ms.reserve(options.runs);
    } catch (const std::length_error&) {
        std::cerr << "edgeflow infer: invalid input or latency allocation size\n";
        return kExitHealthFailed;
    } catch (const std::bad_alloc&) {
        std::cerr << "edgeflow infer: cannot allocate input or latency samples\n";
        return kExitHealthFailed;
    }
    // 6. 预热, 不采集耗时样本
    for (std::size_t i = 0; i < options.warmup; ++i) {
        // output_tensors.clear();
        status = backend.Run(inputs, output_tensors);
        if (!status.ok()) {
            std::cerr << "edgeflow infer: warmup " << i + 1 << " failed: " << status.message() << '\n';
            return kExitHealthFailed;
        }
    }
    // 7. 正式计时, 每次调用单独测量
    for (std::size_t i = 0; i < options.runs; ++i) {
        // output_tensors.clear();
        const auto start = std::chrono::steady_clock::now();
        status = backend.Run(inputs, output_tensors);
        const auto end = std::chrono::steady_clock::now();
        if (!status.ok()) {
            std::cerr << "edgeflow infer: inference failed: " << status.message() << '\n';
            return kExitHealthFailed;
        }
        samples_ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    // 8. 统计正式推理耗时
    edgeflow::LatencyStats stats;
    status = edgeflow::ComputeLatencyStats(samples_ms, stats);
    if (!status.ok()) {
        std::cerr << "edgeflow infer: latency statistics failed: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 9. 对最后一次正式推理结果进行分类后处理
    if (output_tensors.empty()) {
        std::cerr << "edgeflow infer: model returned no outputs\n";
        return kExitHealthFailed;
    }
    // 逐个校验输出张量是否为非空有效的 Float32 数据
    for (std::size_t i = 0; i < output_tensors.size(); ++i) {
        if (output_tensors[i].Data<float>() == nullptr || output_tensors[i].Desc().NumElements() == 0) {
            std::cerr << "edgeflow infer: invalid Float32 output at index " << i << '\n';
            return kExitHealthFailed;
        }
    }
    // 根据 --task 与输出张量布局路由到 classify / detect / summary
    const ResolvedInferTask resolved_task = ResolveInferTask(options.task, output_tensors);
    std::vector<edgeflow::ClassPrediction> predictions;
    std::vector<edgeflow::Detection> detections;
    // 单输出分支: 从 Tensor 拷贝出 std::vector<float>
    // 兼容原有 TopKPredictions 接口, 并捕获内存异常
    if (resolved_task == ResolvedInferTask::Classify) {
        if (output_tensors.size() != 1) {
            std::cerr << "edgeflow infer: --task classify requires exactly 1 output tensor, got "
                      << output_tensors.size() << '\n';
            return kExitHealthFailed;
        }
        const auto& tensor = output_tensors.front();
        const auto* values = tensor.Data<float>();
        const auto count = tensor.Desc().NumElements();
        try {
            // 兼容原有 vector<float> 分类接口, 此拷贝不计入推理耗时。
            const std::vector<float> scores(values, values + count);
            status = edgeflow::TopKPredictions(scores, options.topk, predictions);
            if (!status.ok()) {
                std::cerr << "edgeflow infer: classification postprocess failed: "
                          << status.message() << '\n';
                return kExitHealthFailed;
            }
        } catch (const std::length_error&) {
            std::cerr << "edgeflow infer: classification output is too large\n";
            return kExitHealthFailed;
        } catch (const std::bad_alloc&) {
            std::cerr << "edgeflow infer: cannot allocate classification results\n";
            return kExitHealthFailed;
        }
    } else if (resolved_task == ResolvedInferTask::Detect) {
        edgeflow::DetectionConfig det_config;
        det_config.input_width = static_cast<std::uint32_t>(image.width);
        det_config.input_height = static_cast<std::uint32_t>(image.height);
        det_config.conf_threshold = options.conf_thres;
        det_config.nms_iou_threshold = options.iou_thres;
        try {
            status = edgeflow::DecodeYoloV8(output_tensors, det_config, detections);
            if (!status.ok()) {
                std::cerr << "edgeflow infer: detection postprocess failed: "
                          << status.message() << '\n';
                return kExitHealthFailed;
            }
        } catch (const std::length_error&) {
            std::cerr << "edgeflow infer: detection output is too large\n";
            return kExitHealthFailed;
        } catch (const std::bad_alloc&) {
            std::cerr << "edgeflow infer: cannot allocate detection results\n";
            return kExitHealthFailed;
        }
    }
    // 10. 打印耗时统计, 默认单次推理保持原有输出格式
    if (options.runs == 1) {
        if (options.warmup != 0) {
            std::cout << "Warmup: " << options.warmup << '\n';
        }
        std::cout << "RunRgbUint8: " << stats.mean_ms << " ms\n";
    } else {
        std::cout << "---- RunRgbUint8 latency ----\n"
                  << "Runs: " << stats.count << '\n'
                  << "Warmup: " << options.warmup << '\n'
                  << std::fixed << std::setprecision(3)
                  << "Min: " << stats.min_ms << " ms\n"
                  << "Mean: " << stats.mean_ms << " ms\n"
                  << "P50: " << stats.p50_ms << " ms\n"
                  << "P95: " << stats.p95_ms << " ms\n"
                  << "P99: " << stats.p99_ms << " ms\n"
                  << "Max: " << stats.max_ms << " ms\n"
                  << "FPS: " << stats.throughput_fps << '\n';
    }
    // 11. 打印分类结果
    if (resolved_task == ResolvedInferTask::Classify) {
        std::cout << "---- Top" << predictions.size() << " ----\n"
                  << std::fixed << std::setprecision(6);
        for (const auto& prediction : predictions) {
            std::cout << prediction.score
                      << " - "
                      << prediction.class_id
                      << '\n';
        }
    } else if (resolved_task == ResolvedInferTask::Detect) {
        std::cout << "---- Detections (" << detections.size() << ") ----\n"
                  << std::fixed;
        for (const auto& det : detections) {
            std::cout << std::setprecision(6) << det.score
                      << " - " << edgeflow::CocoClassName(det.class_id)
                      << " (id=" << det.class_id << ") ["
                      << std::setprecision(1)
                      << det.x1 << ", " << det.y1 << ", "
                      << det.x2 << ", " << det.y2 << "]\n";
        }
    } else {
        // 多输出张量摘要打印分支
        std::cout << "---- Output tensors (" << output_tensors.size() << ") ----\n"
                  << std::fixed << std::setprecision(6);
        for (std::size_t i = 0; i < output_tensors.size(); ++i) {
            PrintOutputSummary(i, output_tensors[i]);
        }
    }
    return kExitOk;
}

/**
 * 为未指定 --input 的场景按模型输入描述生成确定性合成张量
 */
edgeflow::Status BuildSyntheticInputs(
    const std::vector<edgeflow::TensorDesc>& input_descs,
    std::vector<edgeflow::Tensor>& inputs
) {
    inputs.clear();
    inputs.reserve(input_descs.size());
    for (const auto& desc : input_descs) {
        inputs.emplace_back();
        edgeflow::Tensor& tensor = inputs.back();
        const edgeflow::Status status = edgeflow::Tensor::Allocate(desc, tensor);
        if (!status.ok()) {
            return status;
        }
        const std::size_t count = desc.NumElements();
        if (desc.dtype == edgeflow::DataType::UInt8) {
            // uint8 类型
            auto* data = tensor.MutableData<std::uint8_t>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                data[idx] = static_cast<std::uint8_t>((idx * 31 + 17) & 0xff);
            }
        } else if (desc.dtype == edgeflow::DataType::Float32) {
            // float32 类型
            auto* data = tensor.MutableData<float>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                data[idx] = 0.5f;
            }
        }
    }
    return edgeflow::Status::Ok();
}

/**
 * 执行 RKNN 后端压测并按 Unix 规范输出纯净 JSON 或写入文件
 */
int BenchRknn(const BenchRknnCliOptions& cli_options) {
    // 1. 加载 RKNN 模型并计时
    edgeflow::RknnBackend backend;
    edgeflow::ModelConfig config;
    config.model_path = cli_options.model_path;
    config.expected_sha256 = cli_options.expected_sha256;
    // 传入 rknn 特有参数
    config.backend_options["core_mask"] = cli_options.core_mask;
    const auto load_start = std::chrono::steady_clock::now();
    edgeflow::Status status = backend.Load(config);
    const double model_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    if (!status.ok()) {
        std::cerr << "edgeflow bench rknn: loading " << cli_options.model_path
                  << ": " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 2. 查询 RKNN SDK 与驱动版本
    edgeflow::RknnSdkVersion version;
    status = backend.QuerySdkVersion(version);
    if (!status.ok()) {
        std::cerr << "edgeflow bench rknn: querying SDK version: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 3. 准备输入张量, 指定 --input 时解码 JPEG，否则按 InputDescs 合成确定性测试张量
    std::vector<edgeflow::Tensor> inputs;
    std::string input_source;
    if (!cli_options.input_path.empty()) {
        edgeflow::RgbImage image;
        status = edgeflow::LoadJpegRgb24(cli_options.input_path, image);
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
        edgeflow::TensorDesc input_desc{
            input_descs.front().name,
            { 1, static_cast<std::uint32_t>(image.height), static_cast<std::uint32_t>(image.width), 3 },
            edgeflow::DataType::UInt8,
            edgeflow::TensorFormat::NHWC
        };
        inputs.emplace_back();
        status = edgeflow::Tensor::FromBytes(input_desc, image.data.data(), image.data.size(), inputs.back());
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
    // 4. 组装压测配置并运行通用压测引擎
    edgeflow::BenchmarkOptions bench_options;
    bench_options.warmup_runs = cli_options.warmup;
    bench_options.timed_runs = cli_options.runs;
    bench_options.model_path = cli_options.model_path;
    bench_options.model_sha256 = backend.model_sha256();
    bench_options.model_load_ms = model_load_ms;
    bench_options.input_source = input_source;
    bench_options.sdk_version = version.api_version;
    bench_options.driver_version = version.drv_version;
    bench_options.core_mask = cli_options.core_mask;
    edgeflow::BenchmarkReport report;
    status = edgeflow::RunBenchmark(backend, inputs, bench_options, report);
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

/**
 * 解析 infer 子命令参数并执行单张图像推理
 * 1. edgeflow infer --model mobilenet_v1.rknn --input dog.jpg
 * 2. edgeflow infer --help
 */
int RunInfer(int argc, char* argv[]) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") {
        PrintUsage(std::cout);
        return kExitOk;
    }
    InferOptions options;
    std::optional<std::size_t> warmup;
    std::optional<std::size_t> runs;
    std::optional<std::size_t> topk;
    std::optional<std::string> task;
    std::optional<float> conf_thres;
    std::optional<float> iou_thres;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--model" || flag == "--input") {
            auto& value = (flag == "--model" ? options.model_path : options.input_path);
            if (!value.empty()) {
                std::cerr << "edgeflow infer: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::cerr << "edgeflow infer: " << flag << " requires a path\n";
                return kExitUsage;
            }
            value = argv[++i];
        } else if (flag == "--sha256") {
            if (!options.expected_sha256.empty()) {
                std::cerr << "edgeflow infer: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::cerr << "edgeflow infer: --sha256 requires a 64-character hex string\n";
                return kExitUsage;
            }
            options.expected_sha256 = argv[++i];
        } else if (flag == "--warmup" || flag == "--runs" || flag == "--topk") {
            auto& value = (flag == "--warmup" ? warmup : (flag == "--runs" ? runs : topk));
            if (value.has_value()) {
                std::cerr << "edgeflow infer: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            // 后面的 ParseSize 带有严格的字符校验
            if (i + 1 == argc) {
                std::cerr << "edgeflow infer: " << flag << " requires an integer\n";
                return kExitUsage;
            }
            std::size_t parsed = 0;
            // 如果当前选项不是 --warmup, 但解析出来的数字等于 0
            if (!ParseSize(argv[++i], parsed) || (flag != "--warmup" && parsed == 0)) {
                std::cerr << "edgeflow infer: " << flag
                          << (flag == "--warmup" ? " requires an integer >= 0\n"
                                                 : " requires an integer >= 1\n");
                return kExitUsage;
            }
            value = parsed;
        } else if (flag == "--task") {
            if (task.has_value()) {
                std::cerr << "edgeflow infer: duplicate option: --task\n";
                return kExitUsage;
            }
            if (i + 1 == argc || !IsValidInferTask(argv[i + 1])) {
                std::cerr << "edgeflow infer: --task must be one of: auto, classify, detect\n";
                return kExitUsage;
            }
            task = argv[++i];
        } else if (flag == "--conf-thres") {
            if (conf_thres.has_value()) {
                std::cerr << "edgeflow infer: duplicate option: --conf-thres\n";
                return kExitUsage;
            }
            if (i + 1 == argc) {
                std::cerr << "edgeflow infer: --conf-thres requires a float in (0.0, 1.0]\n";
                return kExitUsage;
            }
            float parsed = 0.0f;
            if (!ParseFloat(argv[++i], parsed) || parsed <= 0.0f || parsed > 1.0f) {
                std::cerr << "edgeflow infer: --conf-thres must be a finite float in (0.0, 1.0]\n";
                return kExitUsage;
            }
            conf_thres = parsed;
        } else if (flag == "--iou-thres") {
            if (iou_thres.has_value()) {
                std::cerr << "edgeflow infer: duplicate option: --iou-thres\n";
                return kExitUsage;
            }
            if (i + 1 == argc) {
                std::cerr << "edgeflow infer: --iou-thres requires a float in [0.0, 1.0]\n";
                return kExitUsage;
            }
            float parsed = 0.0f;
            if (!ParseFloat(argv[++i], parsed) || parsed < 0.0f || parsed > 1.0f) {
                std::cerr << "edgeflow infer: --iou-thres must be a finite float in [0.0, 1.0]\n";
                return kExitUsage;
            }
            iou_thres = parsed;
        } else {
            std::cerr << "edgeflow infer: unknown argument: " << flag << '\n';
            return kExitUsage;
        }
    }
    if (options.input_path.empty()) {
        std::cerr << "edgeflow infer: --input <jpeg> is required\n";
        return kExitUsage;
    }
    options.warmup = warmup.value_or(options.warmup);
    options.runs = runs.value_or(options.runs);
    options.topk = topk.value_or(options.topk);
    options.task = task.value_or(options.task);
    options.conf_thres = conf_thres.value_or(options.conf_thres);
    options.iou_thres = iou_thres.value_or(options.iou_thres);
#if EDGEFLOW_WITH_RKNN
    if (options.model_path.empty()) {
        options.model_path = edgeflow::SystemProbe::kDefaultModelPath;
    }
    return InferImage(options);
#else
    std::cerr << "edgeflow infer: RKNN backend is disabled (EDGEFLOW_WITH_RKNN=OFF)\n";
    return kExitHealthFailed;
#endif
}

bool IsValidCoreMask(std::string_view value) noexcept {
    return value == "auto" || value == "0" || value == "1" || value == "0_1";
}

/**
 * 解析二级子命令 bench <target> 及其参数
 */
int RunBench(int argc, char* argv[]) {
    if (argc == 2) {
        std::cerr << "edgeflow bench: missing benchmark target (expected: rknn)\n";
        PrintUsage(std::cerr);
        return kExitUsage;
    }
    const std::string_view target(argv[2]);
    if (target == "--help" || target == "-h") {
        PrintUsage(std::cout);
        return kExitOk;
    }
    if (target != "rknn") {
        std::cerr << "edgeflow bench: unknown benchmark target: " << target
                  << " (expected: rknn)\n";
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
        options.model_path = edgeflow::SystemProbe::kDefaultModelPath;
    }
    return BenchRknn(options);
#else
    std::cerr << "edgeflow bench rknn: RKNN backend is disabled (EDGEFLOW_WITH_RKNN=OFF)\n";
    return kExitHealthFailed;
#endif
}

} // namespace

/**
 * CLI 入口, 解析命令行参数并分发到 help / version / doctor / infer 子命令
 */
int main(int argc, char* argv[]) {
    if (argc == 1) {
        PrintUsage(std::cout);
        return kExitOk;
    }
    const std::string_view command(argv[1]);
    if (command == "--help" || command == "-h" || command == "help") {
        if (argc != 2) {
            std::cerr << "edgeflow: --help takes no arguments\n";
            PrintUsage(std::cerr);
            return kExitUsage;
        }
        PrintUsage(std::cout);
        return kExitOk;
    }
    if (command == "version") {
        if (argc != 2) {
            std::cerr << "edgeflow: version takes no arguments\n";
            PrintUsage(std::cerr);
            return kExitUsage;
        }
        PrintVersion();
        return kExitOk;
    }
    if (command == "infer") {
        return RunInfer(argc, argv);
    }
    if (command == "bench") {
        return RunBench(argc, argv);
    }
    if (command == "doctor") {
        if (argc == 2) {
            return RunDoctor(edgeflow::SystemProbe::kDefaultModelPath);
        }
        if (argc == 3 && std::string_view(argv[2]) == "--help") {
            PrintUsage(std::cout);
            return kExitOk;
        }
        if (argc == 4 && std::string_view(argv[2]) == "--model" &&
            argv[3][0] != '\0') {
            return RunDoctor(argv[3]);
        }
        std::cerr << "edgeflow: invalid doctor arguments\n";
        PrintUsage(std::cerr);
        return kExitUsage;
    }
    std::cerr << "edgeflow: unknown command: " << command << '\n';
    PrintUsage(std::cerr);
    return kExitUsage;
}
