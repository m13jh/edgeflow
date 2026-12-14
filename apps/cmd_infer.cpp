#include "cmd_infer.h"

#include "cli_common.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/preprocess/preprocessor.h"

#if EDGEFLOW_WITH_RGA
#include "edgeflow/preprocess/rga_preprocessor.h"
#endif

#include <cstddef>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

#if EDGEFLOW_WITH_RKNN
#include "edgeflow/backend/dma_tensor.h"
#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/backend/rknn_context.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/core/latency_stats.h"
#include "edgeflow/postprocess/classification.h"
#include "edgeflow/postprocess/detection.h"
#include "edgeflow/postprocess/output_values.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <ratio>
#include <stdexcept>
#include <vector>
#endif

namespace edgeflow::cli {
namespace {

struct InferOptions {
    std::string model_path;
    std::string input_path;
    std::size_t warmup = 0;
    std::size_t runs = 1;
    std::size_t topk = 5;
    std::string expected_sha256;
    std::string task = "auto";
    std::string resize = "auto";
    std::string preprocess = "auto";
    std::string output_mode;
    bool zero_copy = false;
    float conf_thres = 0.25f; // 置信度阈值
    float iou_thres = 0.45f;
};

bool IsValidResizeMode(std::string_view mode) noexcept {
    return mode == "auto" || mode == "stretch" || mode == "letterbox";
}

bool IsValidInferTask(std::string_view task) noexcept {
    return task == "auto" || task == "classify" || task == "detect";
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
    const std::vector<TensorDesc>& output_descs
) noexcept {
    if (requested_task == "detect") {
        return ResolvedInferTask::Detect;
    }
    if (requested_task == "classify") {
        return ResolvedInferTask::Classify;
    }
    // requested_task == "auto"
    if (output_descs.size() == 6 || output_descs.size() == 9 ||
        (output_descs.size() == 1 && output_descs[0].dims.size() == 3)) {
        return ResolvedInferTask::Detect;
    }
    if (output_descs.size() == 1 && output_descs[0].dims.size() == 2) {
        return ResolvedInferTask::Classify;
    }
    return ResolvedInferTask::Summary;
}

ResizeMode ResolveResizeMode(std::string_view resize_opt, ResolvedInferTask task) noexcept {
    if (resize_opt != "auto") {
        if (resize_opt == "letterbox") {
            return ResizeMode::Letterbox;
        }
        if (resize_opt == "stretch") {
            return ResizeMode::Stretch;
        }
        return ResizeMode::Stretch; // 默认 Stretch
    }
    // 针对不同任务自动选择
    if (task == ResolvedInferTask::Classify) {
        return ResizeMode::Stretch; // 分类对齐非固定尺寸常用 Stretch
    }
    // 检测任务默认 Letterbox 以保持长宽比
    return ResizeMode::Letterbox;
}

/**
 * 格式化打印单个 RKNN 输入或输出张量的维度、数据类型、量化参数与内存对齐属性
 */
void PrintTensor(const char* kind, const RknnTensorInfo& tensor) {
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
 * 打印应用层输出张量摘要, 仅按需转换前 5 个值 (支持 Float32/Float16/Int8/UInt8)
 */
void PrintOutputSummary(std::size_t index, const Tensor& tensor) {
    const auto& desc = tensor.Desc();
    const auto count = desc.NumElements();
    std::vector<float> values;
    if (!ReadScores(tensor, values, 5).ok()) {
        return;
    }
    std::cout << "output_tensor index=" << index
              << " name=" << desc.name << " dims=[";
    for (std::size_t i = 0; i < desc.dims.size(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << desc.dims[i];
    }
    std::cout << "]" << ", n_elems=" << count
              << ", dtype=" << DataTypeName(desc.dtype)
              << ", fmt=" << TensorFormatName(desc.fmt)
              << ", first_values=[";
    const auto preview_count = std::min(count, values.size());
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
    RgbImage image;
    auto status = LoadJpegRgb24(input_path, image);
    if (!status.ok()) {
        std::cerr << "edgeflow infer: reading " << input_path << ": " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 2. 加载模型 (DMA 缓冲池声明早于 backend, 确保析构时槽位先归还再销毁池)
#if EDGEFLOW_WITH_RGA
    BufferPool pool;
#endif
    RknnBackend backend;
    ModelConfig config;
    config.model_path = model_path;
    config.expected_sha256 = options.expected_sha256;
    if (!options.output_mode.empty()) {
        config.backend_options["output_mode"] = options.output_mode;
    }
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
    RknnSdkVersion version;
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
    // 改用 ExtractImageInputShape 提取模型期望宽高, 不再要求原图尺寸等于模型尺寸
    std::uint32_t model_width = 0;
    std::uint32_t model_height = 0;
    if (!ExtractImageInputShape(input_descs.front(), model_width, model_height)) {
        return kExitHealthFailed;
    }
    // 根据 OutputDescs() 判定本次任务类型（Classify / Detect / Summary）
    const ResolvedInferTask resolved_task = ResolveInferTask(options.task, backend.OutputDescs());
    // 5. 准备计时样本和输出容器
    // 以原图构造 Frame, 两种后端共用模型尺寸和坐标反算
    std::vector<Tensor> inputs;
    std::vector<Tensor> output_tensors;
    std::vector<double> samples_ms;
    LetterboxInfo letterbox_info;
    try {
        const FrameDesc src_desc{ image.width, image.height, PixelFormat::RGB888, 0, 0 };
        Frame src_frame;
        status = Frame::FromHostView(
            src_desc,
            image.data.data(),
            image.data.size(),
            src_frame
        );
        if (!status.ok()) {
            std::cerr << "edgeflow infer: wrapping input frame: " << status.message() << '\n';
            return kExitHealthFailed;
        }

        PreprocessConfig prep_cfg;
        prep_cfg.dst_width = model_width;
        prep_cfg.dst_height = model_height;
        prep_cfg.dst_format = PixelFormat::RGB888;
        prep_cfg.dst_layout = input_descs.front().fmt;
        prep_cfg.output_name = input_descs.front().name;
        prep_cfg.resize_mode = ResolveResizeMode(options.resize, resolved_task);
        prep_cfg.pad_value = { 114, 114, 114 }; // Letterbox 默认灰边 114

        inputs.emplace_back();
        // 显式 rga 或 --zero-copy 禁用回退, auto 交给 RGA 做约束检查和异常回退
        CpuPreprocessor cpu;
        IPreprocessor* preprocessor = &cpu;
#if EDGEFLOW_WITH_RGA
        if (options.zero_copy) {
            BufferPoolConfig pool_config;
            pool_config.backend = BufferBackend::DmaBuf;
            pool_config.max_slots = 1;
            pool_config.max_bytes = input_descs.front().ByteSize();
            status = BufferPool::Create(pool_config, pool);
            if (status.ok()) {
                status = AcquireDmaTensor(pool, input_descs.front(), inputs.back());
            }
            if (!status.ok()) {
                std::cerr << "edgeflow infer: DMA input: " << status.message() << '\n';
                return kExitHealthFailed;
            }
        }
        // 指定 auto 且未启用 zero-copy 时, 在 rga 失败时可退回 cpu
        RgaPreprocessor rga({ options.preprocess == "auto" && !options.zero_copy });
        if (options.preprocess != "cpu") {
            preprocessor = &rga;
        }
#endif
        const auto prep_start = std::chrono::steady_clock::now();
        status = preprocessor->Run(src_frame, prep_cfg, inputs.back(), &letterbox_info);
        const auto prep_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - prep_start
        )
                                 .count();
        if (!status.ok()) {
            std::cerr << "edgeflow infer: preprocessing failed: " << status.message() << '\n';
            return kExitHealthFailed;
        }
        const char* path = "cpu";
#if EDGEFLOW_WITH_RGA
        const auto stats = rga.Stats();
        if (stats.cpu_fallbacks) {
            path = "cpu [rga fallback]";
        } else if (stats.rga_runs) {
            path = "rga";
        }
#endif
        // 打印预处理耗时与缩放信息
        const auto old_flags = std::cout.flags();
        const auto old_precision = std::cout.precision();
        std::cout << "Preprocess: " << std::fixed << std::setprecision(2) << prep_ms << " ms (" << path << ", "
                  << ResizeModeName(prep_cfg.resize_mode) << ' '
                  << image.width << 'x' << image.height << " -> "
                  << model_width << 'x' << model_height << ")\n";
        std::cout.flags(old_flags);
        std::cout.precision(old_precision);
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
        status = backend.Run(inputs, output_tensors);
        if (!status.ok()) {
            std::cerr << "edgeflow infer: warmup " << i + 1 << " failed: " << status.message() << '\n';
            return kExitHealthFailed;
        }
    }
    // 7. 正式计时, 每次调用单独测量
    for (std::size_t i = 0; i < options.runs; ++i) {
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
    LatencyStats stats;
    status = ComputeLatencyStats(samples_ms, stats);
    if (!status.ok()) {
        std::cerr << "edgeflow infer: latency statistics failed: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    // 9. 对最后一次正式推理结果进行后处理
    if (output_tensors.empty() || output_tensors.size() != backend.OutputDescs().size()) {
        std::cerr << "edgeflow infer: model returned unexpected output count\n";
        return kExitHealthFailed;
    }
    if (options.zero_copy || !options.output_mode.empty()) {
        std::cout << "RKNN input: " << (options.zero_copy ? "DMA-BUF" : "Host")
                  << ", bindings=" << backend.raw_context().BindingCount()
                  << ", output[0]=" << DataTypeName(output_tensors.front().Desc().dtype) << '\n';
    }
    // 逐个校验输出张量合法性及其与模型输出描述的数据类型一致性
    for (std::size_t i = 0; i < output_tensors.size(); ++i) {
        if (
            !output_tensors[i].Validate().ok() ||
            output_tensors[i].Desc().NumElements() == 0 ||
            output_tensors[i].Desc().dtype != backend.OutputDescs()[i].dtype
        ) {
            std::cerr << "edgeflow infer: invalid output at index " << i << '\n';
            return kExitHealthFailed;
        }
    }
    // 根据 --task 与输出张量布局路由到 classify / detect / summary
    std::vector<ClassPrediction> predictions;
    std::vector<Detection> detections;
    // 单输出分支: 按需将 Float32/Float16/量化输出转换为 std::vector<float> 供 TopKPredictions 使用
    if (resolved_task == ResolvedInferTask::Classify) {
        if (output_tensors.size() != 1) {
            std::cerr << "edgeflow infer: --task classify requires exactly 1 output tensor, got "
                      << output_tensors.size() << '\n';
            return kExitHealthFailed;
        }
        const auto& tensor = output_tensors.front();
        try {
            std::vector<float> scores;
            status = ReadScores(tensor, scores);
            if (status.ok()) {
                status = TopKPredictions(scores, options.topk, predictions);
            }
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
        DetectionConfig det_config;
        det_config.input_width = model_width;
        det_config.input_height = model_height;
        det_config.conf_threshold = options.conf_thres;
        det_config.nms_iou_threshold = options.iou_thres;
        try {
            status = DecodeYoloV8(output_tensors, det_config, detections);
            if (!status.ok()) {
                std::cerr << "edgeflow infer: detection postprocess failed: "
                          << status.message() << '\n';
                return kExitHealthFailed;
            }
            // 反算原图坐标
            status = MapDetectionsToOriginal(letterbox_info, detections);
            if (!status.ok()) {
                std::cerr << "edgeflow infer: mapping detection boxes failed: "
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
        std::cout << "Inference: " << stats.mean_ms << " ms\n";
    } else {
        std::cout << "---- Inference latency ----\n"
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
    // 11. 打印后处理结果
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
                      << " - " << CocoClassName(det.class_id)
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

#endif

} // namespace

int RunInferCommand(int argc, char* argv[]) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") {
        PrintUsage(std::cout);
        return kExitOk;
    }
    InferOptions options;
    std::optional<std::size_t> warmup;
    std::optional<std::size_t> runs;
    std::optional<std::size_t> topk;
    std::optional<std::string> task;
    std::optional<std::string> resize;
    std::optional<std::string> preprocess;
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
        } else if (flag == "--output-mode") {
            if (!options.output_mode.empty() || i + 1 == argc) {
                std::cerr << "edgeflow infer: missing or duplicate --output-mode\n";
                return kExitUsage;
            }
            options.output_mode = argv[++i];
            if (options.output_mode != "float" && options.output_mode != "native") {
                std::cerr << "edgeflow infer: --output-mode must be float or native\n";
                return kExitUsage;
            }
        } else if (flag == "--zero-copy") {
            if (options.zero_copy) {
                std::cerr << "edgeflow infer: duplicate --zero-copy\n";
                return kExitUsage;
            }
            options.zero_copy = true;
        } else if (flag == "--preprocess") {
            if (preprocess || i + 1 == argc) {
                std::cerr << "edgeflow infer: duplicate or missing --preprocess value\n";
                return kExitUsage;
            }
            preprocess = argv[++i];
            if (*preprocess != "auto" && *preprocess != "rga" && *preprocess != "cpu") {
                std::cerr << "edgeflow infer: --preprocess must be auto, rga or cpu\n";
                return kExitUsage;
            }
        } else if (flag == "--resize") {
            if (resize.has_value()) {
                std::cerr << "edgeflow infer: duplicate option: --resize\n";
                return kExitUsage;
            }
            if (i + 1 == argc || !IsValidResizeMode(argv[i + 1])) {
                std::cerr << "edgeflow infer: --resize must be one of: auto, stretch, letterbox\n";
                return kExitUsage;
            }
            resize = argv[++i];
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
    options.resize = resize.value_or(options.resize);
    options.preprocess = preprocess.value_or(options.preprocess);
    options.conf_thres = conf_thres.value_or(options.conf_thres);
    options.iou_thres = iou_thres.value_or(options.iou_thres);
    if (options.zero_copy && options.preprocess == "cpu") {
        std::cerr << "edgeflow infer: --zero-copy requires RGA preprocessing\n";
        return kExitUsage;
    }
#if !EDGEFLOW_WITH_RGA
    if (options.preprocess == "rga" || options.zero_copy) {
        std::cerr << "edgeflow infer: RGA preprocess backend is disabled (EDGEFLOW_WITH_RGA=OFF)\n";
        return kExitHealthFailed;
    }
#endif
#if EDGEFLOW_WITH_RKNN
    if (options.model_path.empty()) {
        options.model_path = SystemProbe::kDefaultModelPath;
    }
    return InferImage(options);
#else
    std::cerr << "edgeflow infer: RKNN backend is disabled (EDGEFLOW_WITH_RKNN=OFF)\n";
    return kExitHealthFailed;
#endif
}

} // namespace edgeflow::cli
