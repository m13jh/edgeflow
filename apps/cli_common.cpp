#include "cli_common.h"

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <system_error>

namespace edgeflow::cli {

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

void PrintUsage(std::ostream& os) {
    os << "EdgeFlow - edge AI runtime diagnostic CLI\n\n"
       << "Usage:\n"
       << "  edgeflow version\n"
       << "  edgeflow doctor [--model <path>]\n"
       << "  edgeflow infer [--model <path>] [--sha256 <hex>] --input <jpeg>\n"
       << "                 [--zero-copy] [--output-mode <float|native>]\n"
       << "                 [--task <auto|classify|detect>] [--preprocess <auto|rga|cpu>]\n"
       << "                 [--resize <auto|stretch|letterbox>]\n"
       << "                 [--conf-thres <float>] [--iou-thres <float>]\n"
       << "                 [--warmup <N>] [--runs <N>] [--topk <K>]\n"
       << "  edgeflow bench rknn [--model <path>] [--sha256 <hex>] [--input <jpeg>]\n"
       << "                      [--core-mask <auto|0|1|0_1>]\n"
       << "                      [--warmup <N>] [--runs <N>] [--output <json_path>]\n"
       << "  edgeflow bench preprocess [--src <WxH>] [--dst <WxH>] [--input <jpeg>]\n"
       << "                            [--src-format <rgb888|bgr888|rgba8888|nv12>]\n"
       << "                            [--dst-format <rgb888|bgr888>]\n"
       << "                            [--resize <letterbox|stretch>] [--memory <host|dmabuf>]\n"
       << "                            [--backend <both|cpu|rga>]\n"
       << "                            [--warmup <N>] [--runs <N>] [--output <json_path>]\n"
       << "  edgeflow bench scheduler  [--backend <rknn|mock>] [--model <path>] [--sha256 <hex>]\n"
       << "                            [--npu-mode <core0_1|dual_core|auto>] [--workers <N>]\n"
       << "                            [--core-masks <csv>] [--context-mode <dup|dual_init>]\n"
       << "                            [--output-mode <float|native>] [--bind-native-outputs]\n"
       << "                            [--preprocess <auto|rga|cpu>] [--resize <auto|letterbox|stretch>]\n"
       << "                            [--src <WxH>] [--src-format <fmt>] [--memory <host|dmabuf>]\n"
       << "                            [--zero-copy] [--streams <N>] [--inflight <N>]\n"
       << "                            [--queue-size <N>] [--backpressure <block|reject|drop_oldest|drop_newest>]\n"
       << "                            [--workload <sustained|burst>] [--deadline-ms <N>]\n"
       << "                            [--high-priority-pct <0..50>] [--warmup <N>] [--requests <N>]\n"
       << "                            [--steady-fps <F>] [--burst-fps <F>] [--steady-ms <N>]\n"
       << "                            [--burst-ms <N>] [--recovery-ms <N>] [--output <json_path>]\n"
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
       << "  --task <mode>       Postprocess task: auto, classify, detect (default: auto)\n"
       << "  --zero-copy         Require RGA -> mapped DMA-BUF -> RKNN (no CPU fallback)\n"
       << "  --output-mode <M>   Output tensor mode: float (default), native\n"
       << "  --preprocess <mode> Preprocess backend: auto, rga, cpu (default: auto)\n"
       << "  --resize <mode>     Resize mode: auto, stretch, letterbox (default: auto)\n"
       << "  --conf-thres <F>    Detection confidence threshold in (0.0, 1.0] (default: 0.25)\n"
       << "  --iou-thres <F>     Detection NMS IoU threshold in [0.0, 1.0] (default: 0.45)\n\n"
       << "Bench rknn options:\n"
       << "  --model <path>             RKNN model (default: built-in model path)\n"
       << "  --sha256 <hex>             Expected 64-char hex SHA-256 of the model\n"
       << "  --input <jpeg>             Optional input JPEG (omit to use synthetic tensors)\n"
       << "  --core-mask <auto|0|1|0_1> NPU core mask (default: auto)\n"
       << "  --warmup <N>               Warmup iterations, N >= 0 (default: 20)\n"
       << "  --runs <N>                 Timed iterations, N >= 1 (default: 10000)\n"
       << "  --output <json_path>       Write JSON report to file instead of stdout\n\n"
       << "Bench preprocess options:\n"
       << "  --src <WxH>                Source resolution (default: 1920x1080)\n"
       << "  --dst <WxH>                Destination resolution (default: 640x640)\n"
       << "  --input <jpeg>             Optional input JPEG (conflicts with --src/--src-format)\n"
       << "  --src-format <fmt>         Source format: rgb888, bgr888, rgba8888, nv12 (default: rgb888)\n"
       << "  --dst-format <fmt>         Destination format: rgb888, bgr888 (default: rgb888)\n"
       << "  --resize <mode>            Resize mode: letterbox, stretch (default: letterbox)\n"
       << "  --memory <type>            Source memory: host, dmabuf (default: host)\n"
       << "  --backend <mode>           Backends to run: both, cpu, rga (default: both)\n"
       << "  --warmup <N>               Warmup iterations, N >= 0 (default: 20)\n"
       << "  --runs <N>                 Timed iterations, N >= 1 (default: 200)\n"
       << "  --output <json_path>       Write JSON report to file instead of stdout\n\n"
       << "Bench scheduler options:\n"
       << "  --backend <rknn|mock>      Inference backend (default: rknn if enabled, else mock)\n"
       << "  --npu-mode <mode>          core0_1, dual_core (default), or auto\n"
       << "  --workers <N>              Number of scheduler workers (1..32)\n"
       << "  --core-masks <csv>         Explicit per-worker core masks (e.g. 0_1 or 0,1,0,1)\n"
       << "  --context-mode <mode>      dup (default, shared weights) or dual_init\n"
       << "  --output-mode <mode>       native (default) or float\n"
       << "  --bind-native-outputs      Zero-copy INT8 NC1HWC2 output + ARM NEON unpack\n"
       << "  --zero-copy                Bind fixed per-worker DMA-BUF input tensors\n"
       << "  --streams <N>              Concurrent producer streams (default: 4)\n"
       << "  --inflight <N>             Max in-flight frames per stream (sustained, default: 4)\n"
       << "  --queue-size <N>           Bounded queue capacity (default: 16)\n"
       << "  --backpressure <policy>    block (default), reject, drop_oldest, drop_newest\n"
       << "  --workload <mode>          sustained (default) or burst (steady->burst->recovery)\n"
       << "  --deadline-ms <N>          Per-request SLA deadline in ms (0=disabled)\n"
       << "  --high-priority-pct <N>    High-priority traffic percentage 0..50 (default: 0)\n"
       << "  --requests <N>             Timed requests in sustained mode (default: 1000)\n"
       << "  --output <json_path>       Write JSON report to file instead of stdout\n\n"
       << "Exit codes:\n"
       << "  0  Success (doctor: required checks passed)\n"
       << "  1  Probe or inference failure\n"
       << "  2  Invalid command-line arguments\n";
}

void PrintVersion() {
    std::cout << "EdgeFlow " << EDGEFLOW_VERSION << '\n'
              << "Git commit: " << EDGEFLOW_GIT_COMMIT << '\n'
              << "Build type: " << EDGEFLOW_BUILD_TYPE << '\n'
              << "Target architecture: " << EDGEFLOW_TARGET_ARCH << '\n'
              << "RKNN backend: " << (EDGEFLOW_WITH_RKNN ? "ON" : "OFF") << '\n'
              << "RGA backend: " << (EDGEFLOW_WITH_RGA ? "ON" : "OFF") << '\n';
}

// 仅校验模型输入张量格式与通道数, 并提取模型期望的 (model_width, model_height)
bool ExtractImageInputShape(
    const TensorDesc& input,
    std::uint32_t& model_width,
    std::uint32_t& model_height,
    const char* cmd_prefix
) {
    const auto& dims = input.dims;
    const bool nhwc = (input.fmt == TensorFormat::NHWC);
    if ((!nhwc && input.fmt != TensorFormat::NCHW) || dims.size() != 4 ||
        dims[0] != 1 || dims[nhwc ? 3 : 1] != 3) {
        std::cerr << cmd_prefix << ": expected a single RGB image tensor "
                                   "with batch=1 and 3 channels (NHWC or NCHW)\n";
        return false;
    }
    const auto height = dims[nhwc ? 1 : 2];
    const auto width = dims[nhwc ? 2 : 3];
    if (width == 0 || height == 0) {
        std::cerr << cmd_prefix << ": model input dimensions must be positive\n";
        return false;
    }
    model_width = static_cast<std::uint32_t>(width);
    model_height = static_cast<std::uint32_t>(height);
    return true;
}

// [改动] 复用 ExtractImageInputShape 提取模型尺寸，再校验原图宽高是否严格一致
bool CheckImageShape(
    const TensorDesc& input,
    const RgbImage& image,
    const char* cmd_prefix
) {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    if (!ExtractImageInputShape(input, width, height, cmd_prefix)) {
        return false;
    }
    if (image.width != width || image.height != height) {
        std::cerr << cmd_prefix << ": JPEG is " << image.width << 'x' << image.height
                  << ", model expects " << width << 'x' << height
                  << " (width x height); automatic resizing is disabled\n";
        return false;
    }
    return true;
}

} // namespace edgeflow::cli
