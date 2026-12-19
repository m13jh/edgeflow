#include "cli_common.h"

#include <iostream>
#include <string_view>

namespace edgeflow::cli {

int ParseConfigFlag(
    int argc,
    char* argv[],
    const char* cmd_name,
    bool required,
    std::optional<std::string>& config_path,
    bool& show_help
) {
    show_help = false;
    config_path.reset();
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            if (argc != 3) {
                std::cerr << cmd_name << ": --help cannot be combined with other options\n";
                return kExitUsage;
            }
            show_help = true;
            return kExitOk;
        }
        if (arg == "-c" || arg == "--config") {
            if (config_path) {
                std::cerr << cmd_name << ": duplicate option: " << arg << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::cerr << cmd_name << ": " << arg << " requires a YAML config path\n";
                return kExitUsage;
            }
            config_path = std::string(argv[++i]);
        } else if (arg.rfind("--config=", 0) == 0) {
            if (config_path) {
                std::cerr << cmd_name << ": duplicate option: --config\n";
                return kExitUsage;
            }
            const std::string_view val = arg.substr(9);
            if (val.empty() || val.front() == '-') {
                std::cerr << cmd_name << ": --config requires a YAML config path\n";
                return kExitUsage;
            }
            config_path = std::string(val);
        } else {
            std::cerr << cmd_name << ": unknown argument: " << arg << " (use -c <config.yaml>)\n";
            return kExitUsage;
        }
    }
    if (required && !config_path) {
        std::cerr << cmd_name << ": -c <config.yaml> is required\n";
        return kExitUsage;
    }
    return kExitOk;
}

int LoadConfigOrReport(const char* cmd_name, const std::string& path, ScenarioConfig& out) {
    const Status st = LoadConfigFromFile(path, out);
    if (st.ok()) {
        return kExitOk;
    }
    std::cerr << cmd_name << ": " << st.message() << '\n';
    return (st.code() == ErrorCode::InvalidArgument) ? kExitUsage : kExitHealthFailed;
}

void PrintUsage(std::ostream& os) {
    os << "EdgeFlow - edge AI runtime CLI (YAML config driven)\n\n"
       << "Usage:\n"
       << "  edgeflow version\n"
       << "  edgeflow doctor   [-c|--config <config.yaml>]\n"
       << "  edgeflow validate -c|--config <config.yaml>\n"
       << "  edgeflow infer    -c|--config <config.yaml>\n"
       << "  edgeflow bench    -c|--config <config.yaml>\n"
       << "  edgeflow --help\n\n"
       << "Commands:\n"
       << "  version   Show version, commit, build type, architecture, backend flags\n"
       << "  doctor    Print a JSON device report (optional -c to check model.path)\n"
       << "  validate  Statically validate YAML syntax, schema and cross-field rules\n"
       << "  infer     Run image inference using a YAML config file\n"
       << "  bench     Run rknn / preprocess / scheduler benchmark via bench.target\n\n"
       << "Examples:\n"
       << "  edgeflow validate -c configs/infer_yolov8n.yaml\n"
       << "  edgeflow infer    -c configs/infer_yolov8n.yaml\n"
       << "  edgeflow bench    -c configs/bench_scheduler_b5_4w.yaml\n\n"
       << "Exit codes:\n"
       << "  0  Success\n"
       << "  1  Missing file/device, disabled backend, or runtime failure\n"
       << "  2  Invalid CLI arguments, YAML syntax error, or schema validation failure\n";
}

void PrintVersion() {
    std::cout << "EdgeFlow " << EDGEFLOW_VERSION << '\n'
              << "Git commit: " << EDGEFLOW_GIT_COMMIT << '\n'
              << "Build type: " << EDGEFLOW_BUILD_TYPE << '\n'
              << "Target architecture: " << EDGEFLOW_TARGET_ARCH << '\n'
              << "RKNN backend: " << (EDGEFLOW_WITH_RKNN ? "ON" : "OFF") << '\n'
              << "RGA backend: " << (EDGEFLOW_WITH_RGA ? "ON" : "OFF") << '\n';
}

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
