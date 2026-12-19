#include "cmd_doctor.h"

#include "cli_common.h"
#include "edgeflow/core/config.h"
#include "edgeflow/core/system_probe.h"
#include <algorithm>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace edgeflow::cli {
namespace {

constexpr std::string_view kNpuNode = "/dev/dri/renderD129";

// 采集系统诊断报告并以 JSON 输出, 同时校验 NPU 节点与模型文件可用性
int RunDoctor(const std::string& model_path) {
    SystemReport report;
    const Status status = SystemProbe::Collect(report, model_path);
    if (!status.ok()) {
        std::cerr << "edgeflow doctor: probe failed: " << status.message() << '\n';
        return kExitHealthFailed;
    }
    std::cout << report.to_json();
    const auto npu = std::find_if(
        report.devices.begin(), report.devices.end(), [](const DeviceAccess& device) {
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

} // namespace

int RunDoctorCommand(int argc, char* argv[]) {
    constexpr const char* kCmd = "edgeflow doctor";
    std::optional<std::string> config_path;
    bool show_help = false;
    if (ParseConfigFlag(argc, argv, kCmd, /*required=*/false, config_path, show_help) != kExitOk) {
        return kExitUsage;
    }
    if (show_help) {
        PrintUsage(std::cout);
        return kExitOk;
    }

    std::string model_path = SystemProbe::kDefaultModelPath;
    if (config_path) {
        ScenarioConfig cfg;
        if (const int rc = LoadConfigOrReport(kCmd, *config_path, cfg); rc != kExitOk) {
            return rc;
        }
        // 从任意场景配置中提取 model_path (无模型字段时保持默认路径)
        if (const auto* d = std::get_if<DoctorConfig>(&cfg)) {
            model_path = d->model_path;
        } else if (const auto* in = std::get_if<InferConfig>(&cfg)) {
            model_path = in->model_path;
        } else if (const auto* br = std::get_if<BenchRknnConfig>(&cfg)) {
            model_path = br->model_path;
        } else if (const auto* bs = std::get_if<BenchSchedulerConfig>(&cfg); bs && !bs->model_path.empty()) {
            model_path = bs->model_path;
        }
    }
    return RunDoctor(model_path);
}

} // namespace edgeflow::cli
