#include "cmd_doctor.h"

#include "cli_common.h"
#include "edgeflow/core/system_probe.h"
#include <algorithm>
#include <iostream>
#include <string>
#include <string_view>

namespace edgeflow::cli {
namespace {

constexpr std::string_view kNpuNode = "/dev/dri/renderD129";

/**
 * 采集系统诊断报告并以 JSON 输出, 同时校验 NPU 节点与模型文件可用性
 */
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
    if (argc == 2) {
        return RunDoctor(SystemProbe::kDefaultModelPath);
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

} // namespace edgeflow::cli
