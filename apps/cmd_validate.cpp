#include "cmd_validate.h"

#include "cli_common.h"
#include "edgeflow/core/config.h"
#include <iostream>
#include <optional>
#include <string>

namespace edgeflow::cli {

int RunValidateCommand(int argc, char* argv[]) {
    constexpr const char* kCmd = "edgeflow validate";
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
    std::cout << kCmd << ": OK: " << *config_path << " (scenario: " << ConfigScenarioName(cfg) << ")\n";
    return kExitOk;
}

} // namespace edgeflow::cli
