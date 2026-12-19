#include "cli_common.h"
#include "cmd_bench.h"
#include "cmd_doctor.h"
#include "cmd_infer.h"
#include "cmd_validate.h"
#include <iostream>
#include <string_view>

// CLI 入口: 解析子命令并分发到 help / version / doctor / validate / infer / bench
int main(int argc, char* argv[]) {
    using namespace edgeflow::cli;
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
    if (command == "doctor") {
        return RunDoctorCommand(argc, argv);
    }
    if (command == "validate") {
        return RunValidateCommand(argc, argv);
    }
    if (command == "infer") {
        return RunInferCommand(argc, argv);
    }
    if (command == "bench") {
        return RunBenchCommand(argc, argv);
    }
    std::cerr << "edgeflow: unknown command: " << command << '\n';
    PrintUsage(std::cerr);
    return kExitUsage;
}
