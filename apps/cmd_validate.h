#pragma once

namespace edgeflow::cli {

// 静态校验 YAML 配置文件语法, schema 与跨字段约束
int RunValidateCommand(int argc, char* argv[]);

} // namespace edgeflow::cli
