#pragma once

#include "edgeflow/core/config.h"

namespace edgeflow::cli {

// 执行预处理 CPU vs RGA 压测 (由 YAML 配置驱动)
int RunBenchPreprocess(const BenchPreprocessConfig& cfg);

} // namespace edgeflow::cli
